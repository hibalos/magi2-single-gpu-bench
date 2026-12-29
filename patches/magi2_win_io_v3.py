"""Per-clip Windows MAGI-2 streaming optimizations for d24a32a.

    import magi2_win_io_v3 as io
    with io.install(weights, stream, memory, ram_gib=28, experts=32, chunk=1024,
                    early_lookahead=False, lookahead_gib=2.25,
                    sidecar_dir=folder, sidecar_workers=2,
                    verified_sidecar=True, convrot_fuse=True):
        ...

Install once per clip before constructing the transformer. Keep v1 and v2
next to this file. verified_sidecar is an explicit assertion that a complete
build --verify passed. Only successfully checked frames of a read-locked
pack may skip later CRCs. Cached expert banks never need to read the pack.
The small CPU cache is separate from the wrapper's packed-weight budget.
"""
import contextlib
import contextvars
import ctypes
import inspect
import math
import mmap
import warnings
import os
import textwrap
import threading

import magi2_win_io as v1
import magi2_win_io_v2 as v2
from magi2_win_io_v2 import stats, DirectFile, log, MAX_SIDECAR_ERRORS

_COUNTERS = ('maps_opened', 'map_hits', 'maps_closed', 'small_cached', 'small_cache_bytes',
             'small_hits', 'frames_checked', 'crc_skipped', 'source_trims')


def reset_stats():
    v1.reset_stats()
    stats.update(dict.fromkeys(_COUNTERS, 0))


if v1.WIN:
    _unlock = ctypes.WinDLL('kernel32', use_last_error=True).VirtualUnlock
    _unlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _unlock.restype = ctypes.c_int


class _ReadOnlyShard:
    """Subset of the CPU safetensors interface used by stream._load and Matrix.

    The installed safe_open can charge an entire shard of private Windows
    commit per live view. ACCESS_READ avoids this. All mapped tensors are
    read-only sources. Never write to them or hand them to in-place ops.
    """
    def __init__(self, path):
        import torch
        self.torch = torch
        self.trimmed = False
        self.base = None
        self.tensors = v2.header(path).tensors
        self.types = dict(F32=torch.float32, F16=torch.float16, BF16=torch.bfloat16,
                          U8=torch.uint8, I8=torch.int8, I32=torch.int32, I64=torch.int64)
        with open(path, 'rb') as fp:
            self.mapping = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.tensors.keys()

    def get_tensor(self, key):
        t = self.tensors[key]
        dtype = self.types[t.dtype]
        n = math.prod(t.shape)
        if n * dtype.itemsize != t.end - t.start or not n:
            raise ValueError(f'Unexpected safetensors range for {key}')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The given buffer is not writable.*')
            view = self.torch.frombuffer(self.mapping, dtype=dtype, count=n, offset=t.start)
        self.base = view.data_ptr() - t.start
        return view.view(t.shape)

    def release_sources(self):
        # Only the read-only CPU file view, never pinned slabs or cache allocations.
        # Windows drops unlocked pages from this process working set and returns
        # ERROR_NOT_LOCKED (158). The view remains valid for any later fallback.
        if v1.WIN and self.base is not None and not self.trimmed:
            if not _unlock(self.base, len(self.mapping)):
                code = ctypes.get_last_error()
                if code != 158:
                    raise ctypes.WinError(code)
            self.trimmed = True
            v1._count('source_trims', 1)

    def close(self):
        # frombuffer keeps the mapping alive as long as any tensor uses it.
        # Explicitly unmapping a surviving tensor would leave a dangling pointer.
        self.mapping = None


class _LayerView:
    """Clone only non-quantized FP32 parameters. Never clone packed banks or scales."""
    def __init__(self, handle, path, cache_small):
        self.handle = handle
        self.saved = {}
        self.keys_to_save = set()
        if cache_small:
            tensors = v2.header(path).tensors
            self.keys_to_save = {
                k for k, t in tensors.items()
                if t.dtype == 'F32' and k.startswith('block.layers.')
                and k.rpartition('.')[0] + '.comfy_quant' not in tensors
                and not v2._BANK.search(k)
            }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.handle.release_sources()

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def get_tensor(self, key):
        if key not in self.keys_to_save:
            return self.handle.get_tensor(key)
        if key in self.saved:
            v1._count('small_hits', 1)
            return self.saved[key]
        value = self.handle.get_tensor(key).clone()
        self.saved[key] = value
        v1._count('small_cached', 1)
        v1._count('small_cache_bytes', value.nbytes)
        return value


class _Clip:
    def __init__(self, cache_small):
        self.cache_small = cache_small
        self.stack = contextlib.ExitStack()
        self.views = {}

    def get(self, path):
        name = os.fspath(path)
        s = os.stat(name)
        identity = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
        if name in self.views:
            expected, view = self.views[name]
            if identity != expected:
                raise RuntimeError(f'Layer shard changed during inference: {name}')
            v1._count('map_hits', 1)
            return view
        f = _ReadOnlyShard(path)
        self.stack.callback(f.close)
        v1._count('maps_opened', 1)
        self.stack.callback(v1._count, 'maps_closed', 1)
        view = _LayerView(f, path, self.cache_small)
        self.views[name] = identity, view
        return view

    def close(self):
        self.views.clear()
        self.stack.close()


def _locked_pack(path):
    """Exclude file writes, deletes and replacement before v2 opens the pack."""
    if not v1.WIN:
        raise RuntimeError('verified_sidecar requires Windows file sharing semantics')
    h = v1._CreateFile(os.fspath(path), 0x80000000, 1, None, 3, 0x80, None)
    if h == v1._INVALID:
        raise ctypes.WinError(ctypes.get_last_error())
    return h


class _CheckedFrames:
    def __init__(self, sidecar):
        self.sidecar = sidecar
        self.good = set()
        self.lock = threading.Lock()

    def __call__(self, file, b, ptr):
        # The queue may prefetch the next step before the current step ends.
        # Key by full frame identity, never by a global step counter.
        key = (b.info, b.n)
        with self.lock:
            known = key in self.good
        if not known:
            address = self.sidecar.load(file, b, ptr)
            with self.lock:
                self.good.add(key)
            v1._count('frames_checked', 1)
            return address
        at, stored, codec, _ = b.info
        if codec == 'raw':
            address = ptr + self.sidecar.pack.aligned(ptr, at, stored)
        else:
            src = v1._slot().ptr
            src += self.sidecar.pack.aligned(src, at, stored)
            if self.sidecar.zstd.decompress_into(src, stored, ptr, b.n) != b.n:
                raise OSError(f'Wrong decoded length at {at}')
            address = ptr
        v1._count('crc_skipped', 1)
        return address


def _fused(stream):
    """Expand the three rotation predicates only. Leave INT8 matmul gates alone."""
    result = {}
    for name, obj in [('_ffn', 'p'), ('_run_expert_batch', 'down'), ('_mlp', 'p.matrix')]:
        fn = getattr(stream, name)
        src = textwrap.dedent(inspect.getsource(fn))
        old = f'{obj}.fmt == "int8_tensorwise" and {obj}.rotated'
        if src.count(old) != 1 or fn.__closure__:
            raise RuntimeError(f'Unexpected {name} implementation; refusing ConvRot patch')
        new = f'{obj}.fmt in ("int8_tensorwise", "convrot_w4a4") and {obj}.rotated'
        ns = {}
        exec(compile(src.replace(old, new), f'<v3 {name}>', 'exec'), vars(stream), ns)
        result[name] = ns[name]
    return result


def install(weights, stream, memory, *, convrot_fuse=False, verified_sidecar=False,
            persistent_handles=True, cache_small=True, early_lookahead=False,
            lookahead_gib=None, **options):
    """Return v1's reversible install token. All v2 options are accepted."""
    if v1._installed is not None:
        raise RuntimeError('MAGI-2 streaming patch already installed')
    if cache_small and not persistent_handles:
        raise ValueError('cache_small requires persistent_handles')
    # Replay the exact uncached spans seen after D has supplied its stripe.
    # Keep v2's original arena size for explicit continuous-mode comparisons.
    if lookahead_gib is None:
        lookahead_gib = 3.5 if early_lookahead else 2.25
    options.update(early_lookahead=early_lookahead, lookahead_gib=lookahead_gib)
    fused = _fused(stream) if convrot_fuse else {}
    stats.update(dict.fromkeys(_COUNTERS, 0))
    resources = contextlib.ExitStack()
    clips = {}
    current = contextvars.ContextVar('magi_clip', default=None)
    try:
        if verified_sidecar:
            path = os.path.join(options['sidecar_dir'], v2.SIDECAR + '.bin')
            resources.callback(v1._CloseHandle, _locked_pack(path))
        undo = v2.install(weights, stream, memory, **options)
    except BaseException:
        resources.close()
        raise

    def patch(module, name, value):
        undo.saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    close_lanes = undo.ahead.close

    def cleanup():
        try:
            close_lanes()
        finally:
            while clips:
                clips.popitem()[1].close()
            resources.close()

    undo.ahead.close = cleanup
    try:
        if verified_sidecar:
            side = undo.ahead.all[0]
            if side.name != 'side':
                raise RuntimeError('Expected v2 sidecar lane')
            side.load = _CheckedFrames(undo.ahead.sidecar)
        for name, fn in fused.items():
            patch(stream, name, fn)
        if persistent_handles:
            T = stream.StreamingTransformer
            run, close, opener = T._run_layers, T.close, stream.safe_open

            def open_layer(path, *args, **kwargs):
                clip = current.get()
                if clip is None or args or kwargs != dict(framework='pt', device='cpu'):
                    return opener(path, *args, **kwargs)
                return clip.get(path)

            def run_layers(self, *args, **kwargs):
                if self not in clips:
                    clips[self] = _Clip(cache_small)
                token = current.set(clips[self])
                try:
                    return run(self, *args, **kwargs)
                finally:
                    current.reset(token)

            def close_model(self):
                try:
                    return close(self)
                finally:
                    clip = clips.pop(self, None)
                    if clip is not None:
                        clip.close()

            patch(stream, 'safe_open', open_layer)
            patch(T, '_run_layers', run_layers)
            patch(T, 'close', close_model)
        return undo
    except BaseException:
        undo()
        raise
