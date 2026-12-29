# Adapted from Sand AI MAGI-2 / mesmerlord/ComfyUI-MAGI2Wrapper (`backend/weights.py`, `backend/stream.py`).
# Modified 2026: added cross-layer PCIe prestaging (v5) and sequential OS-cache file preloading on top of v1-v4.
# Governed by MAGI Model Community License v1.0 (see THIRD_PARTY_LICENSES/ and NOTICE).

"""Cross-layer PCIe prestaging (v5) on top of magi2_win_io v1 to v4, which stay as they are.

    import magi2_win_io_v5 as io
    with io.install(weights, stream, memory, ram_gib=32, vram_gib=5.25, experts=32, chunk=1024,
                    sidecar_dir=folder, verified_sidecar=True, convrot_fuse=True,
                    cross_layer_batches=28, attn_overlap_batches=56, min_free_gib=2.0):
        ...

One plan holds the next expert batches in VRAM. It replaces v4's attention overlap:

    cross_layer_batches   batches of the next MoE layer to stage from the moment the current
                          layer has submitted its last one. The plan lives on through dense
                          layers and into the next step.
    attn_overlap_batches  the plan may grow to this many once that layer's attention starts
    min_free_gib          no batch is prestaged unless this much VRAM stays free after it, or
                          64 KiB per token if that is more (from 32768 tokens for 2 GiB)

The larger of the two counts is a cap for both layers together, so batches that the current
layer still holds are subtracted. The reader itself adds at most two more: one in use, one
in flight. 0 and 0 give v4 without overlap.

The GPU batches come from the same PinnedStaging call as before, so every byte is the same.
A batch that is not there, or whose prestaging failed, is staged by BankReader as usual.
Check `stats` after a run: `errors` and `prestage_errors` must be 0, and `prestage_used` +
`prestage_dropped` equals `cross_layer_batches` + `attn_overlap_batches`.

preload_file_sequential() reads a file into the OS cache, for the GGUF text encoder.
"""
import collections
import contextvars
import ctypes
import functools
import os
import threading
import time
from pathlib import Path

import magi2_win_io as v1
import magi2_win_io_v2 as v2
import magi2_win_io_v4 as v4
from magi2_win_io_v4 import GIB, MIB, log, stats

_COUNTERS = ("cross_layer_batches", "cross_layer_bytes", "attn_overlap_batches", "attn_overlap_bytes",
             "prestage_used", "prestage_dropped", "prestage_vram_stops", "prestage_errors", "preload_bytes")
# What a layer allocates per token beside the hidden state. _heads uses the same figure.
SCRATCH_PER_TOKEN = 64 * 1024
PRELOAD_MIN_BYTES = GIB


def reset_stats():
    v4.reset_stats()
    with v1._lock:
        stats.update(dict.fromkeys(_COUNTERS, 0))


# ---- Sequential preload into the OS file cache ----

_preloaded = set()
_preload_lock = threading.Lock()  # one file at a time, or two readers would seek against each other


def _chunks_win(path, ptr, size):
    k = v1
    # Without NO_BUFFERING, or nothing would stay in the cache.
    h = k._CreateFile(path, 0x80000000, k._SHARE, None, 3, 0x08000000, None)  # SEQUENTIAL_SCAN
    if h in (None, k._INVALID):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        got = k.W.DWORD()
        while True:
            if not k._ReadFile(h, ptr, size, ctypes.byref(got), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not got.value:
                return
            yield got.value
    finally:
        k._CloseHandle(h)


def _chunks_posix(path, view, size):
    fd = os.open(path, os.O_RDONLY)
    try:
        # The two hints are separate calls. Their values cannot be combined with |.
        for hint in ("POSIX_FADV_SEQUENTIAL", "POSIX_FADV_WILLNEED"):
            if hasattr(os, "posix_fadvise") and hasattr(os, hint):
                try:
                    os.posix_fadvise(fd, 0, 0, getattr(os, hint))
                except OSError:
                    pass
        while True:
            n = os.readv(fd, [view])
            if not n:
                return
            yield n
    finally:
        os.close(fd)


def preload_file_sequential(path, chunk_mb=16, *, once=False, interrupt=None, on_chunk=None):
    """Read a whole file front to back so that later mmap reads hit the OS cache.

    Returns the bytes read. once=True returns 0 if this process already
    preloaded the same file. `interrupt` is called before every chunk and may
    raise. `on_chunk` gets a memoryview that is only valid during the call.
    """
    name = os.path.realpath(os.fspath(path))
    size = int(chunk_mb * MIB)
    if size < v1.ALIGN:
        raise ValueError("chunk_mb is too small")
    with _preload_lock:
        st = os.stat(name)
        key = os.path.normcase(name), st.st_size, st.st_mtime_ns
        if once and key in _preloaded:
            return 0
        start, total = time.perf_counter(), 0
        mem, ptr = v1._anon(size)
        view = memoryview((ctypes.c_ubyte * size).from_address(ptr)).cast("B")
        reads = _chunks_win(name, ptr, size) if v1.WIN else _chunks_posix(name, view, size)
        try:
            if interrupt is not None:
                interrupt()
            for n in reads:
                total += n
                if on_chunk is not None:
                    on_chunk(view[:n])
                if interrupt is not None:
                    interrupt()
        finally:
            reads.close()
            view.release()
            mem.close()
        if total != st.st_size:
            raise OSError(f"Read {total} of {st.st_size} bytes from {name}")
        _preloaded.add(key)
    with v1._lock:
        stats["preload_bytes"] = stats.get("preload_bytes", 0) + total
    seconds = max(time.perf_counter() - start, 1e-9)
    log.info("Preloaded %.2f GiB in %.1f s (%.2f GB/s)", total / GIB, seconds, total / 1e9 / seconds)
    return total


def _preload_gguf(weights, path, interrupt):
    path = Path(path)
    for file in ([path] if path.is_file() else sorted(path.glob("*.gguf"))):
        try:
            size = file.stat().st_size
            if file.suffix.lower() != ".gguf" or size <= PRELOAD_MIN_BYTES:
                continue
            if weights._available_ram() < size + 4 * GIB:
                log.warning("Not preloading the GGUF file: it would push itself out of the file cache")
                continue
            preload_file_sequential(file, once=True, interrupt=interrupt)
        except OSError as error:  # only a cache hint. The encoder reports a file it cannot read
            log.warning("GGUF preload failed: %s", error)


# ---- Prestaging ----

def _on_device(gate, down, device):
    return all(t.device == device for t in (*gate.parts, *down.parts))


def _same_source(a, b):
    """Do two Matrix objects read the same bytes? Each layer builds its own."""
    if (a.fmt, a.shape, len(a.parts)) != (b.fmt, b.shape, len(b.parts)):
        return False
    specs = zip(a._file_parts or [None] * len(a.parts), b._file_parts or [None] * len(b.parts))
    return all(s == t and x.device == y.device and x.dtype == y.dtype and x.shape == y.shape
               and (s is not None or x is y or x.data_ptr() == y.data_ptr())
               for x, y, (s, t) in zip(a.parts, b.parts, specs))


def _spans(total, per_head, batch):
    """Every batch _heads can ask for. Batches never cross a head."""
    return [(h + i, h + min(per_head, i + batch)) for h in range(0, total, per_head) for i in range(0, per_head, batch)]


class _Plan:
    """The first batches of one layer, staged ahead on the reader's own thread.

    `ready` has no holes: spans are staged in order and given back from the end.
    Everything mutable is guarded by the owner's lock.
    """
    def __init__(self, owner, path, gate, down, spans, limit, phase, leave=None):
        self.owner, self.path, self.gate, self.down, self.spans = owner, path, gate, down, spans
        self.limit, self.phase, self.previous = limit, phase, leave
        self.ready = collections.OrderedDict()  # span -> (batch, event, bytes)
        self.next, self.inflight, self.unwanted, self.future = 0, None, set(), None
        self.running = self.stop = self.failed = self.trimmed = self.entered = False
        self.fds = {}
        for bank in (gate, down):
            for spec in bank._file_parts or ():
                if spec is not None and spec[0] not in self.fds:
                    try:
                        self.fds[spec[0]] = owner.undo.files(spec[0])
                    except OSError as error:  # without an entry, stage_to copies from the mmap
                        v1._failed("open", error)

    def kick(self):
        """Go on staging if there is something to do and room for it."""
        with self.owner.lock:
            if self.running or self.stop or self.failed or self.next >= min(self.limit, len(self.spans)):
                return
            if self.owner.held() >= self.owner.cap:
                return
            self.running = True
            try:
                self.future = self.owner.staging._get_pool().submit(self._work)
            except RuntimeError:  # the pool is shutting down
                self.running = False

    def _work(self):
        owner, lock = self.owner, self.owner.lock
        try:
            if not self.entered:
                # A lane only serves the shard at the head of its queue. This thread also ran
                # every read of the previous layer, so that one is finished with its blocks.
                self.entered = True
                if self.previous is not None:
                    owner.undo.ahead.each("leave", self.previous)
                for path, f in self.fds.items():
                    owner.undo.ahead.each("enter", path, f)
            with owner.torch.inference_mode():
                while self._one():
                    pass
        except BaseException as error:  # the reader stages this batch again and reports a real problem
            with lock:
                self.failed, self.inflight, self.running = True, None, False
            v1._count("prestage_errors", 1)
            log.warning("MAGI-2 prestaging stopped for this layer: %s", error)

    def _one(self):
        """Stage one batch. Before False, `running` is cleared in the same block that decided
        to stop, so that no kick() is lost and a newer job's flag is never touched."""
        owner, lock = self.owner, self.owner.lock
        with lock:
            if self.stop or self.next >= min(self.limit, len(self.spans)) or owner.held() >= owner.cap:
                self.running = False
                return False
            a, b = span = self.spans[self.next]
        groups = self.gate.read(a, b, False), self.down.read(a, b, False)
        size = sum(t.nbytes for g in groups for t in g if t.device.type == "cpu")
        if owner.weights._cuda_headroom(owner.device) - size < owner.floor():
            v1._count("prestage_vram_stops", 1)
            with lock:
                self.running = False
            return False
        with lock:
            if self.stop:
                self.running = False
                return False
            self.inflight = span
        files = dict(file_specs=(self.gate.read_file_specs(a, b), self.down.read_file_specs(a, b)),
                     fds=self.fds) if self.fds else {}
        batch, event = owner.staging.stage_to(groups, owner.device, owner.copy_stream, **files)
        with lock:
            self.inflight = None
            self.next += 1
            keep = span not in self.unwanted
            if keep:
                self.ready[span] = batch, event, size
            phase = self.phase
        v1._count(phase + "_batches", 1)
        v1._count(phase + "_bytes", size)
        if not keep:
            v1._count("prestage_dropped", 1)
        return True

    def wait(self):
        if self.future is not None and not self.future.cancel():
            self.future.result()
        with self.owner.lock:
            self.running = False  # a cancelled job never ran its cleanup

    def pause(self):
        with self.owner.lock:
            self.stop = True
        self.wait()

    def take(self, spans):
        """Hand over the batches at the start of `spans` as [(span, item)]. No item: still in flight.

        Batches before the last span that were not asked for had no tokens. Later
        ones stay, because without VRAM headroom the reader asks head by head.
        """
        out, dropped = [], 0
        with self.owner.lock:
            self.stop = True
            for span in spans:
                if span in self.ready:
                    out.append((span, self.ready.pop(span)))
                elif span == self.inflight:
                    out.append((span, None))
                else:
                    break
            for span in [s for s in self.ready if s[0] <= spans[-1][0]]:
                del self.ready[span]
                dropped += 1
            if self.inflight is not None and self.inflight[0] <= spans[-1][0] and self.inflight not in dict(out):
                self.unwanted.add(self.inflight)
        if dropped:
            v1._count("prestage_dropped", dropped)
        return out

    def landed(self, span):
        """The batch that was in flight during take(), or None if it failed."""
        self.future.result()
        with self.owner.lock:
            return self.ready.pop(span, None)

    def trim(self):
        """Give back the last batches if the layer that comes now would lack memory."""
        owner = self.owner
        room = lambda: owner.weights._cuda_headroom(owner.device)
        if not self.ready or room() >= owner.floor():
            return
        with owner.lock:
            self.trimmed, self.limit = True, 0
        self.wait()
        while self.ready and room() < owner.floor():
            self.ready.popitem()
            v1._count("prestage_dropped", 1)

    def abort(self):
        self.pause()
        with self.owner.lock:
            dropped = len(self.ready)
            self.ready.clear()
        if dropped:
            v1._count("prestage_dropped", dropped)
        self.gate = self.down = None  # these keep the shard mapped
        self.fds = {}


class _Prestager:
    """The plans of one StreamingTransformer. Only its worker job runs off the main thread."""
    def __init__(self, torch, weights, stream, undo, model, cross, attn, min_free):
        self.torch, self.weights, self.stream, self.undo, self.model = torch, weights, stream, undo, model
        self.cross, self.attn, self.cap, self.min_free = cross, attn, max(cross, attn), int(min_free * GIB)
        self.staging, self.paths = model._staging, [str(p) for p in model.files[1:]]
        self.lock = threading.RLock()
        self.plan = self.claimed = None  # for a layer to come, and of the layer whose reader is open
        self.queue = ()                  # what that reader has submitted and not used yet
        self.layer = self.path = self.device = self.copy_stream = None
        self.index = self.rows = 0
        self.in_attention = False

    def held(self):
        """Batches in VRAM or on their way there."""
        return len(self.queue) + sum(len(p.ready) for p in (self.plan, self.claimed) if p is not None)

    def floor(self):
        # Attention allocates half of its scratch, Q, K and V, before anything else.
        return max(self.min_free, self.rows * SCRATCH_PER_TOKEN // (2 if self.in_attention else 1))

    def begin_step(self, hidden):
        self.rows, self.device = len(hidden), hidden.device
        self.copy_stream = self.weights._copy_stream(self.device)

    def begin_layer(self, path, index):
        self.path, self.index, self.layer = str(path), index, None
        self.resume()

    def resume(self):
        if self.plan is not None:
            self.plan.trim()
            self.plan.kick()

    def _new(self, path, gate, down, per_head, limit, phase, leave=None):
        spans = _spans(gate.shape[0], per_head, self.model.options.experts_per_batch)
        return _Plan(self, path, gate, down, spans, limit, phase, leave)

    def attention(self):
        """The layer's own matrices exist now. Continue its plan, or start one."""
        moe = getattr(getattr(self.layer, "mlp", None), "moe_mlp", None)
        if moe is not None:
            gate, down, plan = moe.source_W_gate_up, moe.source_W_down, self.plan
            if plan is not None and plan.path == self.path and not (
                    _same_source(plan.gate, gate) and _same_source(plan.down, down)):
                self.drop_plan()
            if self.plan is None and self.attn and not _on_device(gate, down, self.device):
                self.plan = self._new(self.path, gate, down, moe.num_experts, self.attn, "attn_overlap")
            plan = self.plan
            if plan is not None and plan.path == self.path and self.attn:
                with self.lock:
                    plan.phase = "attn_overlap"
                    if not plan.trimmed:
                        plan.limit = max(plan.limit, self.attn)
        self.resume()

    def start_next(self):
        """Begin with the next MoE layer. The current one has nothing left to submit."""
        cache = self.model.cache
        # Until step 1 ends, reading a tensor early could change what gets cached.
        if self.plan is not None or not self.cross or self.layer is None or (cache is not None and not cache.frozen):
            return
        per_head = self.layer.mlp.moe_mlp.num_experts
        try:
            for step in range(1, len(self.paths)):  # wraps into the next denoising step
                i = (self.index + step) % len(self.paths)
                path = self.paths[i]
                if not v2.bank_tensors(v2.header(path).tensors):
                    continue
                handle = self.stream.safe_open(self.model.files[i + 1], framework="pt", device="cpu")  # v3's open view
                shapes = self.layer.mlp.moe_mlp
                gate, down = (self.weights.Matrix(handle, f"block.layers.{i}.mlp.moe_mlp.{name}", bank.shape, cache, source=path)
                              for name, bank in (("W_gate_up", shapes.source_W_gate_up), ("W_down", shapes.source_W_down)))
                if not _on_device(gate, down, self.device):
                    self.plan = self._new(path, gate, down, per_head, self.cross, "cross_layer", self.path)
                    self.plan.kick()
                    return
        except Exception as error:  # run_layer opens the same shard next and reports a real problem
            v1._count("prestage_errors", 1)
            log.warning("MAGI-2 cannot prestage the next layer: %s", error)

    def claim(self, reader):
        """The plan for this reader, or None."""
        plan = self.plan
        if plan is None or plan.path != self.path:
            return None
        if reader.device != self.device or not (
                _same_source(plan.gate, reader.gate) and _same_source(plan.down, reader.down)):
            self.drop_plan()
            return None
        self.claimed, self.plan = plan, None
        return plan

    def drop_plan(self):
        plan, self.plan = self.plan, None
        if plan is not None:
            plan.abort()

    def release(self):
        """Forget what the reader did not use. On return its jobs are over."""
        queue, self.queue = self.queue, ()
        dropped = 0
        while queue:
            span, item, future = queue.popleft()
            dropped += item is not None
            if future is not None and not future.cancel():
                try:
                    future.result()
                except BaseException:
                    pass
        if dropped:
            v1._count("prestage_dropped", dropped)

    def abort(self):
        self.release()
        claimed, self.claimed = self.claimed, None
        if claimed is not None:
            claimed.abort()
        self.drop_plan()
        self.layer, self.in_attention = None, False


class _Undo(v1._Undo):
    """Stops the prestaging before v1 takes the read functions away from it."""
    def __call__(self):
        if v1._installed is self and not self.active:
            while self.owners:
                self.owners.popitem()[1].abort()
        super().__call__()


def install(weights, stream, memory, *, cross_layer_batches=28, attn_overlap_batches=56, min_free_gib=2.0,
            preload_gguf=False, text=None, early_lookahead=True, persistent_handles=True, **options):
    """Install v4 plus prestaging. All v4 options are accepted. Returns v1's reversible undo handle."""
    cross, attn = int(cross_layer_batches), int(attn_overlap_batches)
    old = options.pop("attn_overlap_min_free_gib", None)  # v4's name
    min_free = min_free_gib if old is None else old
    if min(cross, attn, min_free) < 0:
        raise ValueError("Prestaging limits cannot be negative")
    if cross and not (early_lookahead and persistent_handles):
        # The replay lookahead cannot follow two shards, and a second safetensors
        # handle can charge a whole shard of commit on Windows.
        raise ValueError("cross_layer_batches needs early_lookahead and persistent_handles")
    undo = v4.install(weights, stream, memory, attn_overlap_batches=0, early_lookahead=early_lookahead,
                      persistent_handles=persistent_handles, **options)
    with v1._lock:
        stats.update(dict.fromkeys(_COUNTERS, 0))
    undo.__class__, undo.owners = _Undo, {}
    owners = undo.owners

    def patch(obj, name, value):
        undo.saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    try:
        if preload_gguf:
            text = text if text is not None else v4._resolve_sibling(stream, "text")
            encode = text.encode_text

            @functools.wraps(encode)
            def encode_text(path, prompt, device, interrupt=lambda: None, **kwargs):
                _preload_gguf(weights, path, interrupt)
                return encode(path, prompt, device, interrupt, **kwargs)

            patch(text, "encode_text", encode_text)
        if not max(cross, attn):
            return undo

        import torch
        current = contextvars.ContextVar("magi_prestager", default=None)
        T, R = stream.StreamingTransformer, weights.BankReader
        run_layers, close, run_layer = T._run_layers, T.close, stream.run_layer
        load, attention, headroom = stream._load, stream._attention, stream._cuda_headroom
        enter, batches, leave = R.__enter__, R.batches, R.__exit__

        def v5_run_layers(self, hidden, *args, **kwargs):
            if not (hidden.is_cuda and self.options.prefetch and self._staging is not None):
                return run_layers(self, hidden, *args, **kwargs)
            owner = owners.get(self)
            if owner is None:
                owner = owners[self] = _Prestager(torch, weights, stream, undo, self, cross, attn, min_free)
            token = current.set(owner)
            try:
                owner.begin_step(hidden)
                return run_layers(self, hidden, *args, **kwargs)
            except BaseException:
                owner.abort()
                raise
            finally:
                current.reset(token)

        def v5_close(self):
            owner = owners.pop(self, None)
            if owner is not None:
                owner.abort()
            return close(self)

        def v5_run_layer(path, i, *args, **kwargs):
            owner = current.get()
            if owner is None:
                return run_layer(path, i, *args, **kwargs)
            owner.begin_layer(path, i)
            try:
                return run_layer(path, i, *args, **kwargs)
            finally:
                owner.layer = None  # holds this layer's small tensors on the GPU

        def v5_load(*args, **kwargs):
            module = load(*args, **kwargs)
            owner = current.get()
            if owner is not None:
                owner.layer = module
            return module

        def v5_attention(*args, **kwargs):
            owner = current.get()
            if owner is None:
                return attention(*args, **kwargs)
            owner.attention()
            owner.in_attention = True
            try:
                return attention(*args, **kwargs)
            finally:
                owner.in_attention = False

        def v5_headroom(device):
            # _heads falls back to a slower path below 4 GiB. Prestaged batches take the
            # place of batches it would load anyway, so do not count them as used.
            owner = current.get()
            plan = owner.claimed if owner is not None else None
            held = 0
            if plan is not None:
                with owner.lock:
                    held = sum(size for _, _, size in plan.ready.values())
            free = headroom(device)
            return free + held if held and free >= owner.min_free else free

        def v5_enter(self):
            owner = self._v5 = current.get()
            if owner is None:
                return enter(self)
            plan = owner.claim(self)
            if plan is not None and not persistent_handles:
                plan.pause()  # enter() may close a handle whose file was replaced
            out = enter(self)
            if plan is not None and any(self._fds.get(p) is not f for p, f in plan.fds.items()):
                owner.claimed = None
                plan.abort()
            return out

        def v5_batches(self, spans):
            owner = getattr(self, "_v5", None)
            if owner is None or self.pool is None or not spans:
                yield from batches(self, spans)
                return
            spans = list(spans)
            consumer = torch.cuda.current_stream(self.device)
            plan = owner.claimed
            queue = collections.deque((s, item, None) for s, item in (plan.take(spans) if plan is not None else ()))
            owner.queue = queue
            following, started = iter(spans[len(queue):]), False
            final = spans[-1][1] == self.gate.shape[0]  # else __exit__ starts the next layer

            def submit():
                nonlocal started
                span = next(following, None)
                if span is not None:
                    queue.append((span, None, self.pool.submit(self._stage, span)))
                if final and not started and queue[-1][0] == spans[-1]:
                    started = True
                    owner.start_next()
                if owner.plan is not None:
                    owner.plan.kick()

            try:
                submit()  # so the bus has no gap after the last prestaged batch
                while queue:
                    span, item, future = queue.popleft()
                    if future is not None:
                        batch, ready = future.result()
                    else:
                        item = item or plan.landed(span)
                        if item is None:
                            batch, ready = self.pool.submit(self._stage, span).result()
                        else:
                            batch, ready, _ = item
                            v1._count("prestage_used", 1)
                    del item, future  # they would keep this batch alive during the next one
                    submit()
                    consumer.wait_event(ready)
                    for group in batch:
                        for t in group:
                            t.record_stream(consumer)
                    yield batch
                    del batch
            finally:
                if owner.queue is queue:
                    owner.release()

        def v5_exit(self, *exc):
            owner = getattr(self, "_v5", None)
            if owner is None:
                return leave(self, *exc)
            failed = bool(exc) and exc[0] is not None
            # An exception keeps the generator alive, so its own cleanup may not have run yet.
            owner.release()
            plan, owner.claimed = owner.claimed, None
            if plan is not None:
                plan.abort()
            if failed:
                owner.drop_plan()
            out = leave(self, *exc)
            if not failed:
                owner.start_next()
                owner.resume()
            return out

        for obj, name, value in ((T, "_run_layers", v5_run_layers), (T, "close", v5_close),
                                 (stream, "run_layer", v5_run_layer), (stream, "_load", v5_load),
                                 (stream, "_attention", v5_attention), (stream, "_cuda_headroom", v5_headroom),
                                 (R, "__enter__", v5_enter), (R, "batches", v5_batches), (R, "__exit__", v5_exit)):
            patch(obj, name, value)
        return undo
    except BaseException:
        undo()
        raise
