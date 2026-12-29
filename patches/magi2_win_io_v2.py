"""Phase 2 of the lossless streaming patch. Needs magi2_win_io.py next to it, which stays as it was.

    import magi2_win_io_v2 as opt
    undo = opt.install(weights_module, stream_module, memory_module, ram_gib=38, experts=32, chunk=1024,
                       sidecar_dir=r"D:\\magi2-sidecar")

Every switch works alone, so that an A/B can change one thing at a time:

    dense_first      dense matrices get cache space before any expert bank
    cache_scales     so do the expert banks' scale tensors (2.53 GiB in INT4)
    spread_wdown     what is left holds W_down of evenly spaced layers, not a few whole layers
    early_lookahead  read continuously through the whole model, step 1 included. False: v1's read-ahead
    sidecar_dir      read part of every bank from a second drive (see build_d_sidecar.py)

All weights are byte-identical to the mmap path. After a run check `stats`:
`errors` must be 0. `sidecar_errors` counts sidecar data that was refused and
read from the original shard instead, `sidecar_misses` frames that were late.
"""
import bisect
import collections
import ctypes
import ctypes.util
import dataclasses
import functools
import hashlib
import json
import logging
import os
import re
import struct
import sys
import threading
import time
import zlib

import magi2_win_io as v1
from magi2_win_io import ALIGN, GIB, PIECE, DirectFile, _count, _failed, _read_into, reset_stats, stats

MIB = 1024**2
BLOCK = 4 * MIB         # largest read-ahead request
SIDECAR = "d_sidecar"   # .bin and .json
VERSION = 1
MAX_SIDECAR_ERRORS = 16
log = logging.getLogger(__name__)
stats.update(sidecar_bytes=0, sidecar_misses=0, sidecar_errors=0, sidecar_wait_s=0.0)
_tls = threading.local()


# ---- What is in a shard, and in which order a layer reads it ----

Tensor = collections.namedtuple("Tensor", "start end shape dtype")
Header = collections.namedtuple("Header", "tensors sha256")
_BANK = re.compile(r"\.W_(gate_up|down)(?:\.(\w+))?$")


@functools.lru_cache(maxsize=256)
def _header(path, size, mtime_ns):
    with open(path, "rb") as f:
        first = f.read(8)
        n = struct.unpack("<Q", first)[0] if len(first) == 8 else size
        if n > min(size - 8, 100_000_000):
            raise OSError(f"Not a safetensors file: {path}")
        text = f.read(n)
    base = 8 + n
    tensors = {k: Tensor(base + v["data_offsets"][0], base + v["data_offsets"][1], tuple(v["shape"]), v["dtype"])
               for k, v in json.loads(text).items() if k != "__metadata__"}
    if any(not base <= t.start <= t.end <= size for t in tensors.values()):
        raise OSError(f"Incomplete shard: {path}")
    return Header(tensors, hashlib.sha256(first + text).hexdigest())


def header(path):
    st = os.stat(path)
    return _header(str(path), st.st_size, st.st_mtime_ns)


def bank_tensors(tensors):
    """[(key, Tensor)] of the expert banks, in the order BankReader stages them."""
    found = []
    for key, t in tensors.items():
        m = _BANK.search(key)
        if m and m[2] != "comfy_quant" and t.end > t.start:
            found.append((m[1] == "down", m[2] not in (None, "weight"), t.start, key, t))
    return [x[3:] for x in sorted(found)]


def batch_ranges(banks, batch):
    """[(start, end)] of every expert batch, in reading order."""
    rows = max((t.shape[0] for _, t in banks if len(t.shape) == 3), default=0)
    # A tensor without one entry per expert is a small shared table. Those are read on demand.
    sliced = [(t.start, (t.end - t.start) // rows) for _, t in banks
              if rows and t.shape and t.shape[0] == rows and (t.end - t.start) % rows == 0]
    return [(start + lo * width, start + min(rows, lo + batch) * width)
            for lo in range(0, rows, batch) for start, width in sliced]


def cut(start, end, size):
    """Split a range into nearly equal parts of at most `size` bytes, a multiple of ALIGN."""
    parts = max(1, -(-(end - start) // size))
    step = -(-(end - start) // (parts * ALIGN)) * ALIGN
    return [(a, min(step, end - a)) for a in range(start, end, step)]


def split_lanes(ranges, frames):
    """Divide batch ranges over both drives. `frames` is sorted [(off, n, info)] in the sidecar."""
    starts = [f[0] for f in frames]
    main, side = [], []
    for a, b in ranges:
        i = bisect.bisect_left(starts, a)
        if i and starts[i-1] + frames[i-1][1] > a:  # a frame that began in the range before
            a = min(b, starts[i-1] + frames[i-1][1])
        while i < len(frames) and starts[i] < b:
            if starts[i] > a:
                main += [(*c, None) for c in cut(a, starts[i], BLOCK)]
            side.append(frames[i])
            a = min(b, starts[i] + frames[i][1])
            i += 1
        if a < b:
            main += [(*c, None) for c in cut(a, b, BLOCK)]
    return main, side


# ---- Which tensors to cache ----

class CachePlan:
    """Fixes the cached set before step 1, from the headers and the real budgets.

    `where` maps a key to "vram" or "ram". `due` holds the bytes of the
    priority tensors that were not loaded yet, for the case that a budget
    turns out smaller than planned: expert banks may not take their space.
    """
    def __init__(self, shards, vram, ram, minimum, *, dense_first, cache_scales, spread_wdown):
        self.left = {"vram": max(0, vram), "ram": max(0, ram)}
        self.where, self.due = {}, {}
        dense, scales, banks, order = [], [], [], []
        for tensors in shards:
            bank = {key for key, _ in bank_tensors(tensors)}
            for key, t in tensors.items():
                size = t.end - t.start
                # Only these reach HostCache.get. Counting others would reserve space for nothing.
                quantized = key.rpartition(".")[0] + ".comfy_quant" in tensors and not key.endswith(".comfy_quant")
                if size < minimum or not (quantized or (t.dtype == "BF16" and len(t.shape) > 1)):
                    continue
                if key not in bank:
                    dense.append((key, size))
                    order.append((key, size))
                elif _BANK.search(key)[2] not in (None, "weight"):
                    scales.append((key, size))
            for key, t in bank_tensors(tensors):
                if t.end - t.start >= minimum:
                    banks.append((key, t.end - t.start))
                    order.append((key, t.end - t.start))
        first = (dense if dense_first else []) + (scales if cache_scales else [])
        for key, size in first:
            place = self._place(key, size)
            if place:
                self.due[key] = place, size
        if spread_wdown:
            weights = [x for x in banks if _BANK.search(x[0])[2] in (None, "weight")]
            for x in dense:
                self._place(*x)
            for kind in ("down", "gate_up"):
                self._spread([x for x in weights if _BANK.search(x[0])[1] == kind])
        for x in order:  # upstream's order: the first layers, until the space is gone
            self._place(*x)

    def _place(self, key, size):
        if key in self.where:
            return None
        for place in ("vram", "ram"):
            if size <= self.left[place]:
                self.left[place] -= size
                self.where[key] = place
                return place
        return None

    def _spread(self, items):
        if not items:
            return
        size = max(n for _, n in items)
        count = min(len(items), sum(left // size for left in self.left.values()))
        for i in range(count):  # centred, so the first layers go to the read-ahead of the dense layers before them
            self._place(*items[(2 * i + 1) * len(items) // (2 * count)])

    def reserve(self, vram_left):
        """RAM that expert banks must leave for the priority tensors still to come."""
        due = {"vram": 0, "ram": 0}
        for place, size in self.due.values():
            due[place] += size
        return due["ram"] + max(0, due["vram"] - vram_left)


def _planned_get(get, minimum):
    def cache_get(self, handle, key):
        plan = getattr(self, "_magi_plan", None)
        if plan is None or self.frozen or key in self.tensors:
            return get(self, handle, key)
        priority = plan.due.pop(key, None) is not None
        place = plan.where.get(key)
        if place is None:
            return handle.get_tensor(key)
        vram, ram = self.vram_remaining, self.remaining
        hold_v = vram if place == "ram" else 0
        hold_r = 0 if priority else min(ram, plan.reserve(vram))
        self.vram_remaining, self.remaining = vram - hold_v, ram - hold_r
        value = get(self, handle, key)
        self.vram_remaining += hold_v
        if key not in self.tensors and self.remaining == 0 and ram > hold_r:
            # Upstream's low-memory guard fired. Banks stop here, the reserve stays usable.
            self.remaining = hold_r
            self.frozen = not hold_r and self.vram_remaining < minimum()
        else:
            self.remaining += hold_r
        return value
    return cache_get


# ---- Continuous read-ahead from one drive ----

NEW, RUN, READY, LOST = range(4)


class _Block:
    __slots__ = "off", "n", "info", "state", "left", "users", "slot", "ptr", "dead"

    def __init__(self, off, n, info):
        self.off, self.n, self.info = off, n, info
        self.state, self.left, self.users, self.slot, self.ptr, self.dead = NEW, n, 0, None, 0, False


class _Shard:
    """The blocks of one shard in reading order, with an index by file offset."""
    def __init__(self, path, file, blocks):
        self.path, self.file, self.blocks = path, file, blocks
        self.order = sorted(range(len(blocks)), key=lambda i: blocks[i][0])
        self.starts = [blocks[i][0] for i in self.order]


class _Pass:
    """One trip through a shard. The same shard can be queued again for the next step."""
    def __init__(self, shard):
        self.shard, self.next = shard, 0
        self.blocks = [_Block(*b) for b in shard.blocks]


class Lane:
    """Workers keep an arena full with the blocks the model needs next, in order and across shards.

    A reader takes what is there, waits for a block in flight, and reads a
    block that nobody started itself. So a wrong prediction costs time, never
    correctness, and no reader can wait for work that is not running.
    """
    def __init__(self, name, budget, block, workers, load, on_error, *, fetched, hit, missed, waited):
        self.name, self.block, self.load, self.on_error = name, block, load, on_error
        self.stride = block + 2 * ALIGN
        self.slots = int(budget) // self.stride
        self.size = self.slots * self.stride
        self.workers, self.keys = workers, (fetched, hit, missed, waited)
        self.lock = threading.Lock()
        self.work, self.ready = threading.Condition(self.lock), threading.Condition(self.lock)
        self.shards, self.index, self.live = [], {}, collections.deque()
        self.arena, self.threads, self.free = None, [], []
        self.cursor = self.busy = self.users = 0
        self.paused, self.closed, self.broken = True, False, not self.slots

    def program(self, shards):
        """Set the endless sequence to read: [(path, DirectFile, [(off, n, info)])] of one step."""
        self.drain()
        self.shards = [_Shard(*s) for s in shards if s[2]]
        self.index = {s.path: i for i, s in enumerate(self.shards)}

    def start(self, at=0):
        """Begin at a shard, or do nothing if a sequence is already running."""
        if self.broken or not self.shards or (not self.paused and self.live):
            return
        if self.arena is None:
            try:
                self.arena = v1._anon(self.size)
            except (OSError, MemoryError, ValueError) as error:
                # Typically "paging file too small": the arena counts as commit.
                self.broken = True
                self.on_error("arena", error)
                return
            self.free, self.closed = list(range(self.slots)), False
            self.threads = [threading.Thread(target=self._run, name=f"magi-{self.name}", daemon=True)
                            for _ in range(self.workers)]
            for t in self.threads:
                t.start()
        with self.lock:
            self.cursor, self.paused = at, False
            self.work.notify_all()

    def enter(self, path, file):
        """The model starts to read a shard. Usually the one at the head of the queue."""
        i = self.index.get(path)
        if i is None or self.shards[i].file is not file:
            return
        with self.lock:
            if not self.paused and self.live and self.live[0].shard is self.shards[i]:
                return
        self.drain()
        self.start(i)

    def leave(self, path):
        with self.lock:
            if self.live and self.live[0].shard.path == path:
                self._drop(self.live.popleft())
                self.work.notify_all()

    def copy(self, file, base, off, n):
        """Copy [off, off+n) to base + offset. Returns the ranges it does not have."""
        gaps, held, pos, end, missed = [], [], off, off + n, 0

        def gap(a, b):
            if gaps and sum(gaps[-1]) == a:
                a = gaps.pop()[0]
            gaps.append((a, b - a))
        with self.lock:
            now = self.live[0] if self.live else None
            if now is None or now.shard.file is not file:
                return [(off, n)]
            i = max(0, bisect.bisect_right(now.shard.starts, off) - 1)
            while pos < end:
                b = now.blocks[now.shard.order[i]] if i < len(now.blocks) else None
                i += 1
                if b is None or b.off >= end:
                    gap(pos, end)
                    break
                if b.off + b.n <= pos:
                    continue
                if b.off > pos:
                    gap(pos, b.off)
                    pos = b.off
                stop = min(end, b.off + b.n)
                b.left -= stop - pos
                if b.state in (RUN, READY):
                    b.users += 1
                    self.users += 1
                    held.append((b, pos, stop))
                else:
                    missed += b.state == NEW
                    b.state = LOST  # we are here first, so workers skip it
                    gap(pos, stop)
                pos = stop
        for b, a, z in held:
            if b.state == RUN:
                start = time.perf_counter()
                with self.lock:
                    while b.state == RUN:
                        self.ready.wait()
                self._add(3, time.perf_counter() - start)
            good = b.state == READY
            if good:
                v1._memcpy(base + a, b.ptr + a - b.off, z - a)
                self._add(1, z - a)
            else:
                missed += 1
                gaps.append((a, z - a))
            with self.lock:
                b.users -= 1
                self.users -= 1
                self._settle(b)
                if self.paused:
                    self.ready.notify_all()
        if missed:
            self._add(2, missed)
        return gaps

    def drain(self):
        """Forget everything. On return no worker touches the arena or a shard."""
        with self.lock:
            self.paused = True
            while self.live:
                self._drop(self.live.popleft())
            while self.busy or self.users:
                self.ready.wait()

    def close(self):
        """Also give the memory back. The next start() allocates it again."""
        self.drain()
        with self.lock:
            self.closed = True
            self.work.notify_all()
        for t in self.threads:
            t.join()
        self.threads, self.free = [], []
        arena, self.arena = self.arena, None
        if arena is not None:
            arena[0].close()

    def _add(self, which, n):
        if self.keys[which]:
            _count(self.keys[which], n)

    def _drop(self, trip):
        for b in trip.blocks:
            b.dead = True
            if b.state == NEW:
                b.state = LOST
            self._settle(b)

    def _settle(self, b):
        """Free the arena slot once nobody needs it."""
        if b.slot is not None and b.state != RUN and not b.users and (b.dead or b.left <= 0 or b.state == LOST):
            self.free.append(b.slot)
            b.slot, b.state = None, LOST
            self.work.notify()

    def _next(self):
        if self.paused or self.broken or not self.free or not self.shards:
            return None
        while True:
            if self.live:
                trip = self.live[-1]
                while trip.next < len(trip.blocks):
                    b = trip.blocks[trip.next]
                    trip.next += 1
                    if b.state == NEW:
                        b.slot, b.state = self.free.pop(), RUN
                        return b
            if len(self.live) >= 4:
                return None
            self.live.append(_Pass(self.shards[self.cursor]))
            self.cursor = (self.cursor + 1) % len(self.shards)

    def _run(self):
        while True:
            with self.lock:
                while True:
                    if self.closed:
                        return
                    b = self._next()
                    if b is not None:
                        break
                    self.work.wait()
                file = self.live[-1].shard.file
                self.busy += 1
            state = LOST
            try:
                b.ptr = self.load(file, b, self.arena[1] + b.slot * self.stride)
                state = READY
                self._add(0, b.n)
            except Exception as error:  # the reader gets these bytes from the original shard
                self.on_error("read-ahead", error)
            with self.lock:
                self.busy -= 1
                b.state = state
                self._settle(b)
                self.ready.notify_all()


def _load_block(file, b, ptr):
    return ptr + file.aligned(ptr, b.off, b.n)


class _Replay(v1.Lookahead):
    """v1's read-ahead behind the interface of a Lane, for early_lookahead=False."""
    def __init__(self, budget, files):
        super().__init__(budget)
        self.size, self.files = budget, files

    def program(self, shards):
        pass

    def start(self):
        pass

    def enter(self, path, file):
        super().enter(path)

    def leave(self, path):
        super().leave(path, self.files)

    def copy(self, file, base, off, n):
        return [] if self.take(file, base + off, n, off) else [(off, n)]

    def drain(self):
        self.drop()


# ---- The second drive ----

def _sidecar_failed(what, error):
    with v1._lock:
        stats["sidecar_errors"] += 1
        first = stats["sidecar_errors"] == 1
    if first:
        log.warning("MAGI-2 sidecar %s failed, reading the original shard instead: %s", what, error)


class _ZstdLib:
    """Direct libzstd C API via ctypes (works with Git's libzstd.dll on Windows with zero pip install)."""
    def __init__(self, lib):
        self._lib = lib
        self._tls = threading.local()
        lib.ZSTD_createDCtx.restype, lib.ZSTD_createDCtx.argtypes = ctypes.c_void_p, []
        lib.ZSTD_freeDCtx.restype, lib.ZSTD_freeDCtx.argtypes = ctypes.c_size_t, [ctypes.c_void_p]
        lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t
        lib.ZSTD_decompressDCtx.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_createCCtx.restype, lib.ZSTD_createCCtx.argtypes = ctypes.c_void_p, []
        lib.ZSTD_freeCCtx.restype, lib.ZSTD_freeCCtx.argtypes = ctypes.c_size_t, [ctypes.c_void_p]
        lib.ZSTD_compressCCtx.restype = ctypes.c_size_t
        lib.ZSTD_compressCCtx.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.ZSTD_compressBound.restype, lib.ZSTD_compressBound.argtypes = ctypes.c_size_t, [ctypes.c_size_t]
        lib.ZSTD_isError.restype, lib.ZSTD_isError.argtypes = ctypes.c_uint, [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype, lib.ZSTD_getErrorName.argtypes = ctypes.c_char_p, [ctypes.c_size_t]

    class _Ctx:
        def __init__(self, ptr, free):
            self.ptr, self._free = ptr, free
        def __del__(self):
            if self.ptr:
                self._free(self.ptr)
                self.ptr = None

    def _dctx(self):
        c = getattr(self._tls, "dctx", None)
        if c is None:
            p = self._lib.ZSTD_createDCtx()
            if not p:
                raise MemoryError("ZSTD_createDCtx failed")
            c = self._tls.dctx = self._Ctx(p, self._lib.ZSTD_freeDCtx)
        return c.ptr

    def _cctx(self):
        c = getattr(self._tls, "cctx", None)
        if c is None:
            p = self._lib.ZSTD_createCCtx()
            if not p:
                raise MemoryError("ZSTD_createCCtx failed")
            c = self._tls.cctx = self._Ctx(p, self._lib.ZSTD_freeCCtx)
        return c.ptr

    def decompress_into(self, src_ptr, src_n, dst_ptr, dst_n):
        got = self._lib.ZSTD_decompressDCtx(self._dctx(), dst_ptr, dst_n, src_ptr, src_n)
        if self._lib.ZSTD_isError(got):
            msg = self._lib.ZSTD_getErrorName(got).decode("ascii", "replace")
            raise OSError(f"libzstd decompress error: {msg}")
        return got

    def compress(self, data, level):
        view = memoryview(data).cast("B")
        n = len(view)
        bound = self._lib.ZSTD_compressBound(n)
        out = (ctypes.c_ubyte * bound)()
        src = (ctypes.c_ubyte * n).from_buffer(view) if not view.readonly else (ctypes.c_char * n).from_buffer_copy(view)
        got = self._lib.ZSTD_compressCCtx(self._cctx(), out, bound, src, n, int(level))
        if self._lib.ZSTD_isError(got):
            msg = self._lib.ZSTD_getErrorName(got).decode("ascii", "replace")
            raise OSError(f"libzstd compress error: {msg}")
        return bytes(memoryview(out)[:got])


class _ZstdPy:
    def __init__(self, mod):
        self._mod = mod
        self._tls = threading.local()

    def decompress_into(self, src_ptr, src_n, dst_ptr, dst_n):
        d = getattr(self._tls, "d", None)
        if d is None:
            d = self._tls.d = self._mod.ZstdDecompressor()
        packed = (ctypes.c_ubyte * src_n).from_address(src_ptr)
        with d.stream_reader(packed) as reader:
            return reader.readinto((ctypes.c_ubyte * dst_n).from_address(dst_ptr))

    def compress(self, data, level):
        c = getattr(self._tls, f"c_{level}", None)
        if c is None:
            c = self._mod.ZstdCompressor(level=level)
            setattr(self._tls, f"c_{level}", c)
        return c.compress(data)


@functools.lru_cache(maxsize=1)
def _zstd_codec():
    cands = [os.environ.get("MAGI_LIBZSTD")]
    if sys.platform == "win32":
        cands += [
            r"C:\Program Files\Git\mingw64\bin\libzstd.dll",
            r"C:\Program Files\Git\usr\bin\msys-zstd-1.dll",
            r"C:\Program Files (x86)\Git\mingw64\bin\libzstd.dll",
            "libzstd.dll",
            ctypes.util.find_library("libzstd"),
            ctypes.util.find_library("zstd"),
        ]
    else:
        cands += [ctypes.util.find_library("zstd"), "libzstd.so.1", "libzstd.dylib"]
    for c in cands:
        if not c:
            continue
        try:
            lib = ctypes.CDLL(c)
            if hasattr(lib, "ZSTD_decompressDCtx") and hasattr(lib, "ZSTD_compressCCtx"):
                return _ZstdLib(lib)
        except OSError:
            continue
    try:
        import zstandard
        return _ZstdPy(zstandard)
    except ImportError as error:
        raise RuntimeError(
            "Compressed sidecar needs libzstd (e.g. Git's libzstd.dll) or `pip install zstandard`"
        ) from error


class Sidecar:
    """Read-only view of a pack made by build_d_sidecar.py."""
    def __init__(self, folder):
        manifest = os.path.join(folder, SIDECAR + ".json")
        with open(manifest, encoding="utf-8") as f:
            info = json.load(f)
        if info.get("version") != VERSION:
            raise RuntimeError(f"{manifest} has version {info.get('version')}, expected {VERSION}. Build it again")
        self.info, self.frame = info, info["frame_bytes"]
        if not 0 < self.frame <= BLOCK or self.frame % ALIGN:
            raise RuntimeError(f"Invalid frame size in {manifest}")
        if any(f[4] == "zstd" for s in info["shards"].values() for f in s["frames"]):
            self.zstd = _zstd_codec()
        pack = os.path.join(folder, SIDECAR + ".bin")
        self.size = os.path.getsize(pack)
        if self.size != info["pack_bytes"]:
            raise RuntimeError(f"{pack} has {self.size} bytes, expected {info['pack_bytes']}. Build it again")
        self.pack = DirectFile(pack)
        self.checked = {}

    def frames(self, path):
        """Sorted [(off, n, (pack_off, stored, codec, crc))], or [] if the shard is not the one that was packed."""
        entry = self.info["shards"].get(os.path.basename(path))
        if entry is None:
            return []
        st = os.stat(path)
        key = path, st.st_size, st.st_mtime_ns
        if key not in self.checked:
            out, why = [], None
            if (st.st_size, st.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                why = "size or modification time changed"
            elif header(path).sha256 != entry["header_sha256"]:
                why = "header changed"
            else:
                end = 0
                for off, n, at, stored, codec, crc in sorted(entry["frames"]):
                    if not (end <= off and 0 < n <= self.frame and off + n <= st.st_size and 0 < stored <= n
                            and 0 <= at and at + stored <= self.size and codec in ("raw", "zstd")
                            and (codec == "zstd" or stored == n)):
                        out, why = [], "invalid frame table"
                        break
                    end = off + n
                    out.append((off, n, (at, stored, codec, crc)))
            if why:
                _sidecar_failed(f"entry for {path}", why)
            self.checked[key] = out
        return self.checked[key]

    def load(self, file, b, ptr):
        """Read, decode and check one frame. `file` is the original shard, unused here."""
        at, stored, codec, crc = b.info
        if codec == "raw":
            ptr += self.pack.aligned(ptr, at, stored)
        else:
            source = v1._slot().ptr
            source += self.pack.aligned(source, at, stored)
            got = self.zstd.decompress_into(source, stored, ptr, b.n)
            if got != b.n:
                raise OSError(f"Frame at {at} decodes to {got} bytes, expected {b.n}")
        if zlib.crc32((ctypes.c_ubyte * b.n).from_address(ptr)) != crc:
            raise OSError(f"Checksum mismatch in the frame at {at}")
        return ptr

    def close(self):
        self.pack.close()


# ---- Installation ----

class _Lanes:
    """The sidecar first, then the main drive. Whatever both miss is read directly."""
    def __init__(self, lanes, sidecar):
        self.all, self.sidecar, self.key = lanes, sidecar, None

    def read(self, f, dst, n, off):
        base, gaps = dst - off, [(off, n)]
        for lane in self.all:
            gaps = [g for a, m in gaps for g in lane.copy(f, base, a, m)]
        for a, m in gaps:
            _read_into(f, base + a, m, a)
            _count("direct_bytes", m)

    def each(self, method, *args):
        for lane in self.all:
            getattr(lane, method)(*args)

    def drain(self):
        self.each("drain")

    def park(self):  # between clips. The decoder can use the memory
        self.key = None
        self.each("close")

    def close(self):
        self.park()
        if self.sidecar is not None:
            self.sidecar.close()


def install(weights, stream, memory, *, lookahead_gib=3.5, dense_first=True, cache_scales=True, spread_wdown=True,
            early_lookahead=True, sidecar_dir=None, sidecar_gib=1.5, lookahead_workers=4, sidecar_workers=4,
            ram_gib=None, vram_gib=None, experts=None, chunk=None):
    """Patch the already imported backend modules. Returns the function that restores them."""
    if v1._installed is not None:
        raise RuntimeError("magi2_win_io or magi2_win_io_v2 is already installed. Uninstall it first")
    model = stream.StreamingTransformer
    need = ((weights, "_pread_exact _LIBC_PREAD BankReader HostCache _MIN_CACHE_BYTES _host_headroom"),
            (weights.BankReader, "__enter__ __exit__ _drain_pending"),
            (stream, "supports_readahead"), (model, "_run_layers close"), (memory, "fit_limits"))
    missing = [name for obj, names in need for name in names.split() if not hasattr(obj, name)]
    if missing:
        raise RuntimeError(f"Needs ComfyUI-MAGI2Wrapper 4ce06d8 or later, missing {', '.join(missing)}")
    sidecar = Sidecar(sidecar_dir) if sidecar_dir else None  # a wrong folder must not look like a slow drive
    files = v1._Files(lambda: lanes.drain())
    side = []
    if sidecar is not None:
        def failed(what, error):
            _sidecar_failed(what, error)
            if stats["sidecar_errors"] >= MAX_SIDECAR_ERRORS and not side[0].broken:
                side[0].broken = True  # an unplugged drive can take seconds for every error
                log.warning("MAGI-2 sidecar disabled after %d errors", stats["sidecar_errors"])
        side.append(Lane("side", sidecar_gib * GIB, sidecar.frame, sidecar_workers, sidecar.load, failed,
                         fetched=None, hit="sidecar_bytes", missed="sidecar_misses", waited="sidecar_wait_s"))
    if early_lookahead:
        main = Lane("ahead", lookahead_gib * GIB, BLOCK, lookahead_workers, _load_block, _failed,
                    fetched="prefetch_bytes", hit="hit_bytes", missed=None, waited="wait_s")
    else:
        main = _Replay(int(lookahead_gib * GIB), files)
    lanes = _Lanes([*side, main], sidecar)
    options = dict(dense_first=dense_first, cache_scales=cache_scales, spread_wdown=spread_wdown)
    saved, active = [], set()

    def patch(obj, name, value):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    reader = weights.BankReader
    enter, leave, stock_pread = reader.__enter__, reader.__exit__, weights._pread_exact
    run_layers, close = model._run_layers, model.close

    def pread(f, dst, n, off):
        if not isinstance(f, DirectFile):
            return stock_pread(f, dst, n, off)
        try:
            lanes.read(f, dst, n, off)
        except OSError as error:
            _failed("read", error)
            raise  # upstream copies this tensor from the mmap instead

    def bank_enter(self):
        out = enter(self)
        for path, fd in list(self._fds.items()):
            del self._fds[path]
            os.close(fd)
            try:
                f = self._fds[path] = files(path)
                lanes.each("enter", path, f)
            except OSError as error:  # no entry in _fds selects the mmap copy
                _failed("open", error)
        active.add(self)
        return out

    def bank_exit(self, *exc):
        self._drain_pending()  # nothing may still be reading into the slab
        paths = list(self._fds)
        self._fds.clear()  # ours are not CRT descriptors, never os.close them
        try:
            out = leave(self, *exc)
        finally:
            active.discard(self)
        if exc and exc[0] is not None:
            lanes.drain()
        else:
            for path in paths:
                lanes.each("leave", path)
        return out

    def make_plan(cache, shards):
        # The arenas are not allocated or not touched yet, so free RAM still includes them.
        room = weights._host_headroom() - sum(lane.size for lane in lanes.all)
        ram = max(0, min(cache.remaining, room))
        plan = CachePlan(shards, cache.vram_remaining, ram, weights._MIN_CACHE_BYTES, **options)
        if ram < cache.remaining:
            log.warning("MAGI-2 RAM cache planned with %.1f instead of %.1f GiB, to keep 8 GiB free",
                        ram / GIB, cache.remaining / GIB)
        down = [int(m[1]) for m in (re.search(r"\.layers\.(\d+)\..*W_down\.weight$", k) for k in plan.where) if m]
        log.info("MAGI-2 cache plan: %d tensors, W_down of layers %s, %.2f GiB RAM left over",
                 len(plan.where), sorted(down), plan.left["ram"] / GIB)
        return plan

    def prepare(self, on_gpu):
        paths = [str(p) for p in self.files[1:]]
        shards = [header(p).tensors for p in paths]
        cache, cached = self.cache, ()
        if cache is not None:
            if not cache.frozen and getattr(cache, "_magi_plan", None) is None:
                cache._magi_plan = make_plan(cache, shards)
            cached = cache.tensors if cache.frozen else cache._magi_plan.where
        if not on_gpu:
            return
        todo = []
        for path, tensors in zip(paths, shards):
            banks = [x for x in bank_tensors(tensors) if x[0] not in cached]
            if banks:
                todo.append((path, files(path), banks))
        batch = self.options.experts_per_batch
        key = batch, tuple((f, tuple(k for k, _ in banks)) for _, f, banks in todo)
        if key != lanes.key:
            work = []
            for path, f, banks in todo:
                frames = sidecar.frames(path) if sidecar is not None else []
                work.append((path, f, *split_lanes(batch_ranges(banks, batch), frames)))
            main.program([(path, f, a) for path, f, a, _ in work])
            for lane in side:
                lane.program([(path, f, b) for path, f, _, b in work])
            lanes.key = key
        lanes.each("start")

    def patched_run_layers(self, hidden, *args, **kwargs):
        try:
            prepare(self, bool(hidden.is_cuda and self.options.prefetch))
        except (OSError, KeyError, ValueError) as error:
            _failed("planning", error)
        return run_layers(self, hidden, *args, **kwargs)

    def patched_close(self):
        try:
            return close(self)
        finally:
            lanes.park()

    fit = memory.fit_limits

    def fit_limits(*args, **kwargs):
        # The planner takes min(planned, requested), so UI values cannot raise it.
        safe = fit(*args, **kwargs)
        wanted = dict(ram_cache_gb=ram_gib, vram_cache_gb=vram_gib, experts_per_batch=experts, token_chunk=chunk)
        return dataclasses.replace(safe, **{k: v for k, v in wanted.items() if v is not None})

    # Windows has no pread. This only has to be non-None to enable the path,
    # but it reports failure if anything ever does call it.
    patch(weights, "_LIBC_PREAD", weights._LIBC_PREAD or (lambda *args: -1))
    patch(weights, "_pread_exact", pread)
    patch(reader, "__enter__", bank_enter)
    patch(reader, "__exit__", bank_exit)
    # Upstream's own read-ahead fills the OS file cache, which these reads bypass.
    patch(stream, "supports_readahead", lambda: False)
    if any(options.values()):
        patch(weights.HostCache, "get", _planned_get(weights.HostCache.get, lambda: weights._MIN_CACHE_BYTES))
    patch(model, "_run_layers", patched_run_layers)
    patch(model, "close", patched_close)
    patch(memory, "fit_limits", fit_limits)
    v1._installed = v1._Undo(saved, lanes, files, active)
    return v1._installed
