"""Opt-in Windows streaming patch for ComfyUI-MAGI2Wrapper 4ce06d8 .. d24a32a (NOT 185fb57).

    import magi2_win_io as opt
    undo = opt.install(weights_module, stream_module, memory_module, ram_gib=28, experts=32, chunk=1024)
    ...
    undo()          # or: with opt.install(...): ...

Each feature has its own switch so the A/B can be run one change at a time.
Weights read here are the same bytes as the mmap path. No kernel is changed.

Upstream turns every read error into a silent mmap copy. The render stays
correct but slow, so check `stats["errors"]` (must be 0) after every run.
"""
import ctypes
import dataclasses
import logging
import mmap
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ALIGN = 4096            # offset, length and address. Covers 512, 512e and 4Kn volumes
PIECE = 8 * 1024**2     # largest single ReadFile
GIB = 1024**3
WIN = sys.platform == "win32"
log = logging.getLogger(__name__)
stats = {"direct_bytes": 0, "hit_bytes": 0, "prefetch_bytes": 0, "wait_s": 0.0, "errors": 0, "last_error": ""}
_lock = threading.Lock()
_tls = threading.local()
_retired = []           # slots abandoned with a read in flight, kept alive for the kernel
_installed = None
_memcpy = ctypes.memmove  # drops the GIL, and is what upstream uses on Windows since 081575a

if WIN:
    from ctypes import wintypes as W
    # A private WinDLL. use_last_error swaps the Win32 error into ctypes' own
    # thread-local copy right after each call, so Python cannot clobber it.
    _k = ctypes.WinDLL("kernel32", use_last_error=True)
    _INVALID = ctypes.c_void_p(-1).value
    _SHARE = 0x1 | 0x2 | 0x4                  # READ | WRITE | DELETE
    _FLAGS = 0x20000000 | 0x40000000          # NO_BUFFERING | OVERLAPPED
    _EOF, _PENDING, _STATUS_PENDING = 38, 997, 0x103

    class _OV(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                    ("Offset", W.DWORD), ("OffsetHigh", W.DWORD), ("hEvent", W.HANDLE)]

    class _StorageInfo(ctypes.Structure):     # FILE_STORAGE_INFO
        _fields_ = [(n, W.ULONG) for n in ("logical", "physical", "physical_perf", "fs_physical",
                                           "flags", "align_offset", "partition_offset")]

    def _api(name, res, *args):
        fn = getattr(_k, name)
        fn.restype, fn.argtypes = res, args
        return fn

    _CreateFile = _api("CreateFileW", W.HANDLE, W.LPCWSTR, W.DWORD, W.DWORD, ctypes.c_void_p,
                       W.DWORD, W.DWORD, W.HANDLE)
    _CreateEvent = _api("CreateEventW", W.HANDLE, ctypes.c_void_p, W.BOOL, W.BOOL, W.LPCWSTR)
    _ReadFile = _api("ReadFile", W.BOOL, W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.c_void_p, ctypes.POINTER(_OV))
    _GetResult = _api("GetOverlappedResult", W.BOOL, W.HANDLE, ctypes.POINTER(_OV),
                      ctypes.POINTER(W.DWORD), W.BOOL)
    _FileInfo = _api("GetFileInformationByHandleEx", W.BOOL, W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD)
    _CloseHandle = _api("CloseHandle", W.BOOL, W.HANDLE)


def _count(key, n):
    with _lock:
        stats[key] += n


def _failed(what, error):
    with _lock:
        stats["errors"] += 1
        stats["last_error"] = f"{what}: {error}"
        first = stats["errors"] == 1
    if first:
        log.warning("MAGI-2 direct IO %s failed, using the slower mmap path: %s", what, error)


def reset_stats():
    with _lock:
        stats.update({k: type(v)() for k, v in stats.items()})


def _anon(size):
    """Zeroed pages from the OS: 64 KiB aligned on Windows, page aligned elsewhere."""
    m = mmap.mmap(-1, size)
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
    if ptr % ALIGN:
        raise OSError(f"Unaligned buffer at {ptr:#x}")
    return m, ptr


class _Slot:
    """One thread's scratch pages, OVERLAPPED and event, all reused for every read.

    The kernel writes to the first two until the read completes, so they live
    in thread-local storage and not in a frame that an exception can unwind.
    """
    event = None

    def __init__(self):
        self.mem, self.ptr = _anon(PIECE + 2 * ALIGN)
        self.busy = False
        if WIN:
            self.ov, self.got = _OV(), W.DWORD()
            # Without an event, GetOverlappedResult would wait on the shared
            # file handle and wake up for another thread's read.
            self.event = _CreateEvent(None, True, False, None)
            if not self.event:
                raise ctypes.WinError(ctypes.get_last_error())

    def __del__(self):  # runs at thread exit, or each clip's pool would leak its events
        if self.event:
            _CloseHandle(self.event)
            self.event = None


def _slot():
    slot = getattr(_tls, "slot", None)
    if slot is None or slot.busy:
        if slot is not None:
            _retired.append(slot)
        slot = _tls.slot = _Slot()
    return slot


class DirectFile:
    """Unbuffered positional reads. One handle is safe for many threads.

    On Windows OVERLAPPED is essential: a synchronous handle serializes every
    ReadFile, so six threads would still run at queue depth one.
    """
    def __init__(self, path):
        self.path, self.h, self.sector = str(path), None, None
        if not WIN:
            self.h = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
            return
        # The share mode must admit every handle that is already open, and ours
        # stays open, so it must not block a later writer, rename or delete.
        h = _CreateFile(self.path, 0x80000000, _SHARE, None, 3, _FLAGS, None)
        if h in (None, _INVALID):
            raise ctypes.WinError(ctypes.get_last_error())
        self.h = h
        info = _StorageInfo()
        if _FileInfo(h, 16, ctypes.byref(info), ctypes.sizeof(info)):  # FileStorageInfo
            self.sector = info.logical, info.physical
            if info.logical and ALIGN % info.logical:
                self.close()
                raise OSError(f"Unsupported {info.logical} byte sectors for {self.path}")

    def raw(self, ptr, n, off):
        """ptr, n and off must all be ALIGN multiples. Short only at EOF."""
        if self.h is None:
            raise OSError(f"{self.path} is closed")
        if not WIN:
            return os.preadv(self.h, [(ctypes.c_char * n).from_address(ptr)], off)
        slot = _slot()
        ov = slot.ov
        ov.Internal = ov.InternalHigh = 0
        ov.Offset, ov.OffsetHigh, ov.hEvent = off & 0xFFFFFFFF, off >> 32, slot.event
        slot.got.value = 0
        slot.busy = True
        if not _ReadFile(self.h, ptr, n, None, ctypes.byref(ov)):
            err = ctypes.get_last_error()
            if err != _PENDING:  # never queued
                slot.busy = False
                if err == _EOF:
                    return 0
                raise ctypes.WinError(err)
        ok = _GetResult(self.h, ctypes.byref(ov), ctypes.byref(slot.got), True)
        err = 0 if ok else ctypes.get_last_error()
        slot.busy = ov.Internal == _STATUS_PENDING
        if ok or err == _EOF:
            return slot.got.value
        raise ctypes.WinError(err)

    def aligned(self, ptr, off, n):
        """Read [off, off+n) into an aligned buffer and return the offset of its first byte."""
        lead = off % ALIGN
        want = lead + n
        size = -(-want // ALIGN) * ALIGN
        done = 0
        while done < want:
            got = self.raw(ptr + done, min(PIECE, size - done), off - lead + done)
            if got <= 0 or (got % ALIGN and done + got < want):
                raise OSError(f"Short read at {off} in {self.path}")
            done += got
        return lead

    def close(self):
        h, self.h = self.h, None
        if h is not None:
            _CloseHandle(h) if WIN else os.close(h)


def _read_into(f, dst, n, off):
    ptr = _slot().ptr
    done = 0
    while done < n:
        # End each piece on a sector so only the first has a partial head.
        take = min(PIECE - (off + done) % ALIGN, n - done)
        lead = f.aligned(ptr, off + done, take)
        _memcpy(dst + done, ptr + lead, take)
        done += take


class Lookahead:
    """Replay the first `budget` bytes the next shard requested on the previous step.

    Fills the time the disk otherwise idles during attention and dense layers.
    The arena belongs to us, so nothing depends on the Windows file cache.
    Jobs are keyed by DirectFile and not by path, so a replaced file never hits.
    """
    def __init__(self, budget, workers=4):
        self.budget = budget
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="magi-ahead") if budget else None
        self.arena = None
        self.previous, self.current, self.next_path = {}, {}, {}
        self.last, self.job, self.futures = None, {}, []

    def enter(self, path):
        with _lock:
            if self.last is not None:
                self.next_path[self.last] = path
            self.last, self.current[path] = path, []

    def take(self, f, dst, n, off):
        with _lock:
            self.current.setdefault(f.path, []).append((off, n))
            item = self.job.pop((f, off, n), None)
            if item is not None and item["state"] == 0:
                item["state"] = 3  # not started, read it ourselves
                item = None
        if item is None:
            return False
        start = time.perf_counter()
        item["done"].wait()
        _count("wait_s", time.perf_counter() - start)
        if item["state"] != 2:
            return False
        _memcpy(dst, item["ptr"], n)
        _count("hit_bytes", n)
        return True

    def _run(self, f, item):
        with _lock:
            if item["state"]:
                return
            item["state"] = 1
        state = 3
        try:
            item["ptr"] += f.aligned(item["ptr"], item["off"], item["n"])
            state = 2
            _count("prefetch_bytes", item["n"])
        except Exception as error:  # the consumer reads this range itself
            _failed("read-ahead", error)
        finally:
            item["state"] = state
            item["done"].set()

    def drop(self):
        """Wait out workers before their arena space or file can be reused."""
        with _lock:
            for item in self.job.values():
                if item["state"] == 0:
                    item["state"] = 3
            self.job = {}
        futures, self.futures = self.futures, []
        for fut in futures:
            fut.result()

    def leave(self, path, open_file):
        if self.pool is None:
            return
        self.drop()
        self.previous[path] = self.current.pop(path, [])
        nxt = self.next_path.get(path)
        plan = self.previous.get(nxt)
        if not plan:
            return
        try:
            f = open_file(nxt)
            if self.arena is None:
                self.arena = _anon(self.budget)
        except (OSError, MemoryError) as error:
            # Typically "paging file too small": the arena counts as commit.
            _failed("read-ahead setup", error)
            self.close()
            return
        pos, items = 0, []
        for off, n in plan:
            size = -(-(off % ALIGN + n) // ALIGN) * ALIGN
            if pos + size > self.budget:
                break
            items.append(dict(ptr=self.arena[1] + pos, off=off, n=n, state=0, done=threading.Event()))
            pos += size
        with _lock:
            self.job = {(f, it["off"], it["n"]): it for it in items}
        self.futures = [self.pool.submit(self._run, f, it) for it in items]

    def close(self):
        self.drop()
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.shutdown(wait=True)
        arena, self.arena = self.arena, None
        if arena is not None:
            arena[0].close()  # give the memory back now, not at some later GC


class _Files:
    """One open handle per shard, reopened if the file on disk was replaced."""
    def __init__(self, before_close):
        self.open, self.before_close = {}, before_close

    def __call__(self, path):
        st = os.stat(path)
        identity = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
        old = self.open.get(path)
        if old is not None:
            if old[0] == identity:
                return old[1]
            self.before_close()
            self.open.pop(path)[1].close()
        f = DirectFile(path)
        self.open[path] = identity, f
        return f

    def close(self):
        while self.open:
            self.open.popitem()[1][1].close()


class _Undo:
    """Call it, or leave its `with` block, to restore upstream and free everything."""
    def __init__(self, saved, ahead, files, active):
        self.saved, self.ahead, self.files, self.active = saved, ahead, files, active

    def __call__(self):
        global _installed
        if _installed is not self:
            return
        if self.active:
            raise RuntimeError("Cannot uninstall while a MAGI-2 layer is streaming")
        for obj, name, value in reversed(self.saved):
            setattr(obj, name, value)
        _installed = None
        self.ahead.close()
        self.files.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self()


def install(weights, stream, memory, *, direct=True, lookahead_gib=2.25, dense_first=True,
            ram_gib=None, vram_gib=None, experts=None, chunk=None):
    """Patch the already imported backend modules. Returns the function that restores them."""
    global _installed
    if _installed is not None:
        raise RuntimeError("magi2_win_io is already installed. Uninstall it first")
    need = ((weights, "_pread_exact _LIBC_PREAD BankReader HostCache _MIN_CACHE_BYTES"),
            (weights.BankReader, "__enter__ __exit__ _drain_pending"),
            (stream, "supports_readahead"), (memory, "fit_limits"))
    missing = [name for obj, names in need for name in names.split() if not hasattr(obj, name)]
    if missing:
        raise RuntimeError(f"Needs ComfyUI-MAGI2Wrapper 4ce06d8 or later, missing {', '.join(missing)}")
    saved, active = [], set()

    def patch(obj, name, value):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    ahead = Lookahead(int(lookahead_gib * GIB) if direct else 0)
    files = _Files(ahead.drop)

    if direct:
        reader = weights.BankReader
        enter, leave, stock_pread = reader.__enter__, reader.__exit__, weights._pread_exact

        def pread(f, dst, n, off):
            if not isinstance(f, DirectFile):
                return stock_pread(f, dst, n, off)
            try:
                if not ahead.take(f, dst, n, off):
                    _read_into(f, dst, n, off)
                    _count("direct_bytes", n)
            except OSError as error:
                _failed("read", error)
                raise  # upstream copies this tensor from the mmap instead

        def bank_enter(self):
            out = enter(self)
            for path, fd in list(self._fds.items()):
                del self._fds[path]
                os.close(fd)
                try:
                    self._fds[path] = files(path)
                    ahead.enter(path)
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
            for path in paths:
                if exc and exc[0] is not None:
                    ahead.drop()
                else:
                    ahead.leave(path, files)
            return out

        # Windows has no pread. This only has to be non-None to enable the
        # path, but it reports failure if anything ever does call it.
        patch(weights, "_LIBC_PREAD", weights._LIBC_PREAD or (lambda *args: -1))
        patch(weights, "_pread_exact", pread)
        patch(reader, "__enter__", bank_enter)
        patch(reader, "__exit__", bank_exit)
        # ShardWarmer and progressive eviction manage the OS file cache, which
        # these reads bypass. Warming would read every bank from disk twice.
        # Already False on Windows, so this only matters if upstream enables it.
        patch(stream, "supports_readahead", lambda: False)

    if dense_first:
        # Dense matrices fault through mmap on the main thread. Cache all of
        # them (8.44 GiB in INT4) before spending any budget on expert banks.
        get = weights.HostCache.get

        def cache_get(self, handle, key):
            if self.frozen or key in self.tensors:
                return get(self, handle, key)
            left = getattr(self, "_dense_left", int(8.44 * GIB))
            if ".W_gate_up" not in key and ".W_down" not in key:
                value = get(self, handle, key)
                self._dense_left = max(0, left - value.nbytes)
                return value
            vram, ram = self.vram_remaining, self.remaining
            hold_v, hold_r = min(vram, left), max(0, left - vram)
            hold_r = min(ram, hold_r)
            self.vram_remaining, self.remaining = vram - hold_v, ram - hold_r
            value = get(self, handle, key)
            stored = key in self.tensors
            oom = self.vram_remaining == 0 and vram != hold_v and not (
                stored and self.tensors[key].device == self.device)
            stopped = self.remaining == 0 and ram != hold_r and not stored
            if not oom:
                self.vram_remaining += hold_v
            if stopped:  # host memory guard fired for a large bank; preserve only the dense reserve
                if hold_r > 0:
                    self.remaining = hold_r
                    self.frozen = False
                else:
                    self.frozen = self.vram_remaining < weights._MIN_CACHE_BYTES
            else:
                self.remaining += hold_r
            return value

        patch(weights.HostCache, "get", cache_get)

    fit = memory.fit_limits

    def fit_limits(*args, **kwargs):
        # The planner takes min(planned, requested), so UI values cannot raise it.
        safe = fit(*args, **kwargs)
        wanted = dict(ram_cache_gb=ram_gib, vram_cache_gb=vram_gib, experts_per_batch=experts, token_chunk=chunk)
        return dataclasses.replace(safe, **{k: v for k, v in wanted.items() if v is not None})

    patch(memory, "fit_limits", fit_limits)
    _installed = _Undo(saved, ahead, files, active)
    return _installed
