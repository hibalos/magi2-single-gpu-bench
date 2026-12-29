"""Copy part of every expert bank to a second drive, for magi2_win_io_v2's sidecar_dir.

    python build_d_sidecar.py C:\\path\\to\\MAGI-2-INT4-ConvRot D:\\magi2-sidecar --verify
    python build_d_sidecar.py C:\\path\\to\\MAGI-2-INT4-ConvRot D:\\magi2-sidecar --verify-only

The shards are only read. Everything is written to <sidecar_dir>: d_sidecar.bin
and d_sidecar.json. An older sidecar there stays valid until the new one is complete.

--ratio is the share of the expert weights that the second drive serves. Best is
D / (C + D), with D as its raw speed divided by the compression ratio (about 0.79).

Modes, by what the ratio selects:
    stripe        the last experts of every --batch experts. Both drives work all the time (default)
    tail-experts  the last experts of every bank. Needs sidecar_gib >= 2
    wdown         the end of W_down, and of W_gate_up only beyond a ratio of 1/3. Needs sidecar_gib >= 2
"""
import argparse
import collections
import ctypes
import json
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import magi2_win_io_v2 as v2
from magi2_win_io_v2 import ALIGN, GIB, MIB, SIDECAR


def bank_weights(tensors):
    return [(k, t) for k, t in v2.bank_tensors(tensors) if len(t.shape) == 3]


def select(banks, mode, ratio, batch):
    """[(start, end)] byte ranges for the sidecar, in the order the model reads them."""
    if mode == "wdown":
        want, out = round(ratio * sum(t.end - t.start for _, t in banks)), []
        for _, t in reversed(banks):  # W_down is last
            width = (t.end - t.start) // t.shape[0]
            rows = min(t.shape[0], round(want / width))
            want = max(0, want - rows * width)
            out.append((t.end - rows * width, t.end))
        keep = out
    elif mode == "tail-experts":
        keep = [(t.end - round(ratio * t.shape[0]) * ((t.end - t.start) // t.shape[0]), t.end) for _, t in banks]
    else:
        keep = []
        for _, t in banks:
            width = (t.end - t.start) // t.shape[0]
            for lo in range(0, t.shape[0], batch):
                hi = min(t.shape[0], lo + batch)
                keep.append((t.start + (hi - round(ratio * (hi - lo))) * width, t.start + hi * width))
    keep = sorted((a, b) for a, b in keep if b > a)
    out = []
    for a, b in v2.batch_ranges(banks, batch):
        out += [(max(a, x), min(b, y)) for x, y in keep if x < b and y > a]
    return out


def shards(root):
    out = []
    for path in sorted(Path(root).glob("*.safetensors")):
        banks = bank_weights(v2.header(path).tensors)
        if banks:
            out.append((path, banks))
    if not out:
        sys.exit(f"No MAGI-2 expert banks in {root}")
    return out


def identity(path):
    st = os.stat(path)
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, header_sha256=v2.header(path).sha256)


def read(f, off, n):
    buf = (ctypes.c_ubyte * n)()
    v2._read_into(f, ctypes.addressof(buf), n, off)
    return memoryview(buf).cast("B")


def encoder(codec, level):
    if codec == "raw":
        return lambda data: ("raw", data)
    z = v2._zstd_codec()

    def encode(data):
        packed = z.compress(data, level)
        # Not worth decoding for less than 3 percent.
        return ("zstd", packed) if len(packed) < .97 * len(data) else ("raw", data)
    return encode


def ordered(pool, fn, items, ahead):
    """pool.map with a bounded number of results in memory."""
    queue = collections.deque()
    for item in items:
        queue.append(pool.submit(fn, item))
        if len(queue) >= ahead:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


class Progress:
    def __init__(self, what, total):
        self.what, self.total, self.done, self.t0, self.last = what, total, 0, time.perf_counter(), 0.0

    def add(self, n):
        self.done += n
        now = time.perf_counter()
        if now - self.last > 2 or self.done == self.total:
            self.last = now
            print(f"\r{self.what} {self.done / GIB:7.2f} / {self.total / GIB:.2f} GiB, "
                  f"{self.done / 1e9 / max(1e-9, now - self.t0):.2f} GB/s ", end="", flush=True)


def build(dit, out, *, ratio, mode, codec, level, frame, batch, threads):
    found = shards(dit)
    jobs = [(path, [(off, n) for a, b in select(banks, mode, ratio, batch) for off, n in v2.cut(a, b, frame)])
            for path, banks in found]
    raw = sum(n for _, frames in jobs for _, n in frames)
    whole = sum(t.end - t.start for _, banks in found for _, t in banks)
    if not raw:
        sys.exit("The ratio selects nothing")
    print(f"{len(jobs)} shards, {raw / GIB:.2f} of {whole / GIB:.2f} GiB expert weights ({raw / whole:.1%}), {mode}, {codec}")
    out.mkdir(parents=True, exist_ok=True)
    need = raw * (.85 if codec == "zstd" else 1) + GIB / 4
    free = shutil.disk_usage(out).free
    if free < need:
        sys.exit(f"{out} has {free / GIB:.1f} GiB free, needs about {need / GIB:.1f}")
    encode = encoder(codec, level)
    pack, manifest = out / (SIDECAR + ".bin"), out / (SIDECAR + ".json")
    new_pack, new_manifest = out / (SIDECAR + ".bin.tmp"), out / (SIDECAR + ".json.tmp")
    info = dict(version=v2.VERSION, frame_bytes=frame, mode=mode, ratio=ratio, batch=batch, codec=codec, level=level,
                shards={})
    progress, at = Progress("Packing", raw), 0
    try:
        with open(new_pack, "wb", buffering=0) as target, ThreadPoolExecutor(threads) as pool:
            for path, frames in jobs:
                before, table, f = identity(path), [], v2.DirectFile(path)

                def one(job):
                    data = read(f, *job)
                    return (*job, zlib.crc32(data), *encode(data))
                try:
                    for off, n, crc, kind, data in ordered(pool, one, frames, 4 * threads):
                        table.append([off, n, at, len(data), kind, crc])
                        padded = bytes(data) + bytes(-len(data) % ALIGN)  # no sector is read for two frames
                        if target.write(padded) != len(padded):
                            raise OSError("Short write")
                        at += len(padded)
                        progress.add(n)
                finally:
                    f.close()
                if identity(path) != before:
                    raise OSError(f"{path} changed while it was read")
                info["shards"][path.name] = dict(before, frames=table)
            os.fsync(target.fileno())
        info["pack_bytes"] = at
        with open(new_manifest, "w", encoding="utf-8") as f:
            json.dump(info, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        # A crash between these two pairs a new pack with an old table. Its size or checksums reject that.
        try:
            os.replace(new_pack, pack)
        except PermissionError as error:
            raise PermissionError(f"{pack} is in use. Close ComfyUI, then build again. The old sidecar is unchanged") from error
        os.replace(new_manifest, manifest)
    finally:
        new_pack.unlink(missing_ok=True)
        new_manifest.unlink(missing_ok=True)
    stored = sum(f[3] for s in info["shards"].values() for f in s["frames"])
    print(f"\nWrote {pack}: {at / GIB:.2f} GiB, stored size {stored / raw:.1%} of the original")
    return info


def verify(dit, out, *, threads):
    """Decode every frame with the code the model uses and compare it with the shard."""
    side = v2.Sidecar(str(out))
    progress = Progress("Verifying", sum(f[1] for s in side.info["shards"].values() for f in s["frames"]))
    bad = []
    try:
        with ThreadPoolExecutor(threads) as pool:
            for name, entry in side.info["shards"].items():
                path = str(Path(dit) / name)
                frames = side.frames(path) if os.path.isfile(path) else []
                if len(frames) != len(entry["frames"]):
                    bad.append(f"{name}: missing or not the shard that was packed")
                    continue
                f = v2.DirectFile(path)

                def one(frame):
                    off, n, _ = frame
                    room = (ctypes.c_ubyte * (n + 3 * ALIGN))()
                    ptr = -(-ctypes.addressof(room) // ALIGN) * ALIGN
                    try:
                        ptr = side.load(None, v2._Block(*frame), ptr)
                    except Exception as error:
                        return n, f"{name} at {off}: {error}"
                    same = memoryview((ctypes.c_ubyte * n).from_address(ptr)).cast("B") == read(f, off, n)
                    return n, None if same else f"{name} at {off}: differs"
                try:
                    for n, error in ordered(pool, one, frames, 4 * threads):
                        progress.add(n)
                        if error:
                            bad.append(error)
                finally:
                    f.close()
    finally:
        side.close()
    print(f"\n{'PASS: every frame is byte-identical' if not bad else 'FAIL'}")
    for line in bad[:20]:
        print(" ", line)
    return not bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dit_dir", type=Path)
    p.add_argument("sidecar_dir", type=Path)
    p.add_argument("--ratio", type=float, default=.28)
    p.add_argument("--mode", choices=("stripe", "tail-experts", "wdown"), default="stripe")
    p.add_argument("--codec", choices=("zstd", "raw"), default="zstd")
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--frame-mb", type=float, default=2, help="up to 4")
    p.add_argument("--batch", type=int, default=32, help="experts per batch of the later run")
    p.add_argument("--threads", type=int, default=max(2, min(12, (os.cpu_count() or 4) // 2)))
    p.add_argument("--verify", action="store_true", help="compare every frame with the shards after building")
    p.add_argument("--verify-only", action="store_true", help="check an existing sidecar")
    a = p.parse_args(argv)
    frame = int(a.frame_mb * MIB)
    if not 0 < a.ratio <= 1 or a.batch < 1 or a.threads < 1 or not 0 < frame <= v2.BLOCK or frame % ALIGN:
        p.error("Invalid --ratio, --batch, --threads or --frame-mb")
    if a.dit_dir.resolve() == a.sidecar_dir.resolve():
        p.error("The sidecar needs its own folder")
    if not a.verify_only:
        build(a.dit_dir, a.sidecar_dir, ratio=a.ratio, mode=a.mode, codec=a.codec, level=a.level, frame=frame,
              batch=a.batch, threads=a.threads)
    if a.verify or a.verify_only:
        return 0 if verify(a.dit_dir, a.sidecar_dir, threads=a.threads) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
