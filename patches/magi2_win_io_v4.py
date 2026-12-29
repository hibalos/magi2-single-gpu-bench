# Adapted from Sand AI MAGI-2 / mesmerlord/ComfyUI-MAGI2Wrapper (`backend/grouped.py`, `backend/weights.py`).
# Modified 2026: added v4 streaming/compute hooks and PCIe attention-overlap staging on top of v1-v3.
# Governed by MAGI Model Community License v1.0 (see THIRD_PARTY_LICENSES/ and NOTICE).

"""Phase 3B lossless Windows MAGI-2 streaming & compute patch (v4) for d24a32a.

    import magi2_win_io_v4 as io
    with io.install(weights, stream, memory,
                    ram_gib=32, experts=32, chunk=1024,
                    sidecar_dir=folder, sidecar_workers=4, sidecar_gib=1.5,
                    verified_sidecar=True, convrot_fuse=True,
                    early_lookahead=True, lookahead_gib=3.5, lookahead_workers=4,
                    block_mb=12, piece_mb=16, staging_workers=2,
                    unchunked_sdpa=True, bm128_grouped=False,
                    attn_overlap_batches=0):
        ...

Built strictly on top of untouched magi2_win_io (v1), v2, and v3:
1. Fixes the unaligned 8 MiB -> (8 MiB + 4 KiB) split-ReadFile bug by sizing
   v1.PIECE >= (block_mb + 4) MiB (and safely growing thread-local _Slot scratch).
2. Enables large-block continuous lookahead (default block_mb=12, piece_mb=16,
   lookahead_workers=4, sidecar_workers=4) using non-pinned _anon arenas (never
   allocates multi-GiB pin_memory on Windows WDDM). Works with both 25% stripe
   sidecars and --mode wdown (Hybrid C) sidecars.
3. Adds toggleable 100% lossless hooks:
   - staging_workers: optimal _staging_copy_workers count for DirectFile (default 2)
   - unchunked_sdpa: attention._FUSED_ELEMENTS = 512 MiB (exact cuDNN SDPA)
   - bm128_grouped: BM=128 / 8-warp / 4-stage grouped BF16 GEMM when
     rows >= len(counts) * 256 (default False on 5070 Ti 480p; toggleable True)
   - attn_overlap_batches: pre-stages up to K expert batches over PCIe H2D on
     copy_stream concurrently during layer attention (0 = disabled)
4. Explicitly instruments replay-miss / fallback direct reads:
   `direct_bytes`, `direct_calls`, `direct_s` (inclusive worker seconds),
   plus `attn_overlap_batches` and `attn_overlap_bytes`.
"""
import collections
import contextvars
import importlib
import os
import threading
import time

import magi2_win_io as v1
import magi2_win_io_v2 as v2
import magi2_win_io_v3 as v3
from magi2_win_io_v2 import ALIGN, GIB, MIB, DirectFile, log, stats, MAX_SIDECAR_ERRORS

_V4_COUNTERS = (
    "direct_calls",
    "direct_s",
    "attn_overlap_batches",
    "attn_overlap_bytes",
)


def reset_stats():
    v3.reset_stats()
    with v1._lock:
        stats["direct_calls"] = 0
        stats["direct_s"] = 0.0
        stats["attn_overlap_batches"] = 0
        stats["attn_overlap_bytes"] = 0


def _ensure_slot_factory():
    """Return a _slot() wrapper that recreates the thread-local buffer if v1.PIECE grew."""
    orig_slot = v1._slot

    def resized_slot():
        slot = getattr(v1._tls, "slot", None)
        need = v1.PIECE + 2 * ALIGN
        if slot is not None and not slot.busy and len(slot.mem) < need:
            try:
                slot.mem.close()
            except BufferError:
                pass
            slot.mem, slot.ptr = v1._anon(need)
        return orig_slot()

    return resized_slot


def _resolve_sibling(module, name):
    pkg = (module.__package__ or "").strip()
    if pkg:
        return importlib.import_module(f"{pkg}.{name}")
    return importlib.import_module(name)


def _install_bm128_grouped(grouped, patch):
    """Toggleable BM=128 / 8-warp / 4-stage grouped BF16 GEMM (PRO 6000 hook)."""
    orig_init = grouped._Groups.__init__

    def init_bm128(self, counts):
        orig_init(self, counts)
        if self.counts and self.rows >= len(self.counts) * 256:
            self.bm = 128

    def fast_bm128(x, w, groups):
        _, n, k = w.shape
        bn, bk = 128, 64
        warps = 8 if groups.bm == 128 else 4
        stages = 4 if groups.bm == 128 else 3
        with grouped.torch.cuda.device(x.device):
            tab = groups.device_table(x.device)
            out = x.new_empty((x.shape[0], n))
            grouped._grouped_kernel[(len(tab) * (n // bn),)](
                x, w, out, tab, n, k, groups.bm, bn, bk,
                num_warps=warps, num_stages=stages,
            )
        return out

    patch(grouped._Groups, "__init__", init_bm128)
    patch(grouped, "_fast", fast_bm128)


class _AttnPrestage:
    """Overlap H2D staging of the current MoE layer's first K batches with attention."""

    def __init__(self, weights, undo, device, staging, max_batches, min_free_gib):
        self.weights = weights
        self.undo = undo
        self.device = device
        self.staging = staging
        self.max_batches = max_batches
        self.min_free_bytes = int(min_free_gib * GIB)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.ready = {}        # (lo, hi) -> (gpu_batch, cuda_event)
        self.future = None
        self.fds = {}
        self.entered_paths = []
        self.gate = self.down = None
        self.copy_stream = weights._copy_stream(device)

    def start(self, moe, batch_size):
        import torch
        gate, down = moe.source_W_gate_up, moe.source_W_down
        if all(t.device == self.device for t in (*gate.parts, *down.parts)):
            return
        self.gate, self.down = gate, down
        # Open DirectFile handles and tell lanes we entered this shard now (during attention).
        for bank in (gate, down):
            for spec in (getattr(bank, "_file_parts", None) or ()):
                if spec is not None and spec[0] not in self.fds:
                    path = spec[0]
                    try:
                        f = self.undo.files(path)
                        self.fds[path] = f
                        self.undo.ahead.each("enter", path, f)
                        self.entered_paths.append(path)
                    except OSError as error:
                        v1._failed("open", error)
        total_experts = gate.shape[0]
        spans = [(lo, min(total_experts, lo + batch_size))
                 for lo in range(0, total_experts, batch_size)][:self.max_batches]
        if not spans:
            return
        pool = self.staging._get_pool()

        @torch.inference_mode()
        def worker():
            for a, b in spans:
                if self.stop.is_set():
                    break
                drv_free, _ = torch.cuda.mem_get_info(self.device)
                cached_free = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
                if drv_free + cached_free < self.min_free_bytes:
                    break
                groups = (gate.read(a, b, False), down.read(a, b, False))
                if self.fds:
                    file_specs = (gate.read_file_specs(a, b), down.read_file_specs(a, b))
                    res = self.staging.stage_to(
                        groups, self.device, self.copy_stream,
                        file_specs=file_specs, fds=self.fds,
                    )
                else:
                    res = self.staging.stage_to(groups, self.device, self.copy_stream)
                nb = sum(t.nbytes for g in groups for t in g if t.device.type == "cpu")
                with self.lock:
                    if self.stop.is_set():
                        # Reader already moved past; discard cleanly.
                        del res
                        break
                    self.ready[(a, b)] = res
                v1._count("attn_overlap_batches", 1)
                v1._count("attn_overlap_bytes", nb)

        self.future = pool.submit(worker)

    def handoff(self):
        """Stop queuing more pre-stage batches and wait for any in-flight batch."""
        self.stop.set()
        fut, self.future = self.future, None
        if fut is not None:
            fut.result()
        with self.lock:
            out = dict(self.ready)
            self.ready.clear()
        return out

    def abort(self):
        """Emergency cleanup if layer fails before BankReader consumes prestaged batches."""
        self.stop.set()
        fut, self.future = self.future, None
        if fut is not None:
            try:
                fut.result()
            except BaseException:
                pass
        with self.lock:
            self.ready.clear()
        self.fds.clear()
        self.entered_paths.clear()


def install(
    weights,
    stream,
    memory,
    *,
    # Storage / lookahead tuning
    early_lookahead=True,
    lookahead_gib=None,
    lookahead_workers=4,
    sidecar_workers=4,
    sidecar_gib=1.5,
    block_mb=12,
    piece_mb=None,
    staging_workers=2,
    # v3 features
    convrot_fuse=True,
    verified_sidecar=False,
    persistent_handles=True,
    cache_small=True,
    # PRO 6000 lossless compute hooks
    unchunked_sdpa=True,
    sdpa_fused_elements=512 * 1024**2,
    bm128_grouped=False,
    attention=None,
    grouped=None,
    # Optional PCIe attention-overlap (0 = disabled)
    attn_overlap_batches=0,
    attn_overlap_min_free_gib=2.6,
    **options,
):
    """Install v4 reversible patch. Returns v1's undo handle (also a context manager)."""
    if v1._installed is not None:
        raise RuntimeError("MAGI-2 streaming patch already installed")
    if block_mb < 1:
        raise ValueError("block_mb must be >= 1")
    if piece_mb is None:
        piece_mb = max(16, int(block_mb) + 4)
    if piece_mb < block_mb:
        raise ValueError("piece_mb must be >= block_mb to avoid unaligned 4 KiB tail splits")
    if lookahead_gib is None:
        lookahead_gib = 3.5 if early_lookahead else 2.25

    # Save pre-install globals that v2/v3 read during install().
    orig_piece = v1.PIECE
    orig_block = v2.BLOCK
    orig_slot = v1._slot
    orig_staging_workers = weights._staging_copy_workers

    v1.PIECE = int(piece_mb * MIB)
    v2.BLOCK = int(block_mb * MIB)
    v1._slot = _ensure_slot_factory()
    if staging_workers is not None:
        sw = max(1, int(staging_workers))
        weights._staging_copy_workers = lambda _sw=sw: _sw

    with v1._lock:
        stats["direct_calls"] = 0
        stats["direct_s"] = 0.0
        stats["attn_overlap_batches"] = 0
        stats["attn_overlap_bytes"] = 0

    try:
        undo = v3.install(
            weights,
            stream,
            memory,
            convrot_fuse=convrot_fuse,
            verified_sidecar=verified_sidecar,
            persistent_handles=persistent_handles,
            cache_small=cache_small,
            early_lookahead=early_lookahead,
            lookahead_gib=lookahead_gib,
            lookahead_workers=lookahead_workers,
            sidecar_workers=sidecar_workers,
            sidecar_gib=sidecar_gib,
            **options,
        )
    except BaseException:
        v1.PIECE = orig_piece
        v2.BLOCK = orig_block
        v1._slot = orig_slot
        weights._staging_copy_workers = orig_staging_workers
        raise

    # Prepend our pre-install globals to undo.saved so they are restored last.
    undo.saved.insert(0, (v1, "PIECE", orig_piece))
    undo.saved.insert(0, (v2, "BLOCK", orig_block))
    undo.saved.insert(0, (v1, "_slot", orig_slot))
    if staging_workers is not None:
        undo.saved.insert(0, (weights, "_staging_copy_workers", orig_staging_workers))

    def patch(module, name, value):
        undo.saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    try:
        # 1. Explicit direct-read (replay/lookahead miss) timing & call-count instrumentation.
        lanes = undo.ahead
        orig_read = lanes.read

        def timed_lanes_read(f, dst, n, off):
            base, gaps = dst - off, [(off, n)]
            for lane in lanes.all:
                gaps = [g for a, m in gaps for g in lane.copy(f, base, a, m)]
            if gaps:
                t0 = time.perf_counter()
                calls = 0
                for a, m in gaps:
                    v1._read_into(f, base + a, m, a)
                    v1._count("direct_bytes", m)
                    calls += 1
                dt = time.perf_counter() - t0
                with v1._lock:
                    stats["direct_calls"] += calls
                    stats["direct_s"] += dt

        lanes.read = timed_lanes_read

        # 2. Unchunked cuDNN SDPA (exact, lossless)
        if unchunked_sdpa:
            attn_mod = attention if attention is not None else _resolve_sibling(stream, "attention")
            patch(attn_mod, "_FUSED_ELEMENTS", int(sdpa_fused_elements))

        # 3. BM=128 / 8-warp / 4-stage grouped BF16 GEMM (toggleable PRO 6000 hook)
        if bm128_grouped:
            grp_mod = grouped if grouped is not None else _resolve_sibling(stream, "grouped")
            _install_bm128_grouped(grp_mod, patch)

        # 4. Optional PCIe Attention-Overlap (pre-stages first K MoE batches during _attention)
        if attn_overlap_batches > 0:
            import torch

            layer_ctx = contextvars.ContextVar("magi_v4_prestage", default=None)
            orig_run_layer = stream.run_layer
            orig_layer_cls = stream.m.TransformerLayer
            orig_attn = stream._attention
            orig_enter = weights.BankReader.__enter__
            orig_batches = weights.BankReader.batches
            orig_exit = weights.BankReader.__exit__

            def v4_layer_factory(*args, **kw):
                layer = orig_layer_cls(*args, **kw)
                st = layer_ctx.get()
                if st is not None:
                    st["layer"] = layer
                return layer

            def v4_attention(a, x, rope, ctx, opts):
                st = layer_ctx.get()
                layer = st.get("layer") if st is not None else None
                moe = getattr(getattr(layer, "mlp", None), "moe_mlp", None)
                if (
                    moe is not None
                    and st.get("staging") is not None
                    and x.is_cuda
                    and opts.prefetch
                ):
                    pre = _AttnPrestage(
                        weights,
                        undo,
                        x.device,
                        st["staging"],
                        int(attn_overlap_batches),
                        float(attn_overlap_min_free_gib),
                    )
                    st["pre"] = pre
                    pre.start(moe, opts.experts_per_batch)
                return orig_attn(a, x, rope, ctx, opts)

            def v4_run_layer(path, i, hidden, rope, ctx, cfg, opts=weights.Swap(),
                             interrupt=lambda: None, cache=None, *, staging=None, on_consumed=None):
                st = {"layer": None, "pre": None, "staging": staging}
                tok = layer_ctx.set(st)
                try:
                    return orig_run_layer(
                        path, i, hidden, rope, ctx, cfg, opts, interrupt, cache,
                        staging=staging, on_consumed=on_consumed,
                    )
                finally:
                    layer_ctx.reset(tok)
                    pre = st.get("pre")
                    if pre is not None:
                        pre.abort()

            def v4_bank_enter(self):
                st = layer_ctx.get()
                pre = st.get("pre") if st is not None else None
                if pre is not None and pre.gate is self.gate and pre.down is self.down:
                    self._v4_prestaged = pre.handoff()
                    st["pre"] = None
                else:
                    self._v4_prestaged = None
                return orig_enter(self)

            def v4_bank_batches(self, spans):
                prestaged = getattr(self, "_v4_prestaged", None)
                if not prestaged or self.pool is None or not spans:
                    yield from orig_batches(self, spans)
                    return
                consumer = torch.cuda.current_stream(self.device)
                # Keep PCIe H2D 100% busy from attention through batch 127 with bounded VRAM:
                # only submit a new span as an earlier span is popped, so live GPU buffers
                # never exceed the prestaged count K (and drain down as compute outruns H2D).
                queue = collections.deque()
                next_submit = 0
                while next_submit < len(spans) and spans[next_submit] in prestaged:
                    queue.append((True, prestaged.pop(spans[next_submit])))
                    next_submit += 1
                # Discard any unrouted prestaged spans immediately to free VRAM.
                prestaged.clear()
                self._v4_prestaged = None
                # Seed 1 streaming future right away so copy_stream has zero bubble after batch K-1.
                if next_submit < len(spans):
                    queue.append((False, self.pool.submit(self._stage, spans[next_submit])))
                    next_submit += 1
                try:
                    while queue:
                        is_ready, item = queue.popleft()
                        if is_ready:
                            batch, ready = item
                        else:
                            batch, ready = item.result()
                        if next_submit < len(spans):
                            queue.append((False, self.pool.submit(self._stage, spans[next_submit])))
                            next_submit += 1
                        consumer.wait_event(ready)
                        for group in batch:
                            for t in group:
                                t.record_stream(consumer)
                        yield batch
                        del batch
                finally:
                    while queue:
                        is_ready, item = queue.popleft()
                        if not is_ready and not item.cancel():
                            try:
                                item.result()
                            except BaseException:
                                pass
                    self._drain_pending()

            def v4_bank_exit(self, *exc):
                prestaged = getattr(self, "_v4_prestaged", None)
                if prestaged:
                    prestaged.clear()
                self._v4_prestaged = None
                return orig_exit(self, *exc)

            patch(stream.m, "TransformerLayer", v4_layer_factory)
            patch(stream, "_attention", v4_attention)
            patch(stream, "run_layer", v4_run_layer)
            patch(weights.BankReader, "__enter__", v4_bank_enter)
            patch(weights.BankReader, "batches", v4_bank_batches)
            patch(weights.BankReader, "__exit__", v4_bank_exit)

        return undo
    except BaseException:
        undo()
        raise
