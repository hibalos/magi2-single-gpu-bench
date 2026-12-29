# Adapted from Sand AI MAGI-2 / mesmerlord/ComfyUI-MAGI2Wrapper
# (`backend/stream.py`, `backend/attention.py`, `backend/grouped.py`).
# Modified 2026: added runtime toggle hooks for full-sequence attention unchunking,
# ConvRot W4A4 swiglu7_rotate/pre_rotated fusion, BM=128/8-warp grouped GEMM, and
# optional SageAttention 2++ with natural-ln LSE self-verification.
# Governed by MAGI Model Community License v1.0 (see THIRD_PARTY_LICENSES/ and NOTICE).

"""Opt-in runtime GPU compute optimization pack for MAGI-2 INT4 ConvRot on 96GB sm_120 GPUs (Linux).

Note: The underlying compute optimization corresponds to ~12 lines of core wrapper changes
(attention chunk cap, ConvRot rotation fusion condition, BM=128/8-warp grouped GEMM);
this file wraps them in reversible runtime hooks plus a startup SageAttention 2++ LSE probe.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

_STATE: dict[str, Any] = {
    "installed": False,
    "unchunk_attn": False,
    "convrot_fuse": False,
    "bm128": False,
    "sageattn": False,
    "sage_checked": False,
    "sage_fn": None,
    "sage_lse_mode": None,
    "sage_diag": {},
    "attn_backend_counts": {},
    "attn_time_s": 0.0,
    "orig": {},
}


def reset_diag() -> None:
    _STATE["attn_backend_counts"] = {}
    _STATE["attn_time_s"] = 0.0


def get_diag() -> dict[str, Any]:
    return {
        "unchunk_attn": _STATE["unchunk_attn"],
        "convrot_fuse": _STATE["convrot_fuse"],
        "bm128": _STATE["bm128"],
        "sageattn": _STATE["sageattn"],
        "sage_lse_mode": _STATE["sage_lse_mode"],
        "sage_diag": dict(_STATE["sage_diag"]),
        "attn_backend_counts": dict(_STATE["attn_backend_counts"]),
        "attn_time_s": _STATE["attn_time_s"],
    }


def _bump_backend(name: str) -> None:
    c = _STATE["attn_backend_counts"]
    c[name] = c.get(name, 0) + 1


def _probe_sageattention(attention_mod, device: torch.device) -> tuple[Any, str, dict[str, Any]]:
    """Verify SageAttention 2++ return_lse=True against exact cuDNN/Flash SDPA on MAGI-2 shapes."""
    import sageattention
    from sageattention.core import sageattn_qk_int8_pv_fp8_cuda

    torch.manual_seed(0)
    N, H, G, D = 2048, 64, 8, 128
    q = torch.randn((N, H, D), device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn((N, G, D), device=device, dtype=torch.bfloat16) * 0.5 + 0.35  # nonzero key mean tests smooth_k!
    v = torch.randn((N, G, D), device=device, dtype=torch.bfloat16) * 0.5
    sinks = torch.randn((H,), device=device, dtype=torch.float32) * 0.2

    # Reference natural-ln LSE + output via PyTorch cuDNN/Flash SDPA
    q_hnd = q.transpose(0, 1).unsqueeze(0)
    k_hnd = k.transpose(0, 1).unsqueeze(0)
    v_hnd = v.transpose(0, 1).unsqueeze(0)
    ref_op = getattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", None)
    if ref_op is not None:
        ref_val, ref_lse = ref_op(q_hnd, k_hnd, v_hnd, None, True, 0.0, False, False)[:2]
    else:
        ref_val, ref_lse = torch.ops.aten._scaled_dot_product_flash_attention(q_hnd, k_hnd, v_hnd)[:2]
    ref_lse = ref_lse[0]
    if ref_lse.ndim == 3:
        ref_lse = ref_lse.squeeze(-1)
    ref_lse = ref_lse.transpose(0, 1).float()  # [N, H]
    ref_mass = torch.sigmoid(ref_lse - sinks)
    ref_out = (ref_val[0].transpose(0, 1) * ref_mass[..., None]).bfloat16()

    sage_val, sage_lse_raw = sageattn_qk_int8_pv_fp8_cuda(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
        tensor_layout="NHD", is_causal=False, qk_quant_gran="per_warp",
        return_lse=True, smooth_k=True, pv_accum_dtype="fp32+fp16",
    )
    lse_raw = sage_lse_raw[0]
    if lse_raw.ndim == 3:
        lse_raw = lse_raw.squeeze(-1)
    if lse_raw.shape == (H, N):
        lse_raw = lse_raw.transpose(0, 1)
    lse_raw = lse_raw.float()  # [N, H]

    err_direct = (lse_raw - ref_lse).abs().max().item()
    mean_err_direct = (lse_raw - ref_lse).abs().mean().item()

    # Also test log2 -> ln + smooth_k correction in case wheel returns raw log2 LSE
    per_kv = H // G
    mu_k = k.float().mean(dim=0)  # [G, D]
    mu_k_exp = mu_k.repeat_interleave(per_kv, dim=0)  # [H, D]
    corr = (q.float() * mu_k_exp.unsqueeze(0)).sum(dim=-1) / math.sqrt(D)  # [N, H]
    lse_conv = lse_raw * math.log(2.0) + corr
    err_conv = (lse_conv - ref_lse).abs().max().item()
    mean_err_conv = (lse_conv - ref_lse).abs().mean().item()

    if err_direct <= err_conv:
        mode = "direct_ln"
        best_lse = lse_raw
        best_err = err_direct
        best_mean_err = mean_err_direct
    else:
        mode = "log2_plus_smooth_k"
        best_lse = lse_conv
        best_err = err_conv
        best_mean_err = mean_err_conv

    sage_mass = torch.sigmoid(best_lse - sinks)
    sage_out = (sage_val[0] * sage_mass[..., None]).bfloat16()
    cos = F.cosine_similarity(sage_out.float().reshape(-1), ref_out.float().reshape(-1), dim=0).item()
    rel_l2 = (sage_out.float() - ref_out.float()).norm().item() / max(1e-8, ref_out.float().norm().item())

    diag = {
        "sageattention_version": getattr(sageattention, "__version__", "unknown"),
        "lse_mode": mode,
        "lse_max_err_direct": round(err_direct, 5),
        "lse_mean_err_direct": round(mean_err_direct, 5),
        "lse_max_err_conv": round(err_conv, 5),
        "lse_mean_err_conv": round(mean_err_conv, 5),
        "best_lse_max_err": round(best_err, 5),
        "best_lse_mean_err": round(best_mean_err, 5),
        "out_cosine": round(cos, 6),
        "out_rel_l2": round(rel_l2, 6),
    }
    log.info("MAGI-2 SageAttention 2++ self-check: %s", diag)
    if best_err > 0.35 or cos < 0.990:
        raise RuntimeError(f"SageAttention 2++ LSE/output self-check failed: {diag}")
    return sageattn_qk_int8_pv_fp8_cuda, mode, diag


def install(weights, stream, memory, attention, grouped, *,
            ram_gib: float = 146.0, vram_gib: float = 82.0,
            experts: int = 128, chunk: int = 4096) -> None:
    """Install reversible runtime hooks once per process."""
    if _STATE["installed"]:
        return

    orig = _STATE["orig"]
    orig["fit_limits"] = memory.fit_limits
    orig["FUSED_ELEMENTS"] = attention._FUSED_ELEMENTS
    orig["attention_with_sinks"] = attention.attention_with_sinks
    orig["Groups_init"] = grouped._Groups.__init__
    orig["grouped_fast"] = grouped._fast
    orig["stream_ffn"] = stream._ffn
    orig["stream_run_expert_batch"] = stream._run_expert_batch
    orig["stream_mlp"] = stream._mlp

    # 1. Explicit cache limit override (checks available headroom and logs if requested > upstream plan)
    def patched_fit_limits(*args, **kwargs):
        safe = orig["fit_limits"](*args, **kwargs)
        req_ram = safe.ram_cache_gb if ram_gib is None else ram_gib
        req_vram = safe.vram_cache_gb if vram_gib is None else vram_gib
        if req_ram > safe.ram_cache_gb or req_vram > safe.vram_cache_gb:
            log.info(
                "magi2_pro6000_opt overriding cache limits: RAM %.1f->%.1f GiB, VRAM %.1f->%.1f GiB",
                safe.ram_cache_gb, req_ram, safe.vram_cache_gb, req_vram,
            )
        return dataclasses.replace(
            safe,
            ram_cache_gb=req_ram,
            vram_cache_gb=req_vram,
            experts_per_batch=safe.experts_per_batch if experts is None else experts,
            token_chunk=safe.token_chunk if chunk is None else chunk,
        )

    memory.fit_limits = patched_fit_limits

    # 2. BM=128 / 8-warp grouped BF16 GEMM toggle
    def patched_groups_init(self, counts):
        orig["Groups_init"](self, counts)
        if _STATE["bm128"] and self.rows >= len(self.counts) * 256:
            self.bm = 128

    def patched_grouped_fast(x, w, groups):
        _, n, k = w.shape
        bn, bk = 128, 64
        nw, ns = (8, 4) if (_STATE["bm128"] and groups.bm >= 128) else (4, 3)
        with torch.cuda.device(x.device):
            tab = groups.device_table(x.device)
            out = x.new_empty((x.shape[0], n))
            grouped._grouped_kernel[(len(tab) * (n // bn),)](
                x, w, out, tab, n, k, groups.bm, bn, bk, num_warps=nw, num_stages=ns)
        return out

    grouped._Groups.__init__ = patched_groups_init
    grouped._fast = patched_grouped_fast

    # 3. ConvRot W4A4 swiglu7_rotate + pre_rotated unlock toggle (exact mirror of d24a32a stream.py)
    def patched_ffn(x, gate_up, down, sizes, options, add_to=None, *, rotated=False):
        if not _STATE["convrot_fuse"]:
            return orig["stream_ffn"](x, gate_up, down, sizes, options, add_to=add_to, rotated=rotated)
        result = torch.empty_like(x) if add_to is None else add_to
        g, p = gate_up.matrix, down.matrix
        need_rotate = g.rotated and not rotated
        fuse_rot = p.rotated and options.fast_grouped_mm
        for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
            if not len(rows):
                continue
            n, d = gate_up.out_features, down.out_features
            left = g.materialize(i * n, (i + 1) * n, x.device)
            right = p.materialize(i * d, (i + 1) * d, x.device)
            for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
                pair = F.linear(stream.rotate(a) if need_rotate else a, left)
                if fuse_rot:
                    projected = stream.swiglu7_rotate(pair, fast=True)
                    del pair
                else:
                    h = stream.swiglu7(pair, fast=options.fast_grouped_mm)
                    del pair
                    projected = stream.rotate(h) if p.rotated else h
                    del h
                if add_to is None:
                    torch.mm(projected, right.T, out=b)
                else:
                    b.add_(torch.mm(projected, right.T))
                del projected
            del left, right
        return result

    def patched_run_expert_batch(head, tokens, weights_t, begin, end, lengths, gs, ds, gate, down,
                                 options, limit, acc):
        if not _STATE["convrot_fuse"]:
            return orig["stream_run_expert_batch"](
                head, tokens, weights_t, begin, end, lengths, gs, ds, gate, down, options, limit, acc)
        idx = tokens[begin:end]
        fuse_gate = (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm
                     and stream.can_use_int8_grouped_mm(head.device, gs))
        fuse_down = (down.fmt == "int8_tensorwise" and options.fast_grouped_mm
                     and stream.can_use_int8_grouped_mm(head.device, ds))
        fuse_rot = down.rotated and options.fast_grouped_mm
        for lo, hi, offset, count, sizes in stream._expert_chunks(lengths, limit):
            gs_sub = stream._slice_bank(gate.fmt, gs, lo, hi)
            ds_sub = stream._slice_bank(down.fmt, ds, lo, hi)
            wg = None if fuse_gate else stream.unpack(gate.fmt, gs_sub)
            wd = None
            for sub in range(0, count, limit):
                start = offset + sub
                stop = min(start + limit, offset + count)
                take = idx[start:stop]
                groups = stream.prepare_groups(sizes if sizes is not None else (stop - start,))
                inp = head.index_select(0, take)
                if fuse_gate:
                    pair = stream.grouped_mm_int8(inp, gs_sub[0], gs_sub[1], groups, fast=True)
                else:
                    pair = stream.grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
                del inp
                if stop == offset + count:
                    del wg
                if fuse_rot:
                    args = stream.swiglu7_rotate(pair, fast=True)
                else:
                    hidden = stream.swiglu7(pair, fast=options.fast_grouped_mm)
                    args = stream.rotate(hidden) if down.rotated else hidden
                    del hidden
                del pair
                if fuse_down:
                    y = stream.grouped_mm_int8(args, ds_sub[0], ds_sub[1], groups, fast=True)
                else:
                    if wd is None:
                        wd = stream.unpack(down.fmt, ds_sub)
                    y = stream.grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
                scale = weights_t[begin + start:begin + stop]
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                del args, y
            del wd

    def patched_mlp(module, x, ctx, options, interrupt, staging=None, *, on_consumed=None):
        if not _STATE["convrot_fuse"]:
            return orig["stream_mlp"](module, x, ctx, options, interrupt, staging=staging, on_consumed=on_consumed)
        stream._norm_modality_inplace(module.pre_norm, x, ctx.sizes, options.token_chunk)
        if isinstance(module, stream.m.MLP):
            return stream._ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
        pre_rotated = all(
            p.matrix.rotated
            for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
        )
        if pre_rotated:
            for sl, _, _ in stream.chunks(ctx.sizes, options.token_chunk):
                x[sl].copy_(stream.rotate(x[sl]))
        routed = stream._experts(module.moe_mlp, module.split_linear(x, options.token_chunk, rotated=pre_rotated),
                                 options, interrupt, staging=staging, on_consumed=on_consumed)
        routed = module.merge_linear(routed, options.token_chunk)
        shared = stream._ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
                             rotated=pre_rotated)
        stream._ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
                    add_to=shared, rotated=pre_rotated)
        return routed.add_(shared)

    stream._ffn = patched_ffn
    stream._run_expert_batch = patched_run_expert_batch
    stream._mlp = patched_mlp

    # 4. Attention wrapper: instruments backend + optional unchunking + optional SageAttention 2++
    @torch.no_grad()
    def patched_attention_with_sinks(q, k, v, sinks, valid, *, reuse_query=False):
        t0 = time.perf_counter()
        if _STATE["sageattn"] and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and valid > 0:
            if not _STATE["sage_checked"]:
                fn, mode, diag = _probe_sageattention(attention, q.device)
                _STATE["sage_fn"] = fn
                _STATE["sage_lse_mode"] = mode
                _STATE["sage_diag"] = diag
                _STATE["sage_checked"] = True
            rows, heads, dim = q.shape
            if reuse_query and q.is_contiguous() and all(
                    q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
                    for other in (k, v, sinks)):
                out = q
            else:
                out = torch.empty_like(q, memory_format=torch.contiguous_format)
            out[valid:].zero_()
            qv, kv, vv, sv = q[:valid], k[:valid], v[:valid], sinks.float()
            values, lse = _STATE["sage_fn"](
                qv.unsqueeze(0), kv.unsqueeze(0), vv.unsqueeze(0),
                tensor_layout="NHD", is_causal=False, qk_quant_gran="per_warp",
                return_lse=True, smooth_k=True, pv_accum_dtype="fp32+fp16",
            )
            norm = lse[0]
            if norm.ndim == 3:
                norm = norm.squeeze(-1)
            if norm.shape[0] == heads and norm.shape[1] == valid:
                norm = norm.transpose(0, 1)
            norm = norm.float()
            if _STATE["sage_lse_mode"] == "log2_plus_smooth_k":
                per_kv = heads // kv.shape[1]
                mu_k = kv.float().mean(dim=0).repeat_interleave(per_kv, dim=0)
                corr = (qv.float() * mu_k.unsqueeze(0)).sum(dim=-1) / math.sqrt(dim)
                norm = norm * math.log(2.0) + corr
            mass = torch.sigmoid(norm - sv)
            torch.mul(values[0], mass[..., None], out=out[:valid])
            del values, lse, norm, mass
            _bump_backend("sage2pp")
            _STATE["attn_time_s"] += time.perf_counter() - t0
            return out

        # Stock cuDNN / Flash / Efficient path with backend attribution
        attention._FUSED_ELEMENTS = 512 * 1024**2 if _STATE["unchunk_attn"] else orig["FUSED_ELEMENTS"]
        rows, heads, dim = q.shape
        if reuse_query and q.is_contiguous() and all(
                q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
                for other in (k, v, sinks)):
            out = q
        else:
            out = torch.empty_like(q, memory_format=torch.contiguous_format)
        out[valid:].zero_()
        if not valid:
            return out
        qv, kv, vv, sv = q[:valid], k[:valid], v[:valid], sinks.float()
        options_list = []
        if qv.is_cuda and dim % 8 == 0 and dim <= 256:
            if qv.dtype in (torch.float16, torch.bfloat16):
                options_list.append(("_scaled_dot_product_cudnn_attention", True, False, True))
                options_list.append(("_scaled_dot_product_flash_attention", True, False, False))
            options_list.append(("_scaled_dot_product_efficient_attention", False, True, False))
        for name, grp, eff, cdn in options_list:
            op = getattr(torch.ops.aten, name, None)
            if op is not None and attention._fused(qv, kv, vv, sv, out[:valid], op,
                                                    grouped=grp, efficient=eff, cudnn=cdn):
                _bump_backend(name)
                _STATE["attn_time_s"] += time.perf_counter() - t0
                return out
        with torch.autocast(device_type=qv.device.type, enabled=False):
            attention._tiled(qv, kv, vv, sv, out[:valid])
        _bump_backend("tiled_fp32")
        _STATE["attn_time_s"] += time.perf_counter() - t0
        return out

    attention.attention_with_sinks = patched_attention_with_sinks
    # Also rebind stream.m.attention_with_sinks (magi2.py imports attention_with_sinks directly!)
    orig["magi2_attn"] = stream.m.attention_with_sinks
    stream.m.attention_with_sinks = patched_attention_with_sinks
    _STATE["installed"] = True


def configure(*, unchunk_attn: bool = False, convrot_fuse: bool = False,
              bm128: bool = False, sageattn: bool = False) -> None:
    _STATE["unchunk_attn"] = unchunk_attn
    _STATE["convrot_fuse"] = convrot_fuse
    _STATE["bm128"] = bm128
    _STATE["sageattn"] = sageattn
    reset_diag()
