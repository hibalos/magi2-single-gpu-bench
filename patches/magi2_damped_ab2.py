# Adapted from Sand AI MAGI-2 / mesmerlord/ComfyUI-MAGI2Wrapper (`backend/sampler.py`).
# Modified 2026: added variable-step Damped Adams-Bashforth 2 (AB2) solver with
# mandatory lower_order_final=True and r_clamp=1.2, plus multi-revision wrapper
# compatibility (185fb57, d24a32a, d175746).
# Governed by MAGI Model Community License v1.0 (see THIRD_PARTY_LICENSES/ and NOTICE).

"""Variable-step Damped Adams-Bashforth 2 (AB2) solver for MAGI-2 rectified flow.

Designed for ComfyUI-MAGI2Wrapper (`backend/sampler.py`) to reduce 16-step Euler
to 12 steps while preserving visual sharpness and audio-visual coherence:
  - Separate non-uniform schedules for video (shift=7.0) and audio (shift=3.0)
  - Step 0: 1st-order Euler
  - Final step (i == steps - 1): mandatory 1st-order Euler (lower_order_final=True)
    because the final video step dt is ~0.39 on shift=7 schedules, where 2nd-order
    extrapolation overshoots.
  - Intermediate steps: r = min(dt_i / dt_{i-1}, r_clamp) with r_clamp=1.2,
    v_eff = (1 + 0.5 * r) * v_i - (0.5 * r) * v_{i-1}.
  - Clean first-frame conditioning tokens are left untouched.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import math
import time
from typing import Sequence

import numpy as np


def ab2_weights(
    schedule_t: Sequence[float] | np.ndarray,
    step_idx: int,
    total_steps: int,
    *,
    solver: str = "ab2",
    r_clamp: float = 1.2,
    lower_order_final: bool = True,
) -> tuple[float, float, float]:
    """Return (dt_i, w_curr, w_prev) for x_{i+1} = x_i - dt_i * (w_curr * v_i + w_prev * v_{i-1})."""
    dt_i = float(schedule_t[step_idx] - schedule_t[step_idx + 1])
    if solver != "ab2" or step_idx == 0 or (lower_order_final and step_idx == total_steps - 1):
        return dt_i, 1.0, 0.0
    dt_prev = float(schedule_t[step_idx - 1] - schedule_t[step_idx])
    r = min(dt_i / max(dt_prev, 1e-12), float(r_clamp))
    return dt_i, 1.0 + 0.5 * r, -0.5 * r


def run_self_test() -> dict[str, float]:
    """Verify exact 2nd-order integration, clamping bounds, and lower_order_final safety."""
    steps = 12
    s = np.linspace(1.0, 0.0, steps + 1)
    vt = 7.0 * s / (1.0 + 6.0 * s)
    at = 3.0 * s / (1.0 + 2.0 * s)
    a, b = 1.3, -2.7

    for name, sched in (("video_shift7", vt), ("audio_shift3", at)):
        for i in range(1, steps - 1):
            dt_i, wc, wp = ab2_weights(sched, i, steps, solver="ab2", r_clamp=1e9, lower_order_final=True)
            v_curr = a + b * sched[i]
            v_prev = a + b * sched[i - 1]
            approx_dx = -dt_i * (wc * v_curr + wp * v_prev)
            exact_dx = (a * sched[i + 1] + 0.5 * b * sched[i + 1] ** 2) - (a * sched[i] + 0.5 * b * sched[i] ** 2)
            assert abs(approx_dx - exact_dx) < 1e-12, f"{name} step {i}: err={abs(approx_dx - exact_dx)}"

        assert ab2_weights(sched, 0, steps, solver="ab2", r_clamp=1.2, lower_order_final=True)[1:] == (1.0, 0.0)
        assert ab2_weights(sched, steps - 1, steps, solver="ab2", r_clamp=1.2, lower_order_final=True)[1:] == (1.0, 0.0)
        for i in range(steps):
            dt_i, wc, wp = ab2_weights(sched, i, steps, solver="ab2", r_clamp=1.2, lower_order_final=True)
            assert dt_i > 0
            assert 1.0 <= wc <= 1.6 + 1e-12
            assert -0.6 - 1e-12 <= wp <= 0.0
            assert abs((wc + wp) - 1.0) < 1e-12

    def integrate_ode(sched, fn, solver_name, n_steps):
        x, v_prev = 0.0, 0.0
        total = len(sched) - 1
        for i in range(n_steps):
            v = fn(float(sched[i]))
            dt_i, wc, wp = ab2_weights(sched, i, total, solver=solver_name, r_clamp=1.2, lower_order_final=True)
            x -= dt_i * (wc * v + wp * v_prev)
            v_prev = v
        return x

    # Check both steps 0..10 (where AB2 is active) and full 12-step schedule (incl. 1st-order final step)
    exact_mid = -(math.exp(float(vt[0])) - math.exp(float(vt[steps - 1])))
    err_euler_mid = abs(integrate_ode(vt, math.exp, "euler", steps - 1) - exact_mid)
    err_ab2_mid = abs(integrate_ode(vt, math.exp, "ab2", steps - 1) - exact_mid)
    assert err_ab2_mid * 5.0 < err_euler_mid

    exact_full = -(math.exp(float(vt[0])) - math.exp(float(vt[steps])))
    err_euler_full = abs(integrate_ode(vt, math.exp, "euler", steps) - exact_full)
    err_ab2_full = abs(integrate_ode(vt, math.exp, "ab2", steps) - exact_full)
    assert err_ab2_full < err_euler_full

    ratio_mid = err_euler_mid / err_ab2_mid
    ratio_full = err_euler_full / err_ab2_full
    print(
        f"AB2_SELF_TEST_PASS: exp(t) steps 0..10 euler={err_euler_mid:.6f} vs ab2={err_ab2_mid:.6f} ({ratio_mid:.2f}x); "
        f"full 12-step (with lower_order_final) euler={err_euler_full:.6f} vs ab2={err_ab2_full:.6f} ({ratio_full:.2f}x)"
    )
    return {
        "err_euler_mid": err_euler_mid,
        "err_ab2_mid": err_ab2_mid,
        "ratio_mid": ratio_mid,
        "err_euler_full": err_euler_full,
        "err_ab2_full": err_ab2_full,
        "ratio_full": ratio_full,
    }


def _resolve_refs(sampler_mod, references, root, device):
    """Support both pre-R2V (185fb57, d24a32a) and R2V-enabled (d175746+) wrapper revisions."""
    if hasattr(sampler_mod, "_prepare_refs"):
        return sampler_mod._prepare_refs(references, root, device)
    if references is None:
        return sampler_mod.References()
    raise RuntimeError(
        "Installed ComfyUI-MAGI2Wrapper revision does not support R2V references "
        "(missing backend.sampler._prepare_refs); checkout revision d175746 or newer."
    )


def sample_with_solver(
    sampler_mod,
    root,
    swap,
    text,
    width,
    height,
    seconds,
    fps,
    steps,
    seed,
    device,
    *,
    first_frame=None,
    progress=lambda done, total: None,
    interrupt=lambda: None,
    files=None,
    session=None,
    references=None,
    solver: str = "euler",
    r_clamp: float = 1.2,
    lower_order_final: bool = True,
    step_timings: list[float] | None = None,
):
    """Drop-in replacement for ComfyUI-MAGI2Wrapper backend.sampler.sample supporting 'euler' and 'ab2'."""
    import torch

    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    if solver not in ("euler", "ab2"):
        raise ValueError(f"Unsupported solver {solver!r}; choose 'euler' or 'ab2'")
    if r_clamp <= 0:
        raise ValueError("r_clamp must be positive")

    t, a = sampler_mod.lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)

    refs = _resolve_refs(sampler_mod, references, root, device)
    cfg = sampler_mod.config()
    ec = cfg.evaluation_config
    interrupt()

    video = sampler_mod._noise((48, *grid), seed, "base_video", device)
    audio = sampler_mod._noise((a, 64), seed, "base_audio", device)
    seq = sampler_mod.Sequence(
        ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
        text=text.to(device), refs=refs, device=device,
    )
    schedule = torch.linspace(1.0, 0.0, steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1) * schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1) * schedule)
    vt_list = [float(x) for x in vt.tolist()]
    at_list = [float(x) for x in at.tolist()]
    layers = cfg.arch_config.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, steps * layers)

    args = (root, swap, device, advance, interrupt, cfg.arch_config)
    scope = (
        session.open(*args, files=files)
        if session is not None
        else closing(sampler_mod.StreamingTransformer(*args, files=files))
    )
    v_prev = None
    u_prev = None
    with torch.inference_mode(), scope as model:
        for i in range(steps):
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            dt_v, wv_c, wv_p = ab2_weights(vt_list, i, steps, solver=solver, r_clamp=r_clamp, lower_order_final=lower_order_final)
            dt_a, wa_c, wa_p = ab2_weights(at_list, i, steps, solver=solver, r_clamp=r_clamp, lower_order_final=lower_order_final)
            v_eff = v.mul(wv_c).add_(v_prev, alpha=wv_p) if (wv_p != 0.0 and v_prev is not None) else v
            u_eff = u.mul(wa_c).add_(u_prev, alpha=wa_p) if (wa_p != 0.0 and u_prev is not None) else u
            video.sub_(v_eff * dt_v)
            audio.sub_(u_eff * dt_a)
            if solver == "ab2":
                v_prev = v.clone()
                u_prev = u.clone()
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i + 1}")
            elapsed = time.perf_counter() - start
            if step_timings is not None:
                step_timings.append(round(elapsed, 4))
            sampler_mod.log.info("MAGI-2 [%s] step %d/%d in %.1f s", solver, i + 1, steps, elapsed)
        return video.cpu(), audio.cpu()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        run_self_test()
