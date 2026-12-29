# Adapted from Sand AI MAGI-2 / mesmerlord/ComfyUI-MAGI2Wrapper (`backend/sampler.py`).
# Modified 2026: added variable-step Damped Adams-Bashforth 2 (AB2) solver with
# mandatory lower_order_final=True, paired-u power-warped schedules (schedule_power),
# per-modality solver/r_clamp overrides (e.g. Euler video + AB2 audio), and
# multi-revision wrapper compatibility (185fb57, d24a32a, d175746).
# Governed by MAGI Model Community License v1.0 (see THIRD_PARTY_LICENSES/ and NOTICE).

"""Variable-step Damped AB2 & paired-u schedule solver for MAGI-2 rectified flow.

Designed for ComfyUI-MAGI2Wrapper (`backend/sampler.py`) to reduce 16-step Euler
to 12 or 10 steps while preserving visual sharpness and audio-visual coherence:
  - Paired-u power-warped schedule: u_i = (1 - i / N) ** schedule_power, mapped
    through MAGI-2's exact training shifts (video shift=7.0, audio shift=3.0) so
    both modalities stay paired on the training manifold. Setting schedule_power=1.25
    concentrates more steps near the final clean manifold (tail-heavy), where 10-step
    paired-u + Euler video + AB2 audio outperformed uniform 12-step on 480p benchmarks.
  - Step 0: 1st-order Euler
  - Final step (i == steps - 1): mandatory 1st-order Euler (lower_order_final=True)
    because the final video step dt is large on shift=7 schedules, where 2nd-order
    extrapolation overshoots.
  - Intermediate AB2 steps: r = min(dt_i / dt_{i-1}, r_clamp),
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


def build_schedule(
    steps: int,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    *,
    schedule_power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paired (u, vt, at) arrays of length steps + 1 with u_i = (1 - i / steps) ** schedule_power."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not (math.isfinite(schedule_power) and schedule_power > 0):
        raise ValueError("schedule_power must be finite and > 0")
    if not (math.isfinite(video_shift) and video_shift > 0 and math.isfinite(audio_shift) and audio_shift > 0):
        raise ValueError("video_shift and audio_shift must be finite and > 0")
    u_lin = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    u = np.power(u_lin, float(schedule_power))
    vt = video_shift * u / (1.0 + (video_shift - 1.0) * u)
    at = audio_shift * u / (1.0 + (audio_shift - 1.0) * u)
    return u, vt, at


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
    if solver != "ab2" or r_clamp <= 0.0 or step_idx == 0 or (lower_order_final and step_idx == total_steps - 1):
        return dt_i, 1.0, 0.0
    dt_prev = float(schedule_t[step_idx - 1] - schedule_t[step_idx])
    r = min(dt_i / max(dt_prev, 1e-12), float(r_clamp))
    return dt_i, 1.0 + 0.5 * r, -0.5 * r


def run_self_test() -> dict[str, float]:
    """Verify exact 2nd-order integration, paired-u power warping, clamping bounds, and lower_order_final safety."""
    steps = 12
    _, vt, at = build_schedule(steps, 7.0, 3.0, schedule_power=1.0)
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

    # Verify paired-u power-warped 10-step schedule (p=1.25): strictly decreasing, tail-heavier, exact u-pairing
    u10_u, vt10_u, _ = build_schedule(10, 7.0, 3.0, schedule_power=1.0)
    u10_w, vt10_w, at10_w = build_schedule(10, 7.0, 3.0, schedule_power=1.25)
    assert np.all(np.diff(u10_w) < 0) and np.all(np.diff(vt10_w) < 0) and np.all(np.diff(at10_w) < 0)
    assert abs(float(u10_w[0]) - 1.0) < 1e-12 and abs(float(u10_w[-1])) < 1e-12
    assert float(vt10_w[-2] - vt10_w[-1]) < float(vt10_u[-2] - vt10_u[-1])  # smaller final video dt
    inv_u_from_v = vt10_w / (7.0 - 6.0 * vt10_w)
    inv_u_from_a = at10_w / (3.0 - 2.0 * at10_w)
    assert float(np.max(np.abs(inv_u_from_v - u10_w))) < 1e-12
    assert float(np.max(np.abs(inv_u_from_a - u10_w))) < 1e-12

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
        f"full 12-step (with lower_order_final) euler={err_euler_full:.6f} vs ab2={err_ab2_full:.6f} ({ratio_full:.2f}x); "
        f"paired-u p=1.25 10st final dt_v={float(vt10_w[-2]):.4f} < uniform {float(vt10_u[-2]):.4f}"
    )
    return {
        "err_euler_mid": err_euler_mid,
        "err_ab2_mid": err_ab2_mid,
        "ratio_mid": ratio_mid,
        "err_euler_full": err_euler_full,
        "err_ab2_full": err_ab2_full,
        "ratio_full": ratio_full,
        "dt_v_final_10st_p125": float(vt10_w[-2] - vt10_w[-1]),
        "dt_v_final_10st_uniform": float(vt10_u[-2] - vt10_u[-1]),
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
    video_solver: str | None = None,
    audio_solver: str | None = None,
    video_r_clamp: float | None = None,
    audio_r_clamp: float | None = None,
    schedule_power: float = 1.0,
    lower_order_final: bool = True,
    step_timings: list[float] | None = None,
):
    """Drop-in replacement for ComfyUI-MAGI2Wrapper backend.sampler.sample supporting
    uniform or paired-u power-warped schedules and per-modality Euler/AB2 solvers."""
    import torch

    v_solver = solver if video_solver is None else video_solver
    a_solver = solver if audio_solver is None else audio_solver
    v_r_clamp = r_clamp if video_r_clamp is None else float(video_r_clamp)
    a_r_clamp = r_clamp if audio_r_clamp is None else float(audio_r_clamp)

    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    if v_solver not in ("euler", "ab2") or a_solver not in ("euler", "ab2"):
        raise ValueError(f"Unsupported solver ({v_solver!r}, {a_solver!r}); choose 'euler' or 'ab2'")
    if not (math.isfinite(schedule_power) and schedule_power > 0):
        raise ValueError("schedule_power must be finite and positive")
    if not (math.isfinite(v_r_clamp) and math.isfinite(a_r_clamp)):
        raise ValueError("r_clamp values must be finite")
    if (v_solver == "ab2" and v_r_clamp <= 0) or (a_solver == "ab2" and a_r_clamp <= 0):
        raise ValueError("r_clamp must be positive when solver is 'ab2'")
    if v_r_clamp < 0 or a_r_clamp < 0:
        raise ValueError("r_clamp cannot be negative")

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
    _, vt_np, at_np = build_schedule(steps, float(ec.shift), float(ec.audio_shift), schedule_power=schedule_power)
    vt = torch.tensor(vt_np, dtype=torch.float32, device="cpu")
    at = torch.tensor(at_np, dtype=torch.float32, device="cpu")
    vt_list = [float(x) for x in vt_np]
    at_list = [float(x) for x in at_np]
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
    tag = f"{v_solver}/{a_solver}" if v_solver != a_solver else v_solver
    with torch.inference_mode(), scope as model:
        for i in range(steps):
            start = time.perf_counter()
            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            dt_v, wv_c, wv_p = ab2_weights(
                vt_list, i, steps, solver=v_solver, r_clamp=v_r_clamp, lower_order_final=lower_order_final
            )
            dt_a, wa_c, wa_p = ab2_weights(
                at_list, i, steps, solver=a_solver, r_clamp=a_r_clamp, lower_order_final=lower_order_final
            )
            v_eff = v.mul(wv_c).add_(v_prev, alpha=wv_p) if (wv_p != 0.0 and v_prev is not None) else v
            u_eff = u.mul(wa_c).add_(u_prev, alpha=wa_p) if (wa_p != 0.0 and u_prev is not None) else u
            video.sub_(v_eff * dt_v)
            audio.sub_(u_eff * dt_a)
            if v_solver == "ab2":
                v_prev = v.clone()
            if a_solver == "ab2":
                u_prev = u.clone()
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i + 1}")
            elapsed = time.perf_counter() - start
            if step_timings is not None:
                step_timings.append(round(elapsed, 4))
            sampler_mod.log.info("MAGI-2 [%s p=%.2f] step %d/%d in %.1f s", tag, schedule_power, i + 1, steps, elapsed)
        return video.cpu(), audio.cpu()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        run_self_test()
