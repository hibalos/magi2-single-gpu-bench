#!/usr/bin/env python3
"""Reproducible single-GPU MAGI-2 (482B INT4 ConvRot) CLI benchmark runner.

Supports both Linux (96GB+ GPU with 12-LOC compute pack + optional SageAttention 2++)
and Windows (16GB GPU with Win32 NO_BUFFERING|OVERLAPPED direct I/O + Zstd sidecar),
with multi-run warm WeightSession support, --dry-run, --preflight, and full telemetry.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import shutil
import statistics
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_preset(preset_name: str, mode: str) -> tuple[str, int]:
    data = json.loads((REPO_ROOT / "prompts" / "benchmark_prompts.json").read_text(encoding="utf-8"))
    if preset_name not in data["presets"]:
        raise KeyError(f"Unknown preset {preset_name!r}; choose from {list(data['presets'])}")
    item = data["presets"][preset_name]
    seed_key = "default_seed_25fps" if mode == "25fps" else "default_seed_480p"
    seed = int(item.get(seed_key, item.get("default_seed_25fps", 42)))
    return item["prompt"], seed


def resolve_effective_options(args: argparse.Namespace) -> dict[str, Any]:
    attn_overlap = args.attn_overlap
    if attn_overlap is None:
        attn_overlap = 56 if args.win_io == "v5" else (28 if args.win_io == "v4" else 0)
    min_free_gib = args.min_free_gib
    if min_free_gib is None:
        min_free_gib = 2.0 if args.win_io == "v5" else (2.7 if args.win_io == "v4" else None)
    video_solver = args.solver if args.video_solver is None else args.video_solver
    audio_solver = args.solver if args.audio_solver is None else args.audio_solver
    video_r_clamp = (args.r_clamp if video_solver == "ab2" else 0.0) if args.video_r_clamp is None else args.video_r_clamp
    audio_r_clamp = (args.r_clamp if audio_solver == "ab2" else 0.0) if args.audio_r_clamp is None else args.audio_r_clamp
    cross_layer = (28 if args.cross_layer_batches is None else args.cross_layer_batches) if args.win_io == "v5" else 0
    return {
        "attn_overlap": attn_overlap,
        "min_free_gib": min_free_gib,
        "cross_layer_batches": cross_layer,
        "video_solver": video_solver,
        "audio_solver": audio_solver,
        "video_r_clamp": video_r_clamp,
        "audio_r_clamp": audio_r_clamp,
    }


def _check_finite(name: str, val: float | None, *, positive: bool = False) -> None:
    if val is None:
        return
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if positive and val <= 0:
        raise ValueError(f"{name} must be > 0 (got {val!r})")
    if not positive and val < 0:
        raise ValueError(f"{name} must be >= 0 (got {val!r})")


def validate_args(args: argparse.Namespace) -> None:
    if args.sageattn and not args.pro_opt:
        raise ValueError("--sageattn requires --pro-opt")
    if args.pro_opt and args.win_io != "none":
        raise ValueError("--pro-opt and --win-io are mutually exclusive")
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")
    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")
    _check_finite("--schedule-power", args.schedule_power, positive=True)
    _check_finite("--r-clamp", args.r_clamp, positive=False)
    _check_finite("--video-r-clamp", args.video_r_clamp, positive=False)
    _check_finite("--audio-r-clamp", args.audio_r_clamp, positive=False)
    _check_finite("--min-free-gib", args.min_free_gib, positive=False)
    _check_finite("--ram-gib", args.ram_gib, positive=False)
    _check_finite("--vram-gib", args.vram_gib, positive=False)
    eff = resolve_effective_options(args)
    if args.video_r_clamp is not None and eff["video_solver"] != "ab2":
        raise ValueError("--video-r-clamp requires effective video solver 'ab2'")
    if args.audio_r_clamp is not None and eff["audio_solver"] != "ab2":
        raise ValueError("--audio-r-clamp requires effective audio solver 'ab2'")
    if eff["video_solver"] == "ab2" and eff["video_r_clamp"] <= 0:
        raise ValueError("--video-r-clamp (or --r-clamp) must be > 0 when video solver is 'ab2'")
    if eff["audio_solver"] == "ab2" and eff["audio_r_clamp"] <= 0:
        raise ValueError("--audio-r-clamp (or --r-clamp) must be > 0 when audio solver is 'ab2'")
    if args.sidecar_dir is not None and args.win_io not in ("v2", "v3", "v4", "v5"):
        raise ValueError("--sidecar-dir requires --win-io v2, v3, v4, or v5")
    if args.verified_sidecar and not args.sidecar_dir:
        raise ValueError("--verified-sidecar requires --sidecar-dir")
    if args.verified_sidecar and args.win_io not in ("v3", "v4", "v5"):
        raise ValueError("--verified-sidecar requires --win-io v3, v4, or v5")
    if args.cross_layer_batches is not None:
        if args.win_io != "v5":
            raise ValueError("--cross-layer-batches requires --win-io v5")
        if args.cross_layer_batches < 0:
            raise ValueError("--cross-layer-batches must be >= 0")
    if args.attn_overlap is not None:
        if args.win_io not in ("v4", "v5"):
            raise ValueError("--attn-overlap requires --win-io v4 or v5")
        if args.attn_overlap < 0:
            raise ValueError("--attn-overlap must be >= 0")
    if args.min_free_gib is not None and args.win_io not in ("v4", "v5"):
        raise ValueError("--min-free-gib requires --win-io v4 or v5")
    if args.preload_gguf:
        if args.win_io not in ("v4", "v5"):
            raise ValueError("--preload-gguf requires --win-io v4 or v5")
        if not args.text_encoder or Path(args.text_encoder).suffix.lower() != ".gguf":
            raise ValueError("--preload-gguf requires --text-encoder pointing to an explicit .gguf file")


def build_run_id(args: argparse.Namespace, seed: int, prompt: str, iter_idx: int) -> str:
    eff = resolve_effective_options(args)
    scene_tag = "custom" if args.prompt else args.preset
    if args.pro_opt and args.sageattn:
        opt_tag = "pro_sage2pp"
    elif args.pro_opt:
        opt_tag = "pro_lossless"
    elif args.win_io == "v5":
        opt_tag = f"win_v5_x{eff['cross_layer_batches']}_ovl{eff['attn_overlap']}"
    elif args.win_io == "v4":
        opt_tag = f"win_v4_ovl{eff['attn_overlap']}"
    else:
        opt_tag = f"win_{args.win_io}"
    solver_tag = (
        eff["video_solver"]
        if eff["video_solver"] == eff["audio_solver"]
        else f"{eff['video_solver']}V_{eff['audio_solver']}A"
    )
    if abs(args.schedule_power - 1.0) > 1e-6:
        solver_tag += f"_p{str(args.schedule_power).replace('.', '')}"
    cfg_blob = json.dumps({
        "prompt": prompt, "mode": args.mode, "steps": args.steps,
        "video_solver": eff["video_solver"], "audio_solver": eff["audio_solver"],
        "video_r_clamp": eff["video_r_clamp"], "audio_r_clamp": eff["audio_r_clamp"],
        "schedule_power": args.schedule_power, "seed": seed, "opt": opt_tag,
        "min_free_gib": eff["min_free_gib"], "preload_gguf": args.preload_gguf,
        "sidecar": bool(args.sidecar_dir), "verified_sidecar": args.verified_sidecar,
        "text_encoder": Path(args.text_encoder).name if args.text_encoder else "text_encoder",
        "tile_size": args.tile_size,
        "ram": args.ram_gib, "vram": args.vram_gib, "experts": args.experts, "chunk": args.chunk,
    }, sort_keys=True)
    short_hash = hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()[:8]
    rep_tag = f"_r{iter_idx}" if args.repeat > 1 or args.warmup else ""
    return f"magi2_{scene_tag}_{args.mode}_{opt_tag}_{solver_tag}_{args.steps}st_s{seed}{rep_tag}_{short_hash}"


def run_preflight(args: argparse.Namespace) -> list[str]:
    issues: list[str] = []
    wrapper_dir = Path(args.wrapper_dir).resolve()
    models_dir = Path(args.models_dir).resolve()
    if not (wrapper_dir / "backend" / "sampler.py").is_file():
        issues.append(f"Missing wrapper backend/sampler.py under {wrapper_dir}")
    dit_dir = models_dir / "MAGI-2-INT4-ConvRot"
    if not dit_dir.is_dir():
        issues.append(f"Missing MAGI-2-INT4-ConvRot under {models_dir}")
    else:
        shards = list(dit_dir.glob("*.safetensors"))
        if len(shards) < 40:
            issues.append(f"Expected >= 40 safetensors shards in {dit_dir}, found {len(shards)}")
    qwen_path = Path(args.text_encoder).resolve() if args.text_encoder else (models_dir / "text_encoder")
    if not qwen_path.exists():
        issues.append(f"Missing text encoder at {qwen_path}")
    elif args.preload_gguf and not qwen_path.is_file():
        issues.append(f"--preload-gguf requires an explicit .gguf file, got non-file {qwen_path}")
    for rel in ("turbo_vae", "ear_vae.pyt"):
        if not (models_dir / rel).exists():
            issues.append(f"Missing {rel} under {models_dir}")
    if args.sidecar_dir and not Path(args.sidecar_dir).is_dir():
        issues.append(f"Missing --sidecar-dir at {args.sidecar_dir}")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        issues.append("ffmpeg and ffprobe must be installed and available on PATH")
    return issues


class NVMLMonitor:
    """Lightweight 200ms nvidia-smi telemetry collector for peak VRAM, GPU util, and energy (Wh)."""

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.vram_mib: list[float] = []
        self.util_pct: list[float] = []
        self.power_w: list[float] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip().splitlines()[0]
                vram, util, pwr = [float(x.strip()) for x in out.split(",")]
                self.vram_mib.append(vram)
                self.util_pct.append(util)
                self.power_w.append(pwr)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summary(self, elapsed_s: float) -> dict[str, Any]:
        mean_w = statistics.mean(self.power_w) if self.power_w else 0.0
        return {
            "vram_nvml_peak_gib": round(max(self.vram_mib, default=0.0) / 1024.0, 3),
            "gpu_util_mean_pct": round(statistics.mean(self.util_pct), 2) if self.util_pct else 0.0,
            "gpu_power_mean_w": round(mean_w, 2),
            "gpu_energy_wh": round(mean_w * (elapsed_s / 3600.0), 3),
        }


def measure_lufs(mp4_path: Path) -> dict[str, float | None]:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    lufs = tp = None
    for line in proc.stderr.splitlines():
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            lufs = float(s.split()[1])
        elif s.startswith("Peak:") and "dBFS" in s:
            tp = float(s.split()[1])
    return {"integrated_lufs": lufs, "true_peak_dbtp": tp}


def save_wav(waveform_ch_t, path: Path, sr: int = 44100) -> None:
    import numpy as np
    arr = np.asarray(waveform_ch_t, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.T.reshape(-1).tobytes())


def mux_clean_mp4(frames_thwc, wav_path: Path, mp4_path: Path, fps: float) -> None:
    import numpy as np
    arr = np.asarray(frames_thwc, dtype=np.float32)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    arr_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    _, h, w, c = arr_u8.shape
    assert c == 3
    fps_str = "25/2" if abs(fps - 12.5) < 1e-3 else str(int(round(fps)))
    raw_path = mp4_path.with_suffix(".rgb")
    arr_u8.tofile(raw_path)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps_str,
                "-i", str(raw_path), "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-colorspace", "bt709",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-shortest",
                "-movflags", "+faststart", "-map_metadata", "-1",
                str(mp4_path),
            ],
            check=True,
        )
    finally:
        raw_path.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reproducible MAGI-2 single-GPU benchmark runner")
    ap.add_argument("--wrapper-dir", required=True, help="Path to ComfyUI-MAGI2Wrapper checkout")
    ap.add_argument("--models-dir", required=True, help="Directory with MAGI-2-INT4-ConvRot, turbo_vae, ear_vae.pyt, text_encoder")
    ap.add_argument("--text-encoder", default=None, help="Optional override path to text encoder directory or GGUF file")
    ap.add_argument("--out-dir", default="./outputs", help="Output directory")
    ap.add_argument("--preset", default="jumprope_jp", help="Prompt preset from prompts/benchmark_prompts.json")
    ap.add_argument("--prompt", default=None, help="Custom prompt (overrides --preset)")
    ap.add_argument("--mode", choices=["480p", "25fps"], default="480p")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--solver", choices=["euler", "ab2"], default="euler")
    ap.add_argument("--video-solver", choices=["euler", "ab2"], default=None, help="Optional per-modality video solver override (defaults to --solver)")
    ap.add_argument("--audio-solver", choices=["euler", "ab2"], default=None, help="Optional per-modality audio solver override (defaults to --solver)")
    ap.add_argument("--r-clamp", type=float, default=1.2)
    ap.add_argument("--video-r-clamp", type=float, default=None, help="Optional video AB2 r_clamp override (e.g. 0.30 for damped hybrid)")
    ap.add_argument("--audio-r-clamp", type=float, default=None, help="Optional audio AB2 r_clamp override (default inherits --r-clamp)")
    ap.add_argument("--schedule-power", type=float, default=1.0, help="Paired-u schedule warp power u=(1-i/N)^p (1.0=uniform, 1.25=tail-heavy 10-step)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ram-gib", type=float, default=None)
    ap.add_argument("--vram-gib", type=float, default=None)
    ap.add_argument("--experts", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--tile-size", type=int, default=None, help="Video VAE tile size (default: 0 for Linux/PRO, 512 for --win-io)")
    ap.add_argument("--pro-opt", action="store_true", help="Enable Linux 12-LOC compute pack (magi2_pro6000_opt.py)")
    ap.add_argument("--sageattn", action="store_true", help="Enable SageAttention 2++ (requires --pro-opt)")
    ap.add_argument("--win-io", choices=["none", "v1", "v2", "v3", "v4", "v5"], default="none", help="Enable Windows direct I/O patch")
    ap.add_argument("--sidecar-dir", default=None, help="Path to Zstd sidecar directory (for --win-io v2/v3/v4/v5)")
    ap.add_argument("--verified-sidecar", action="store_true", help="Skip per-step CRC after step-1 verification (use only after build_d_sidecar --verify)")
    ap.add_argument("--cross-layer-batches", type=int, default=None, help="Cross-layer PCIe prestaging batches for --win-io v5 (default: 28 for v5; 0 disables)")
    ap.add_argument("--attn-overlap", type=int, default=None, help="PCIe attention-overlap batches (default: 28 for v4, 56 for v5; 0 disables)")
    ap.add_argument("--min-free-gib", type=float, default=None, help="Minimum free VRAM headroom in GiB for prestaging (default: 2.7 for v4, 2.0 for v5)")
    ap.add_argument("--preload-gguf", action="store_true", help="Sequentially preload an explicit .gguf --text-encoder into OS file cache (--win-io v4/v5)")
    ap.add_argument("--warmup", action="store_true", help="Run a 1-step cache warmup pass before timed runs inside the same WeightSession")
    ap.add_argument("--repeat", type=int, default=1, help="Number of timed clips inside one persistent WeightSession (1=cold, >=2 measures warm reuse)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files")
    ap.add_argument("--dry-run", action="store_true", help="Validate flags/config and print effective plan without loading PyTorch/CUDA")
    ap.add_argument("--preflight", action="store_true", help="Validate model shards, wrapper, sidecar, and ffmpeg without running inference")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)

    prompt, default_seed = load_preset(args.preset, args.mode)
    if args.prompt:
        prompt = args.prompt
    seed = default_seed if args.seed is None else args.seed
    width, height, seconds, fps = (896, 512, 5.2, 25.0) if args.mode == "25fps" else (848, 480, 5.0, 12.5)
    tile_size = args.tile_size if args.tile_size is not None else (512 if args.win_io != "none" else 0)

    eff = resolve_effective_options(args)
    plan = {
        "run_ids": [build_run_id(args, seed, prompt, i) for i in range(1, args.repeat + 1)],
        "mode": args.mode, "width": width, "height": height, "seconds": seconds, "fps": fps,
        "steps": args.steps, "solver": args.solver,
        "video_solver": eff["video_solver"], "audio_solver": eff["audio_solver"],
        "r_clamp": args.r_clamp, "video_r_clamp": eff["video_r_clamp"], "audio_r_clamp": eff["audio_r_clamp"],
        "schedule_power": args.schedule_power, "seed": seed,
        "pro_opt": args.pro_opt, "sageattn": args.sageattn, "win_io": args.win_io,
        "cross_layer_batches": eff["cross_layer_batches"],
        "attn_overlap": eff["attn_overlap"],
        "min_free_gib": eff["min_free_gib"],
        "preload_gguf": args.preload_gguf,
        "ram_gib": args.ram_gib, "vram_gib": args.vram_gib,
        "experts": args.experts, "chunk": args.chunk, "tile_size": tile_size,
        "warmup": args.warmup, "repeat": args.repeat,
    }
    if args.dry_run:
        print(json.dumps({"status": "dry_run_ok", "plan": plan}, indent=2))
        return 0

    issues = run_preflight(args)
    if issues:
        for item in issues:
            print(f"PREFLIGHT_ERROR: {item}", file=sys.stderr)
        return 2
    if args.preflight:
        print(json.dumps({"status": "preflight_ok", "plan": plan}, indent=2))
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("magi2_bench")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for rid in plan["run_ids"]:
        if not args.overwrite and ((out_dir / f"{rid}.mp4").exists() or (out_dir / f"{rid}.json").exists()):
            raise FileExistsError(f"Output already exists for {rid}; pass --overwrite to replace")

    sys.path.insert(0, str(Path(args.wrapper_dir).resolve()))
    sys.path.insert(0, str(REPO_ROOT / "patches"))

    import torch
    from backend import attention, grouped, media, memory, sampler, stream, text as text_mod, weights
    from backend.session import WeightSession
    from magi2_damped_ab2 import run_self_test, sample_with_solver

    if eff["video_solver"] == "ab2" or eff["audio_solver"] == "ab2" or abs(args.schedule_power - 1.0) > 1e-6:
        run_self_test()

    device = torch.device("cuda:0")
    torch.zeros(1, device=device)

    models_dir = Path(args.models_dir).resolve()
    dit_dir = models_dir / "MAGI-2-INT4-ConvRot"
    qwen_path = Path(args.text_encoder).resolve() if args.text_encoder else (models_dir / "text_encoder")
    vvae_path = models_dir / "turbo_vae"
    avae_path = models_dir / "ear_vae.pyt"
    astats_path = dit_dir / "audio_latent_stats.safetensors"
    files = weights.inspect_checkpoint(dit_dir)

    undo = None
    win_io_mod = None
    if args.pro_opt:
        import magi2_pro6000_opt as pro_opt
        pro_opt.install(
            weights, stream, memory, attention, grouped,
            ram_gib=146.0 if args.ram_gib is None else args.ram_gib,
            vram_gib=82.0 if args.vram_gib is None else args.vram_gib,
            experts=128 if args.experts is None else args.experts,
            chunk=4096 if args.chunk is None else args.chunk,
        )
        pro_opt.configure(unchunk_attn=True, convrot_fuse=True, bm128=True, sageattn=args.sageattn)
    elif args.win_io == "v5":
        import magi2_win_io_v5 as win_v5
        win_io_mod = win_v5
        undo = win_v5.install(
            weights, stream, memory,
            ram_gib=32 if args.ram_gib is None else args.ram_gib,
            vram_gib=args.vram_gib,
            experts=32 if args.experts is None else args.experts,
            chunk=1024 if args.chunk is None else args.chunk,
            sidecar_dir=args.sidecar_dir,
            sidecar_workers=4, sidecar_gib=1.5,
            verified_sidecar=args.verified_sidecar,
            convrot_fuse=True, persistent_handles=True, cache_small=True,
            early_lookahead=True, lookahead_gib=3.5, lookahead_workers=4,
            block_mb=12, piece_mb=16, staging_workers=2,
            unchunked_sdpa=True, bm128_grouped=False,
            cross_layer_batches=eff["cross_layer_batches"],
            attn_overlap_batches=eff["attn_overlap"],
            min_free_gib=eff["min_free_gib"],
            preload_gguf=False,
        )
    elif args.win_io == "v4":
        import magi2_win_io_v4 as win_v4
        win_io_mod = win_v4
        undo = win_v4.install(
            weights, stream, memory,
            ram_gib=32 if args.ram_gib is None else args.ram_gib,
            vram_gib=args.vram_gib,
            experts=32 if args.experts is None else args.experts,
            chunk=1024 if args.chunk is None else args.chunk,
            sidecar_dir=args.sidecar_dir,
            sidecar_workers=4, sidecar_gib=1.5,
            verified_sidecar=args.verified_sidecar,
            convrot_fuse=True, persistent_handles=True, cache_small=True,
            early_lookahead=True, lookahead_gib=3.5, lookahead_workers=4,
            block_mb=12, piece_mb=16, staging_workers=2,
            unchunked_sdpa=True, bm128_grouped=False,
            attn_overlap_batches=eff["attn_overlap"], attn_overlap_min_free_gib=eff["min_free_gib"],
        )
    elif args.win_io == "v3":
        import magi2_win_io_v3 as win_v3
        undo = win_v3.install(
            weights, stream, memory,
            ram_gib=32 if args.ram_gib is None else args.ram_gib,
            vram_gib=args.vram_gib,
            experts=32 if args.experts is None else args.experts,
            chunk=1024 if args.chunk is None else args.chunk,
            sidecar_dir=args.sidecar_dir,
            sidecar_workers=2,
            verified_sidecar=args.verified_sidecar,
            convrot_fuse=True, persistent_handles=True, cache_small=True,
        )
    elif args.win_io == "v2":
        import magi2_win_io_v2 as win_v2
        undo = win_v2.install(
            weights, stream, memory,
            ram_gib=32 if args.ram_gib is None else args.ram_gib,
            vram_gib=args.vram_gib,
            experts=32 if args.experts is None else args.experts,
            chunk=1024 if args.chunk is None else args.chunk,
            sidecar_dir=args.sidecar_dir,
        )
    elif args.win_io == "v1":
        import magi2_win_io as win_v1
        undo = win_v1.install(
            weights, stream, memory,
            ram_gib=28 if args.ram_gib is None else args.ram_gib,
            vram_gib=args.vram_gib,
            experts=32 if args.experts is None else args.experts,
            chunk=1024 if args.chunk is None else args.chunk,
        )

    session = WeightSession()
    try:
        swap_kw: dict[str, Any] = dict(prefetch=True, grouped=True)
        if args.experts is not None:
            swap_kw["experts"] = args.experts
        if args.chunk is not None:
            swap_kw["chunk"] = args.chunk
        if args.ram_gib is not None:
            swap_kw["ram"] = args.ram_gib
        if args.vram_gib is not None:
            swap_kw["vram"] = args.vram_gib

        preload_s = 0.0
        preload_bytes = 0
        if args.preload_gguf:
            import magi2_win_io_v5 as win_v5_preload
            t_pre0 = time.perf_counter()
            preload_bytes = win_v5_preload.preload_file_sequential(qwen_path, chunk_mb=16, once=True)
            preload_s = time.perf_counter() - t_pre0
            log.info("Preloaded GGUF %.2f GiB in %.2f s", preload_bytes / (1024**3), preload_s)

        warmup_text_encode_s = None
        if args.warmup:
            log.info("Running 1-step cache warmup pass...")
            t_wt0 = time.perf_counter()
            wf = text_mod.encode_text(qwen_path, prompt, device, roots=[models_dir])
            torch.cuda.synchronize(device)
            warmup_text_encode_s = time.perf_counter() - t_wt0
            t_grid, a_len = sampler.lengths(seconds, fps)
            tokens_est = t_grid * (height // 16) * (width // 16) + a_len + len(wf)
            planned = memory.plan_clip(memory.requested_limits(**swap_kw), tokens_est, device, session=session)
            sample_with_solver(
                sampler, dit_dir, planned, wf, width, height, seconds, fps, 1, seed, device,
                files=files, session=session, solver="euler",
            )
            del wf
            gc.collect()
            torch.cuda.empty_cache()

        for idx, run_id in enumerate(plan["run_ids"], 1):
            if win_io_mod is not None and hasattr(win_io_mod, "reset_stats"):
                win_io_mod.reset_stats()
            mon = NVMLMonitor(interval_s=0.2)
            mon.start()
            torch.cuda.reset_peak_memory_stats(device)
            t_start = time.perf_counter()

            text_feats = text_mod.encode_text(qwen_path, prompt, device, roots=[models_dir])
            torch.cuda.synchronize(device)
            t_text = time.perf_counter() - t_start
            gc.collect()
            torch.cuda.empty_cache()

            t_grid, a_len = sampler.lengths(seconds, fps)
            tokens_est = t_grid * (height // 16) * (width // 16) + a_len + len(text_feats)
            planned = memory.plan_clip(memory.requested_limits(**swap_kw), tokens_est, device, session=session)

            step_timings: list[float] = []
            t_dit0 = time.perf_counter()
            vid_lat, aud_lat = sample_with_solver(
                sampler, dit_dir, planned, text_feats,
                width, height, seconds, fps, args.steps, seed, device,
                files=files, session=session, solver=args.solver,
                r_clamp=args.r_clamp,
                video_solver=eff["video_solver"], audio_solver=eff["audio_solver"],
                video_r_clamp=eff["video_r_clamp"], audio_r_clamp=eff["audio_r_clamp"],
                schedule_power=args.schedule_power,
                lower_order_final=True, step_timings=step_timings,
            )
            torch.cuda.synchronize(device)
            t_dit = time.perf_counter() - t_dit0

            frames_t = media.decode_video(vvae_path, vid_lat, fps, device, tile_size=tile_size)
            sound = media.decode_audio(avae_path, astats_path, aud_lat, device)
            sr = int(sound["sample_rate"])
            wav_path = out_dir / f"{run_id}.wav"
            mp4_path = out_dir / f"{run_id}.mp4"
            waveform = sound["waveform"][..., :round(len(frames_t) * sr / fps)].contiguous().cpu().numpy()
            save_wav(waveform, wav_path, sr=sr)
            mux_clean_mp4(frames_t.cpu().numpy(), wav_path, mp4_path, fps)
            t_total = time.perf_counter() - t_start
            mon.stop()

            audio_stats = measure_lufs(mp4_path)
            warm_steps = step_timings[1:] if len(step_timings) > 1 else step_timings
            cold_text_s = (preload_s + (warmup_text_encode_s if warmup_text_encode_s is not None else t_text))
            win_stats = dict(win_io_mod.stats) if (win_io_mod is not None and hasattr(win_io_mod, "stats")) else None
            summary = {
                "run_id": run_id,
                "iteration": idx,
                "warm_session": bool(args.warmup or idx > 1),
                "mode": args.mode, "width": width, "height": height, "fps": fps,
                "steps": args.steps, "solver": args.solver,
                "video_solver": eff["video_solver"], "audio_solver": eff["audio_solver"],
                "video_r_clamp": eff["video_r_clamp"], "audio_r_clamp": eff["audio_r_clamp"],
                "schedule_power": args.schedule_power, "seed": seed,
                "win_io": args.win_io,
                "cross_layer_batches": eff["cross_layer_batches"],
                "attn_overlap": eff["attn_overlap"],
                "min_free_gib": eff["min_free_gib"],
                "tile_size": tile_size,
                "text_encoder": qwen_path.name,
                "sidecar_enabled": bool(args.sidecar_dir),
                "verified_sidecar": args.verified_sidecar,
                "preload_gguf": args.preload_gguf,
                "preload_s": round(preload_s, 3),
                "preload_bytes": preload_bytes,
                "warmup_text_encode_s": round(warmup_text_encode_s, 3) if warmup_text_encode_s is not None else None,
                "text_encode_s": round(t_text, 3),
                "dit_s": round(t_dit, 3),
                "total_s": round(t_total, 3),
                "e2e_with_cold_preloaded_text_s": round((t_total - t_text) + cold_text_s, 3),
                "step_timings_s": step_timings,
                "step1_s": step_timings[0] if step_timings else None,
                "step2_plus_median_s": round(statistics.median(warm_steps), 3) if warm_steps else None,
                "vram_alloc_peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
                **mon.summary(t_total),
                "win_io_stats": win_stats,
                "audio_stats": audio_stats,
                "mp4": mp4_path.name,
            }
            (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            log.info("DONE %s: total=%.2fs, DiT=%.2fs, step2+ med=%.2fs", run_id, t_total, t_dit, summary["step2_plus_median_s"] or 0.0)
            del frames_t, sound, waveform, vid_lat, aud_lat, text_feats
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if undo is not None:
            undo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
