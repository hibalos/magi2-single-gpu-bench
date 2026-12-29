#!/usr/bin/env python3
"""Generate X-compliant & mobile-readable labeled comparison MP4s with FFmpeg.

Supported layouts:
  - grid2x2   : 2x2 grid (~1.53:1 aspect ratio, fits X's 2.39:1 max and stays readable on mobile)
  - vstack    : 2- or 3-panel vertical stack (e.g., 848x1120 or 848x1680 for native 480p)
  - hstack    : 2- or 3-panel horizontal strip (desktop archival)

Optional 4th panel mode for grid2x2:
  - "zoom_split": takes two input panels (left_idx, right_idx), crops a centered face/subject
    window at zoom factor (default 2.2x), and places left half vs right half side-by-side with
    a crisp divider so subtle solver sharpness differences are unmistakable on mobile!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def resolve_font(font_path: str | None) -> str:
    if font_path and Path(font_path).is_file():
        return font_path
    for cand in FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError("No bold TrueType/OpenType font found; pass --font /path/to/font.ttf")


def escape_drawtext_val(s: str) -> str:
    """Escape value for FFmpeg drawtext with expansion=none (safe for %, :, ', \\)."""
    return (
        s.replace("\\", "\\\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
    )


def escape_fontfile(path: str) -> str:
    """Escape fontfile path including Windows drive-letter colons."""
    return path.replace("\\", "/").replace(":", r"\:")


def probe_video_info(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_streams", "-show_format", str(path),
        ],
        text=True,
    )
    meta = json.loads(out)
    v = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise RuntimeError(f"No video stream in {path}")
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "r_frame_rate": v["r_frame_rate"],
        "duration": float(meta["format"].get("duration", v.get("duration", 0.0))),
        "has_audio": a is not None,
    }


def build_comparison(
    inputs: list[tuple[Path, str, str]],
    out_mp4: Path,
    *,
    layout: str = "grid2x2",
    cell_w: int = 640,
    cell_h: int = 362,
    header_h: int = 64,
    divider_px: int = 2,
    fps: str | None = None,
    audio_idx: int = 0,
    zoom_split: dict[str, Any] | None = None,
    font_path: str | None = None,
    title_size: int = 22,
    sub_size: int = 16,
) -> dict[str, Any]:
    if not (0 <= audio_idx < len(inputs)):
        raise ValueError(f"audio_idx={audio_idx} out of range for {len(inputs)} inputs")
    infos = [probe_video_info(p) for p, _, _ in inputs]
    if not infos[audio_idx]["has_audio"]:
        raise ValueError(f"Selected audio_idx={audio_idx} ({inputs[audio_idx][0].name}) has no audio stream")
    durs = [inf["duration"] for inf in infos]
    if max(durs) - min(durs) > 0.35:
        raise ValueError(f"Input duration mismatch > 0.35s: {durs}")

    font = escape_fontfile(resolve_font(font_path))
    cell_w -= cell_w % 2
    cell_h -= cell_h % 2
    header_h -= header_h % 2
    panel_h = cell_h + header_h

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for path, _, _ in inputs:
        cmd.extend(["-i", str(path)])

    filters: list[str] = []
    panel_tags: list[str] = []
    for i, (_, line1, line2) in enumerate(inputs):
        title = line1 if "[AUDIO]" in line1 or i != audio_idx else f"{line1} [AUDIO]"
        t1 = escape_drawtext_val(title)
        t2 = escape_drawtext_val(line2)
        tag = f"p{i}"
        panel_tags.append(f"[{tag}]")
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,"
            f"scale={cell_w}:{cell_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={cell_w}:{cell_h}:(ow-iw)/2:(oh-ih)/2:color=0x0B0D12,setsar=1,"
            f"pad={cell_w}:{panel_h}:0:{header_h}:color=0x11141B,"
            f"drawtext=fontfile='{font}':expansion=none:text='{t1}':fontcolor=white:fontsize={title_size}:x=12:y=8,"
            f"drawtext=fontfile='{font}':expansion=none:text='{t2}':fontcolor=0x8CE6FF:fontsize={sub_size}:x=12:y={header_h - sub_size - 10},"
            f"drawbox=x=0:y={header_h - 2}:w={cell_w}:h=2:color=0x2A303D:t=fill"
            f"[{tag}]"
        )

    if zoom_split is not None:
        if layout != "grid2x2" or len(inputs) != 3:
            raise ValueError("zoom_split requires layout='grid2x2' and exactly 3 video inputs")
        li = int(zoom_split["left_idx"])
        ri = int(zoom_split["right_idx"])
        zoom = float(zoom_split.get("zoom", 2.2))
        x_center = float(zoom_split.get("x_center", 0.5))
        y_center = float(zoom_split.get("y_center", 0.36))
        zmode = zoom_split.get("mode", "split")
        half_w = (cell_w // 2) - ((cell_w // 2) % 2)
        t1 = escape_drawtext_val(zoom_split.get("title", "4. Zoom Comparison (Left vs Right)"))
        t2 = escape_drawtext_val(zoom_split.get("subtitle", f"{zoom:.1f}x center crop"))
        if zmode == "side_by_side":
            # Same centered subject crop (matching half_w x cell_h aspect) from both inputs side by side
            crop_expr = (
                f"crop=iw/{zoom * 2.0}:ih/{zoom}:"
                f"max(0\\,min(iw-iw/{zoom * 2.0}\\,iw*{x_center}-iw/{zoom * 4.0})):"
                f"max(0\\,min(ih-ih/{zoom}\\,ih*{y_center}-ih/{zoom}/2)),"
                f"scale={half_w}:{cell_h}:flags=lanczos,setsar=1"
            )
            filters.append(f"[{li}:v]setpts=PTS-STARTPTS,{crop_expr}[zl]")
            filters.append(f"[{ri}:v]setpts=PTS-STARTPTS,{crop_expr}[zr]")
        elif zmode == "split":
            # Split-screen wipe: left half of left_idx vs right half of right_idx
            filters.append(
                f"[{li}:v]setpts=PTS-STARTPTS,"
                f"crop=iw/{zoom}:ih/{zoom}:(iw-iw/{zoom})/2:max(0\\,min(ih-ih/{zoom}\\,ih*{y_center}-ih/{zoom}/2)),"
                f"scale={cell_w}:{cell_h}:flags=lanczos,crop={half_w}:{cell_h}:0:0,setsar=1[zl]"
            )
            filters.append(
                f"[{ri}:v]setpts=PTS-STARTPTS,"
                f"crop=iw/{zoom}:ih/{zoom}:(iw-iw/{zoom})/2:max(0\\,min(ih-ih/{zoom}\\,ih*{y_center}-ih/{zoom}/2)),"
                f"scale={cell_w}:{cell_h}:flags=lanczos,crop={half_w}:{cell_h}:{cell_w - half_w}:0,setsar=1[zr]"
            )
        else:
            raise ValueError(f"Unsupported zoom_split mode: {zmode!r}")
        filters.append(
            f"[zl][zr]hstack=inputs=2,"
            f"drawbox=x={half_w - 1}:y=0:w=2:h={cell_h}:color=0xFFE066:t=fill,"
            f"pad={cell_w}:{panel_h}:0:{header_h}:color=0x11141B,"
            f"drawtext=fontfile='{font}':expansion=none:text='{t1}':fontcolor=0xFFE066:fontsize={title_size}:x=12:y=8,"
            f"drawtext=fontfile='{font}':expansion=none:text='{t2}':fontcolor=0x8CE6FF:fontsize={sub_size}:x=12:y={header_h - sub_size - 10},"
            f"drawbox=x=0:y={header_h - 2}:w={cell_w}:h=2:color=0x2A303D:t=fill[p3]"
        )
        panel_tags.append("[p3]")

    if layout == "hstack":
        filters.append(f"{''.join(panel_tags)}hstack=inputs={len(panel_tags)}[vout]")
    elif layout == "vstack":
        filters.append(f"{''.join(panel_tags)}vstack=inputs={len(panel_tags)}[vout]")
    elif layout == "grid2x2":
        if len(panel_tags) != 4:
            raise ValueError(f"grid2x2 requires 4 panels (got {len(panel_tags)})")
        # Add 2px vertical divider between left and right columns
        filters.append(f"[p0]pad={cell_w + divider_px}:{panel_h}:0:0:color=0x2A303D[p0d]")
        filters.append(f"[p2]pad={cell_w + divider_px}:{panel_h}:0:0:color=0x2A303D[p2d]")
        filters.append("[p0d][p1]hstack=inputs=2[top]")
        filters.append("[p2d][p3]hstack=inputs=2[bot]")
        filters.append("[top][bot]vstack=inputs=2[vout]")
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    filters.append(f"[{audio_idx}:a:0]asetpts=PTS-STARTPTS[aout]")

    out_fps = fps or infos[0]["r_frame_rate"]
    cmd.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-r", str(out_fps),
        "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-shortest",
        "-movflags", "+faststart", "-map_metadata", "-1",
        str(out_mp4),
    ])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return probe_video_info(out_mp4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build X-compliant labeled comparison MP4s from JSON manifest")
    ap.add_argument("--manifest", required=True, help="JSON manifest describing comparisons")
    ap.add_argument("--base-dir", default=None, help="Base directory for relative source video paths (defaults to manifest parent)")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated comparison MP4s")
    ap.add_argument("--font", default=None)
    ap.add_argument("--allow-missing", action="store_true", help="Skip comparisons with missing inputs instead of failing")
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest).resolve()
    base_dir = Path(args.base_dir).resolve() if args.base_dir else manifest_path.parent
    out_dir = Path(args.out_dir).resolve()
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))

    built = 0
    for item in spec["comparisons"]:
        out_name = item["output"]
        if Path(out_name).is_absolute() or ".." in Path(out_name).parts:
            raise ValueError(f"Unsafe output path in manifest: {out_name!r}")
        inputs = []
        missing = []
        for p in item["panels"]:
            raw_p = Path(p["path"])
            resolved = raw_p if raw_p.is_absolute() else (base_dir / raw_p)
            if not resolved.is_file():
                missing.append(str(resolved))
            inputs.append((resolved, p["title"], p["subtitle"]))
        if missing:
            if args.allow_missing:
                print(f"SKIP {out_name} (missing {len(missing)} inputs)")
                continue
            print(f"ERROR {out_name}: missing inputs: {missing}", file=sys.stderr)
            return 1

        out_path = out_dir / out_name
        info = build_comparison(
            inputs,
            out_path,
            layout=item.get("layout", "grid2x2"),
            cell_w=int(item.get("cell_w", 640)),
            cell_h=int(item.get("cell_h", 362)),
            header_h=int(item.get("header_h", 64)),
            fps=item.get("fps"),
            audio_idx=int(item.get("audio_idx", 0)),
            zoom_split=item.get("zoom_split"),
            font_path=args.font,
            title_size=int(item.get("title_size", 22)),
            sub_size=int(item.get("sub_size", 16)),
        )
        poster_sec = float(item.get("poster_sec", 2.6))
        png_path = out_path.with_suffix(".png")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(poster_sec),
             "-i", str(out_path), "-frames:v", "1", str(png_path)],
            check=True,
        )
        ar = info["width"] / info["height"]
        print(f"BUILT {out_path.name} ({info['width']}x{info['height']} AR={ar:.2f}, {out_path.stat().st_size:,} B)")
        built += 1

    if built == 0:
        print("ERROR: zero comparison videos were built", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
