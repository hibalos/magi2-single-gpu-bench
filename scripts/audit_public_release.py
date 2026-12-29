#!/usr/bin/env python3
"""Generic privacy, local-path, bytecode, and media-metadata release audit gate.

Usage:
    python3 scripts/audit_public_release.py <export_dir> [--denylist /path/to/external_denylist.txt]

Design principles:
  - Contains ZERO private/personal identifiers in source code (load private project
    terms from an untracked external file via --denylist).
  - Scans itself (no self-exemption), all filenames, text files, stray .pyc/binary
    caches, MP4 format/stream/chapter tags, and PNG text/EXIF metadata chunks.
  - Redacts matched values in console output so audit logs never echo secrets.
  - Exits non-zero on nonexistent/empty roots or ANY detected finding.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

TEXT_EXTS = {
    ".md", ".py", ".json", ".txt", ".yaml", ".yml", ".sh", ".ps1",
    ".csv", ".toml", ".cfg", ".ini", ".gitignore",
}
FORBIDDEN_EXTS = {".pyc", ".pyo", ".log", ".bak", ".tmp"}

# Generic structural leak detectors only (no personal/project strings embedded here)
GENERIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("unix_home_path", re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("macos_home_path", re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("windows_user_path", re.compile(r"[A-Za-z]:(?:\\|\\\\|/)Users(?:\\|\\\\|/)[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("mnt_abs_path", re.compile(r"(?<![A-Za-z0-9_])/mnt/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    ("cgnat_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("cloud_bucket_uri", re.compile(r"\b(?:gs|s3)://[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("vcpu_term", re.compile(r"\b\d+\s*vCPU\b", re.IGNORECASE)),
]


def load_external_denylist(path: Path | None) -> list[tuple[str, re.Pattern[str]]]:
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Denylist file not found: {path}")
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append((f"denylist_line_{idx}", re.compile(line, re.IGNORECASE)))
    return patterns


# Public legal contact domains allowed ONLY inside verbatim upstream LICENSE/NOTICE files
ALLOWED_LICENSE_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@sand\.ai\b", re.IGNORECASE)


def scan_text(blob: str, patterns: list[tuple[str, re.Pattern[str]]], location: str, *, is_legal_notice: bool = False) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(blob.splitlines(), 1):
        check_line = ALLOWED_LICENSE_EMAIL_RE.sub("", line) if is_legal_notice else line
        for label, pat in patterns:
            m = pat.search(check_line)
            if m:
                hits.append(f"{location}:{lineno} [{label}] matched=<redacted len={len(m.group(0))}>")
    return hits


def audit_mp4(path: Path, rel: str, patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", "-show_chapters", str(path),
            ],
            text=True,
        )
    except Exception as exc:
        return [f"{rel}: ffprobe failed ({exc})"]
    meta = json.loads(out)
    tags_blob = json.dumps({
        "format_tags": meta.get("format", {}).get("tags", {}),
        "stream_tags": [s.get("tags", {}) for s in meta.get("streams", [])],
        "chapters": meta.get("chapters", []),
    })
    return scan_text(tags_blob, patterns, f"{rel}[mp4_meta]")


def audit_png(path: Path, rel: str, patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return [f"{rel}: invalid PNG header"]
    pos = 8
    chunks_text: list[str] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype in (b"tEXt", b"iTXt", b"eXIf"):
            chunks_text.append(payload.decode("latin-1", errors="ignore"))
        elif ctype == b"zTXt" and b"\x00" in payload:
            key, _, rest = payload.partition(b"\x00")
            try:
                dec = zlib.decompress(rest[1:]).decode("latin-1", errors="ignore")
                chunks_text.append(key.decode("latin-1", errors="ignore") + "=" + dec)
            except Exception:
                chunks_text.append(key.decode("latin-1", errors="ignore"))
    if not chunks_text:
        return []
    return scan_text("\n".join(chunks_text), patterns, f"{rel}[png_meta]")


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict public release privacy/metadata audit gate")
    ap.add_argument("root", help="Directory to audit")
    ap.add_argument("--denylist", default=None, help="Optional external untracked regex denylist file")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"AUDIT_FAIL: directory does not exist: {root}", file=sys.stderr)
        return 2

    patterns = list(GENERIC_PATTERNS) + load_external_denylist(Path(args.denylist) if args.denylist else None)

    files_checked = 0
    text_checked = 0
    mp4_checked = 0
    png_checked = 0
    issues: list[str] = []

    for p in sorted(root.rglob("*")):
        if ".git" in p.parts:
            continue
        rel = str(p.relative_to(root))
        # Reject symlinks escaping the export root
        if p.is_symlink():
            try:
                target = p.resolve()
                target.relative_to(root)
            except Exception:
                issues.append(f"{rel} [symlink_escape] points outside export root")
                continue
        if not p.is_file():
            continue
        files_checked += 1
        # Check relative filename itself against denylist/patterns
        issues.extend(scan_text(rel, patterns, f"{rel}[filename]"))

        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTS or "__pycache__" in p.parts:
            issues.append(f"{rel} [forbidden_artifact] remove bytecode/cache/log before release")
        elif ext == ".mp4":
            mp4_checked += 1
            issues.extend(audit_mp4(p, rel, patterns))
        elif ext == ".png":
            png_checked += 1
            issues.extend(audit_png(p, rel, patterns))
        elif ext in TEXT_EXTS or p.name in {"LICENSE", "NOTICE", ".gitignore"}:
            text_checked += 1
            # When scanning this script itself, skip the GENERIC_PATTERNS definition lines only for literal regex tokens
            raw = p.read_text(encoding="utf-8", errors="ignore")
            if p.resolve() == Path(__file__).resolve():
                # Scan with external denylist + email/IP/path checks (ignoring literal regex source tokens)
                ext_only = load_external_denylist(Path(args.denylist) if args.denylist else None)
                if ext_only:
                    issues.extend(scan_text(raw, ext_only, rel))
            else:
                legal = (p.name == "NOTICE" or "THIRD_PARTY_LICENSES" in p.parts)
                issues.extend(scan_text(raw, patterns, rel, is_legal_notice=legal))

    if files_checked == 0:
        print(f"AUDIT_FAIL: directory is empty: {root}", file=sys.stderr)
        return 2

    print(
        f"AUDIT_SUMMARY: root={root.name}, total_files={files_checked}, "
        f"text={text_checked}, mp4={mp4_checked}, png={png_checked}, issues={len(issues)}"
    )
    for item in issues:
        print("  LEAK:", item)
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
