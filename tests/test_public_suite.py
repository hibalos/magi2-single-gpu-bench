#!/usr/bin/env python3
"""CPU-only automated test suite for magi2-single-gpu-bench.

Run from repository root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "patches"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


class TestDampedAB2Solver(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        import magi2_damped_ab2 as ab2
        res = ab2.run_self_test()
        self.assertGreater(res["ratio_mid"], 5.0)
        self.assertGreater(res["ratio_full"], 1.2)

    def test_one_step_and_lower_order_final(self) -> None:
        import magi2_damped_ab2 as ab2
        dt, wc, wp = ab2.ab2_weights([1.0, 0.0], 0, 1, solver="ab2", r_clamp=1.2, lower_order_final=True)
        self.assertAlmostEqual(dt, 1.0)
        self.assertEqual((wc, wp), (1.0, 0.0))

    def test_wrapper_revision_compat_d24a32a_and_d175746(self) -> None:
        import magi2_damped_ab2 as ab2

        # Pre-R2V wrapper mock (185fb57 / d24a32a): has References(), lacks _prepare_refs
        old_mod = types.SimpleNamespace(References=lambda: "EMPTY_REFS")
        self.assertEqual(ab2._resolve_refs(old_mod, None, Path("."), "cpu"), "EMPTY_REFS")
        with self.assertRaises(RuntimeError):
            ab2._resolve_refs(old_mod, object(), Path("."), "cpu")

        # R2V wrapper mock (d175746+): has _prepare_refs
        new_mod = types.SimpleNamespace(_prepare_refs=lambda refs, root, dev: ("PREPARED", refs))
        self.assertEqual(ab2._resolve_refs(new_mod, "R", Path("."), "cpu"), ("PREPARED", "R"))


class TestRunnerCLI(unittest.TestCase):
    def test_dry_run_and_flag_validation(self) -> None:
        import run_benchmark as rb

        # Valid dry-run without CUDA/models
        rc = rb.main([
            "--wrapper-dir", ".", "--models-dir", ".",
            "--preset", "jumprope_jp", "--mode", "480p",
            "--steps", "12", "--solver", "ab2", "--dry-run",
        ])
        self.assertEqual(rc, 0)

        # --sageattn without --pro-opt must raise
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--sageattn", "--dry-run"])

        # --pro-opt + --win-io must raise
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--pro-opt", "--win-io", "v4", "--dry-run"])

        # Explicit zero VRAM/RAM and fractional 5.25 GiB warm-retention VRAM cap must be preserved
        args = rb.parse_args(["--wrapper-dir", ".", "--models-dir", ".", "--vram-gib", "0", "--ram-gib", "0", "--dry-run"])
        self.assertEqual(args.vram_gib, 0.0)
        self.assertEqual(args.ram_gib, 0.0)
        args_525 = rb.parse_args([
            "--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v4",
            "--vram-gib", "5.25", "--ram-gib", "32", "--attn-overlap", "28", "--dry-run",
        ])
        self.assertAlmostEqual(args_525.vram_gib, 5.25)
        self.assertEqual(args_525.win_io, "v4")


class TestWinIOChainAndResults(unittest.TestCase):
    def test_win_io_v1_to_v4_import_chain_and_guards(self) -> None:
        import magi2_win_io as v1
        import magi2_win_io_v2 as v2
        import magi2_win_io_v3 as v3
        import magi2_win_io_v4 as v4

        self.assertIs(v4.v1, v1)
        self.assertIs(v4.v2, v2)
        self.assertIs(v4.v3, v3)
        v4.reset_stats()
        self.assertEqual(v4.stats["direct_calls"], 0)
        self.assertEqual(v4.stats["attn_overlap_batches"], 0)
        with self.assertRaises(ValueError):
            v4.install(None, None, None, block_mb=0)
        with self.assertRaises(ValueError):
            v4.install(None, None, None, block_mb=16, piece_mb=8)

    def test_sanitized_results_files_valid(self) -> None:
        res_dir = REPO_ROOT / "results"
        p4 = json.loads((res_dir / "rtx5070ti_phase4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(p4["runs"]), 4)
        self.assertNotIn("host", p4)
        self.assertNotIn("sidecar_dir", p4["install"])
        c4 = json.loads((res_dir / "rtx5070ti_c_4pattern_bench.json").read_text(encoding="utf-8"))
        self.assertEqual(len(c4["results"]), 6)
        rt = json.loads((res_dir / "rtx5070ti_router_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(rt["total_groups"], 1728)
        self.assertGreater(rt["modalities"]["video"]["active_experts_median_pct"], 98.0)


class TestComparisonBuilder(unittest.TestCase):
    def test_missing_inputs_fails_nonzero(self) -> None:
        import make_comparison_videos as mcv

        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "manifest.json"
            man.write_text(json.dumps({
                "comparisons": [{
                    "output": "out.mp4",
                    "layout": "vstack",
                    "panels": [
                        {"path": "does_not_exist_1.mp4", "title": "A 25% Zstd", "subtitle": "100%"},
                        {"path": "does_not_exist_2.mp4", "title": "B", "subtitle": "200%"},
                    ],
                }]
            }), encoding="utf-8")
            rc = mcv.main(["--manifest", str(man), "--out-dir", td])
            self.assertNotEqual(rc, 0)

    def test_drawtext_percent_escaping(self) -> None:
        import make_comparison_videos as mcv
        self.assertEqual(mcv.escape_drawtext_val("25% Zstd: 1:1"), r"25% Zstd\: 1\:1")


class TestPublicAuditGate(unittest.TestCase):
    def test_nonexistent_and_empty_dirs_fail(self) -> None:
        script = REPO_ROOT / "scripts" / "audit_public_release.py"
        p1 = subprocess.run([sys.executable, str(script), "/nonexistent_dir_12345"], capture_output=True, text=True)
        self.assertNotEqual(p1.returncode, 0)
        with tempfile.TemporaryDirectory() as td:
            p2 = subprocess.run([sys.executable, str(script), td], capture_output=True, text=True)
            self.assertNotEqual(p2.returncode, 0)

    def test_detects_path_email_pyc_and_denylist_redacted(self) -> None:
        script = REPO_ROOT / "scripts" / "audit_public_release.py"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "export"
            root.mkdir()
            (root / "bad.md").write_text(
                "email: " + "test" + "@example.com\n"
                + "path: " + "/ho" + "me/exampleuser/work\n"
                + "secret: " + "MY_PRIVATE_" + "TOKEN\n"
            )
            (root / "stray.pyc").write_bytes(b"bytecode")
            deny = Path(td) / "deny.txt"
            deny.write_text("MY_PRIVATE_" + "TOKEN\n")
            proc = subprocess.run(
                [sys.executable, str(script), str(root), "--denylist", str(deny)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("email_address", proc.stdout)
            self.assertIn("unix_home_path", proc.stdout)
            self.assertIn("forbidden_artifact", proc.stdout)
            self.assertIn("denylist_line_1", proc.stdout)
            # Must NOT echo the private token back in console output
            self.assertNotIn("MY_PRIVATE_TOKEN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
