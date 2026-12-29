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
        self.assertLess(res["dt_v_final_10st_p125"], res["dt_v_final_10st_uniform"])

    def test_one_step_and_lower_order_final(self) -> None:
        import magi2_damped_ab2 as ab2
        dt, wc, wp = ab2.ab2_weights([1.0, 0.0], 0, 1, solver="ab2", r_clamp=1.2, lower_order_final=True)
        self.assertAlmostEqual(dt, 1.0)
        self.assertEqual((wc, wp), (1.0, 0.0))

    def test_paired_u_power_warped_and_hybrid_modalities(self) -> None:
        import magi2_damped_ab2 as ab2

        u, vt, at = ab2.build_schedule(10, 7.0, 3.0, schedule_power=1.25)
        self.assertEqual(len(u), 11)
        self.assertAlmostEqual(float(u[0]), 1.0)
        self.assertAlmostEqual(float(u[-1]), 0.0)
        # Video Euler (r_clamp=0 or solver="euler") stays strictly 1st-order while audio uses AB2
        for i in range(10):
            _, wv_c, wv_p = ab2.ab2_weights(vt, i, 10, solver="euler", r_clamp=0.0, lower_order_final=True)
            self.assertEqual((wv_c, wv_p), (1.0, 0.0))
        _, wa_c, wa_p = ab2.ab2_weights(at, 4, 10, solver="ab2", r_clamp=1.2, lower_order_final=True)
        self.assertGreater(wa_c, 1.0)
        self.assertLess(wa_p, 0.0)
        with self.assertRaises(ValueError):
            ab2.build_schedule(10, 7.0, 3.0, schedule_power=0.0)
        with self.assertRaises(ValueError):
            ab2.build_schedule(10, 7.0, 3.0, schedule_power=float("nan"))
        with self.assertRaises(ValueError):
            ab2.build_schedule(10, 7.0, 3.0, schedule_power=float("inf"))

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

        # Valid v4 K=48 + GGUF preload + paired-u p=1.25 + Euler video / AB2 audio dry-run (Stage 2 S4 repro)
        rc_v4 = rb.main([
            "--wrapper-dir", ".", "--models-dir", ".",
            "--text-encoder", "./Qwen3.5-27B-Q4_K_M.gguf",
            "--preset", "jumprope_side_jp", "--mode", "480p",
            "--steps", "10", "--schedule-power", "1.25",
            "--video-solver", "euler", "--audio-solver", "ab2", "--audio-r-clamp", "1.2",
            "--win-io", "v4", "--attn-overlap", "48", "--preload-gguf",
            "--ram-gib", "32", "--vram-gib", "5.25", "--dry-run",
        ])
        self.assertEqual(rc_v4, 0)

        # Valid v5 + GGUF preload + paired-u p=1.25 + Euler video / AB2 audio dry-run (Stage 3A F1 repro)
        rc_v5 = rb.main([
            "--wrapper-dir", ".", "--models-dir", ".",
            "--text-encoder", "./Qwen3.5-27B-Q4_K_M.gguf",
            "--preset", "jumprope_side_fem_jp", "--mode", "480p",
            "--steps", "10", "--schedule-power", "1.25",
            "--video-solver", "euler", "--audio-solver", "ab2", "--audio-r-clamp", "1.2",
            "--win-io", "v5", "--cross-layer-batches", "28", "--attn-overlap", "56",
            "--min-free-gib", "2.0", "--preload-gguf", "--ram-gib", "32", "--vram-gib", "5.25",
            "--dry-run",
        ])
        self.assertEqual(rc_v5, 0)

        # --sageattn without --pro-opt must raise
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--sageattn", "--dry-run"])

        # --pro-opt + --win-io must raise
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--pro-opt", "--win-io", "v4", "--dry-run"])

        # --preload-gguf requires --win-io v4/v5 AND an explicit .gguf --text-encoder file
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v3", "--text-encoder", "a.gguf", "--preload-gguf", "--dry-run"])
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v5", "--preload-gguf", "--dry-run"])
        with self.assertRaises(ValueError):
            rb.main(["--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v5", "--text-encoder", "./text_encoder_dir", "--preload-gguf", "--dry-run"])

        # Invalid flag combinations and NaN/Inf must raise before inference
        for bad_argv in (
            ["--schedule-power", "0"],
            ["--schedule-power", "nan"],
            ["--schedule-power", "inf"],
            ["--r-clamp", "nan"],
            ["--ram-gib", "inf"],
            ["--vram-gib", "nan"],
            ["--win-io", "v4", "--verified-sidecar"],
            ["--win-io", "v1", "--sidecar-dir", "./sc"],
            ["--win-io", "v4", "--cross-layer-batches", "16"],
            ["--win-io", "v3", "--attn-overlap", "28"],
            ["--win-io", "v3", "--min-free-gib", "2.0"],
            ["--solver", "euler", "--video-r-clamp", "0.3"],
            ["--solver", "euler", "--audio-r-clamp", "1.2"],
        ):
            with self.subTest(bad_argv=bad_argv):
                with self.assertRaises(ValueError):
                    rb.main(["--wrapper-dir", ".", "--models-dir", ".", *bad_argv, "--dry-run"])

        # Default attn-overlap and min-free-gib differ cleanly between v4 and v5
        eff_v4 = rb.resolve_effective_options(rb.parse_args(["--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v4"]))
        eff_v5 = rb.resolve_effective_options(rb.parse_args(["--wrapper-dir", ".", "--models-dir", ".", "--win-io", "v5"]))
        eff_none = rb.resolve_effective_options(rb.parse_args(["--wrapper-dir", ".", "--models-dir", "."]))
        self.assertEqual((eff_v4["attn_overlap"], eff_v4["min_free_gib"], eff_v4["cross_layer_batches"]), (28, 2.7, 0))
        self.assertEqual((eff_v5["attn_overlap"], eff_v5["min_free_gib"], eff_v5["cross_layer_batches"]), (56, 2.0, 28))
        self.assertEqual((eff_none["attn_overlap"], eff_none["min_free_gib"], eff_none["cross_layer_batches"]), (0, None, 0))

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
    def test_win_io_v1_to_v5_import_chain_and_guards(self) -> None:
        import magi2_win_io as v1
        import magi2_win_io_v2 as v2
        import magi2_win_io_v3 as v3
        import magi2_win_io_v4 as v4
        import magi2_win_io_v5 as v5

        self.assertIs(v4.v1, v1)
        self.assertIs(v4.v2, v2)
        self.assertIs(v4.v3, v3)
        self.assertIs(v5.v1, v1)
        self.assertIs(v5.v2, v2)
        self.assertIs(v5.v4, v4)
        v5.reset_stats()
        self.assertEqual(v5.stats["direct_calls"], 0)
        self.assertEqual(v5.stats["cross_layer_batches"], 0)
        self.assertEqual(v5.stats["prestage_errors"], 0)
        with self.assertRaises(ValueError):
            v4.install(None, None, None, block_mb=0)
        with self.assertRaises(ValueError):
            v4.install(None, None, None, block_mb=16, piece_mb=8)
        with self.assertRaises(ValueError):
            v5.install(None, None, None, cross_layer_batches=-1)
        with self.assertRaises(ValueError):
            v5.install(None, None, None, cross_layer_batches=8, early_lookahead=False)
        with self.assertRaises(ValueError):
            v5.install(None, None, None, cross_layer_batches=8, persistent_handles=False)

    def test_v5_preload_file_sequential_roundtrip_and_once(self) -> None:
        import magi2_win_io_v5 as v5

        payload = bytes(range(256)) * 512  # 128 KiB
        seen = bytearray()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dummy.gguf"
            p.write_bytes(payload)
            n1 = v5.preload_file_sequential(p, chunk_mb=0.0625, once=True, on_chunk=seen.extend)
            self.assertEqual(n1, len(payload))
            self.assertEqual(bytes(seen), payload)
            # Second call with once=True must skip cleanly
            self.assertEqual(v5.preload_file_sequential(p, chunk_mb=0.0625, once=True), 0)

    def test_sanitized_results_and_prompt_hashes_valid(self) -> None:
        import hashlib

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

        # Stage 1-2 & Stage 3 sanitized raw JSONs + exact prompt SHA-256 verification
        s12 = json.loads((res_dir / "rtx5070ti_stage12_summary.json").read_text(encoding="utf-8"))
        self.assertNotIn("host", s12)
        self.assertEqual(s12["stage1_k_sweep"]["selected_K"], 48)
        self.assertEqual(len(s12["stage2_runs"]), 4)

        s3 = json.loads((res_dir / "rtx5070ti_stage3_summary.json").read_text(encoding="utf-8"))
        self.assertNotIn("host", s3["stage3a"])
        self.assertEqual(s3["stage3a"]["stage3a_v5_ab"]["selected"]["name"], "V5_28_56")
        self.assertEqual(len(s3["stage3a"]["stage3a_fem_runs"]), 2)
        self.assertEqual(len(s3["stage3b"]["runs"]), 3)

        prompts = json.loads((REPO_ROOT / "prompts" / "benchmark_prompts.json").read_text(encoding="utf-8"))["presets"]
        h_s2 = hashlib.sha256(prompts["jumprope_side_jp"]["prompt"].encode("utf-8")).hexdigest()
        h_s3 = hashlib.sha256(prompts["jumprope_side_fem_jp"]["prompt"].encode("utf-8")).hexdigest()
        self.assertEqual(h_s2, s12["stage1_text"]["prompt_sha256"])
        self.assertEqual(h_s3, s3["stage3a"]["prompt_sha256"])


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
