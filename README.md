# MAGI-2 (482B) Single-GPU Optimization & Reproducible Benchmark Suite

**[English](#english) | [日本語](#日本語)**

![RTX PRO 6000 (96GB) vs Physical RTX 5070 Ti (16GB Windows) 2x2 Comparison](comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.png)
*Cross-GPU 2×2 comparison ([▶ Download / Watch MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4) · [Repo file](comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4), 44.1 kHz stereo audio included): RTX PRO 6000 (96GB Linux, BF16 text encoder) vs Physical RTX 5070 Ti (16GB Windows 11, Q4_K_M text encoder) on the same prompt & seed (`SSIM 0.925` 16-step / `SSIM 0.920, 25.81 dB` 12-step AB2). All comparison MP4s are downscaled/re-encoded for multi-panel viewing; individual source renders are raw model outputs with no RIFE interpolation, no upscaling, and no post-dubbed audio.*

---

<a id="english"></a>
## English

### Overview
Sand AI's **482B** joint video+audio model **MAGI-2** officially specifies **8× ~240GB GPUs** for BF16 inference. Using `mesmerlord/ComfyUI-MAGI2Wrapper` (`MAGI-2-INT4-ConvRot`, 244.85 GB / 228.04 GiB), this repository documents, packages, and reproduces single-GPU optimizations across two physical hardware tiers:

- **NVIDIA RTX PRO 6000 (96GB, `sm_120`, Linux — compute-bound)**: native 25fps (`896×512`, 5.20s with audio) from **`12m11s` → `10m11s`** (upstream `d175746` + 227 GiB cache, `1.20×`) → **`9m30s`** (+12-LOC non-approx compute pack, `1.07×` incremental / `1.28×` cumulative) → **`8m02s–8m06s`** (+SageAttention 2++, `1.51×`) → **`6m06s`** (+12-step Damped AB2, `1.32×` matched vs 16-step / `2.00×` cross-scene vs stock `12m11s`).
- **Physical NVIDIA GeForce RTX 5070 Ti (16GB, `sm_120`, Windows 11, PCIe Gen4 ×4, 64 GiB RAM — I/O + PCIe-bound)**: `848×480 / 12.5fps` non-approximate weight streaming from **`306.49s` (initial portable Step 1 with missing `Python.h` / Triton fallback)** → **`220.13s/step` (Triton-fixed stock `d24a32a` Step 2)** → **`50.25s/step` probe / `50.84s/step` full-render steady median** (`4.33–4.38×` Step-2 gain over Triton-fixed stock; `2.21–2.24×` Step-1 gain `306.49s → 136.58–138.58s`). Full completed end-to-end renders on physical RTX 5070 Ti 16GB:
  - `33m29s` (Phase 2 C:-only 16-step) → `22m02s` (Phase 3 dual-SSD 16-step) → **`16m31s` cold / `15m03s` warm equiv.** (Phase 4 Arm G3 non-approx 16-step, DiT `15m03s`, peak NVML VRAM **`11.13 GiB`**, `0` OOM)
  - **`11m36s` warm (`10m16s` DiT / `13m04s` cold equiv.)** for 12-step Damped AB2 on Jump Rope, and **`10m42s` warm w/ warm text (`11m35s` w/ cold text / `13m02s` cold equiv.)** on Water Whale (`11.10 GiB` peak NVML VRAM, `0` OOM, `0.000` pages/s across all 36 warm denoising steps).

### Headline Results (Verified Single-GPU Full Renders)

| GPU / OS | Resolution / FPS | Baseline (Stock) | **Non-Approx Best (16-step)**\* | **Fastest (12-step Damped AB2)** | Notes |
|---|---|---:|---:|---:|---|
| **RTX PRO 6000 (96GB)** / Linux | `896×512 / 25fps` (5.20s) | `12m11s–12m16s` (`96.0 Wh`) | **`9m30s–9m32s`** (`1.28×` cumul.; `83.4 Wh`) | **`6m06s`** (DiT `5m47s`, `51.5 Wh`†) | +SageAttention 2++ (`8m02s` 16-step → `6m06s` 12-step = `1.32×` matched / `2.00×` cross-scene) |
| **RTX PRO 6000 (96GB)** / Linux | `848×480 / 12.5fps` (5.20s) | `5m34s` (`19.41s/st`) | **`4m14s–4m15s`** (`1.31×`) | **`3m01s`** (T3 warm, DiT `2m43s`, `21.5 Wh`†) | `R8` anime 12-step: `4m19s` cold (`~3m01s` warm derived) |
| **RTX 5070 Ti (16GB)** / Windows 11 | `848×480 / 12.5fps` (5.20s) | `306.49s` S1 (broken Triton) / `220.13s` S2 (`d24a32a`) | **`16m31s` cold / `15m03s` warm\*** (`50.84s/st`, `50.1 Wh`, `11.13 GiB` VRAM) | **`11m36s` warm (`10m16s` DiT / `13m04s` cold\*)** (`37.2 Wh`, `11.10 GiB` VRAM) | `R8` whale 12-step: `10m42s` w/ warm txt (`11m35s` w/ cold txt); **`SSIM 0.925 / 0.920` vs 96GB PRO 6000** |

*\* "Non-Approx" means 100% byte-identical weight transport with no added quantization or attention approximation; outputs are not bit-identical across runs due to standard CUDA non-determinism (identical-config `R1 vs R2` scored `SSIM 0.898 / 25.47 dB`). For 5070 Ti Phase 4, `warm*` / `cold*` equivalents apply the measured `87.73s` cold Step-1 cache-fill delta across the 4-clip warm `WeightSession` (`vram_cache_gb=5.25` prevented cache eviction across clips).*
*† PRO 6000 `T`-series energy (`Wh`) covers DiT + VAE + mux and excludes shared `16.1s` text encoding (`~1 Wh`); mean GPU power rose `473 W → 529 W`, while total energy (`Wh`) fell ~45% via shorter runtime.*

### Quickstart (Reproducible CLI)
1. **Verify AB2 solver, Win32 v3/v4 guards & CPU test suite** (no GPU required, <2 seconds):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
   ```
2. **Clone upstream wrapper at exact tested commit** (do NOT leave unpinned):
   ```bash
   git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper
   # Linux 96GB tested revision:
   git -C ComfyUI-MAGI2Wrapper checkout --detach d175746d8b1dec6df2771ec699d4556c76f9d61e
   # Windows 16GB tested revision:
   git -C ComfyUI-MAGI2Wrapper checkout --detach d24a32aa1eb78e134819a9fda1929795a2cef6a9
   ```
3. **Download weights** (`--text-encoder bf16` ~301.5 GB for 96GB Linux, or `--text-encoder q4_k_m` ~262.6 GB for 16GB Windows):
   ```bash
   python ComfyUI-MAGI2Wrapper/download.py --format int4 --text-encoder bf16 --models-dir ./magi2_models
   ```
4. **Run benchmark** (use `--warmup` or `--repeat 2` to measure warm `WeightSession` reuse; a single cold run adds ~60–88s on Step 1):
   - **Linux 96GB** (see [docs/LINUX_96GB_GUIDE.md](docs/LINUX_96GB_GUIDE.md) for SageAttention 2++ `sm_120` build):
     ```bash
     # Non-approx 16-step (Warm ~9m30s on 25fps):
     python scripts/run_benchmark.py --wrapper-dir ./ComfyUI-MAGI2Wrapper --models-dir ./magi2_models \
       --preset taiko --mode 25fps --steps 16 --solver euler --pro-opt --warmup \
       --ram-gib 146 --vram-gib 82 --experts 128 --chunk 4096
     ```
   - **Windows 16GB** (first restore embedded Python 3.13 `Python.h`/`python313.lib` and build the 25% Zstd sidecar — full steps in [docs/WINDOWS_16GB_GUIDE.md](docs/WINDOWS_16GB_GUIDE.md); pass `--vram-gib 5.25` to retain the 37 GiB cache across multi-run sessions without eviction):
     ```powershell
     & $Python scripts\run_benchmark.py `
       --wrapper-dir .\ComfyUI-MAGI2Wrapper --models-dir .\magi2_models `
       --text-encoder .\magi2_models\Qwen3.5-27B-Q4_K_M.gguf `
       --preset jumprope_jp --mode 480p --steps 12 --solver ab2 `
       --win-io v4 --sidecar-dir D:\magi2_d_sidecar --verified-sidecar `
       --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --attn-overlap 28 --tile-size 512
     ```
   - *GUI vs CLI*: `scripts/run_benchmark.py` runs standalone headless via the wrapper backend. To use inside a live ComfyUI GUI server, call `install(...)` once at startup and launch ComfyUI with `--cache-classic` + `keep_cache=True`.

### Comparison Video Gallery (All 8 MP4s with 44.1 kHz Audio)

Click any preview thumbnail below (or the Release links in the table) to open/download the full comparison MP4 directly from [Release `v1.0.0`](https://github.com/hibalos/magi2-single-gpu-bench/releases/tag/v1.0.0).

| Preview (Click to Open MP4) | Preview (Click to Open MP4) |
|---|---|
| [![cmp_02 Water Whale 25fps](comparisons/cmp_02_PRO6000_25fps_whale_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_02_PRO6000_25fps_whale_2x2.mp4)<br>**`cmp_02`**: PRO 6000 25fps Water Whale `12m16s → 9m32s → 8m06s` + 480p 12-step | [![cmp_05 Cross-GPU 96GB vs 16GB](comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4)<br>**`cmp_05`**: PRO 6000 (96GB) vs Physical RTX 5070 Ti (16GB) — `SSIM 0.925 / 0.920` |
| [![cmp_03 25fps 16 vs 12 + Face Zoom](comparisons/cmp_03_PRO6000_25fps_jumprope_16vs12_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_03_PRO6000_25fps_jumprope_16vs12_2x2.mp4)<br>**`cmp_03`**: PRO 6000 25fps `8m02s → 6m06s` + 2.3× Face Zoom (AB2 vs Euler) | [![cmp_07 5070 Ti Whale Progression](comparisons/cmp_07_5070Ti_whale_progression_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_07_5070Ti_whale_progression_2x2.mp4)<br>**`cmp_07`**: Physical 5070 Ti `33m29s → 22m02s → 11m35s warm*` + PRO 6000 Ref |

| # | Comparison Video | Layout | Content Summary | Direct MP4 (`v1.0.0`) | Repo File |
|---|---|---|---|---|---|
| 1 | `cmp_01_PRO6000_25fps_taiko_2x2.mp4` | `2×2` (`1282×860`) | PRO 6000 Taiko 25fps 4-stage (`12m11s → 10m11s → 9m30s → 8m04s`) | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_01_PRO6000_25fps_taiko_2x2.mp4) | [blob](comparisons/cmp_01_PRO6000_25fps_taiko_2x2.mp4) |
| 2 | `cmp_02_PRO6000_25fps_whale_2x2.mp4` | `2×2` (`1282×860`) | PRO 6000 Water Whale 25fps (`12m16s → 9m32s → 8m06s`) + 480p 12-step | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_02_PRO6000_25fps_whale_2x2.mp4) | [blob](comparisons/cmp_02_PRO6000_25fps_whale_2x2.mp4) |
| 3 | `cmp_03_PRO6000_25fps_jumprope_16vs12_2x2.mp4` | `2×2` (`1282×860`) | PRO 6000 Jump Rope 25fps (`8m02s` vs `6m06s` AB2/Euler) + 2.3× face zoom | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_03_PRO6000_25fps_jumprope_16vs12_2x2.mp4) | [blob](comparisons/cmp_03_PRO6000_25fps_jumprope_16vs12_2x2.mp4) |
| 4 | `cmp_04_PRO6000_480p_jumprope_2x2.mp4` | `2×2` (`1282×852`) | PRO 6000 Jump Rope 480p (`T1` Non-Approx / `T2` Sage2++ / `T3` AB2 / `T4` Euler) | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_04_PRO6000_480p_jumprope_2x2.mp4) | [blob](comparisons/cmp_04_PRO6000_480p_jumprope_2x2.mp4) |
| 5 | `cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4` | `2×2` (`1282×852`) | **Cross-GPU**: PRO 6000 (96GB) vs Physical 5070 Ti (16GB) 16st & 12st AB2 | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4) | [blob](comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4) |
| 6 | `cmp_06_5070Ti_480p_jumprope_16vs12_2x2.mp4` | `2×2` (`1282×852`) | Physical 5070 Ti G3 (`16st` vs `12st` AB2/Euler) + 2.3× face zoom | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_06_5070Ti_480p_jumprope_16vs12_2x2.mp4) | [blob](comparisons/cmp_06_5070Ti_480p_jumprope_16vs12_2x2.mp4) |
| 7 | `cmp_07_5070Ti_whale_progression_2x2.mp4` | `2×2` (`1282×852`) | Physical 5070 Ti Whale (`33m29s → 22m02s → 11m35s warm*`) + PRO 6000 Ref | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_07_5070Ti_whale_progression_2x2.mp4) | [blob](comparisons/cmp_07_5070Ti_whale_progression_2x2.mp4) |
| 8 | `cmp_08_PRO6000_vs_5070Ti_whale_480p_vstack.mp4` | `vstack` (`848×1088`) | Native-width vertical Whale comparison: PRO 6000 vs Physical 5070 Ti | [▶ MP4](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_08_PRO6000_vs_5070Ti_whale_480p_vstack.mp4) | [blob](comparisons/cmp_08_PRO6000_vs_5070Ti_whale_480p_vstack.mp4) |

### Repository Structure, Raw Data & License
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Complete empirical tables (PRO 6000 + RTX 5070 Ti Phases 0–4), layer breakdowns, SSIM/PSNR, audio sync, and storage probes
- [docs/LINUX_96GB_GUIDE.md](docs/LINUX_96GB_GUIDE.md) — Linux 96GB + SageAttention 2++ (`sm_120`) build & reproduction guide
- [docs/WINDOWS_16GB_GUIDE.md](docs/WINDOWS_16GB_GUIDE.md) — Windows 16GB + Python 3.13 Triton fix + Zstd sidecar + `v4` (`vram_gib=5.25` warm session) guide
- [docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md) — Unverified items, rejected hypotheses, roadmap, and caveats
- [docs/SNS_POST_DRAFTS.md](docs/SNS_POST_DRAFTS.md) — X Premium post drafts & X-compliant `2×2` comparison video specs
- `results/` — Sanitized raw numeric telemetry (`rtx5070ti_phase4_summary.json`, `rtx5070ti_c_4pattern_bench.json`, `rtx5070ti_prediction_errors.csv`, `rtx5070ti_router_summary.json`)
- `comparisons/` — 8 X-compliant comparison MP4s (`cmp_01`–`cmp_08`) + poster PNGs + relative-path `manifest.json`
- **Licensing ([LICENSE](LICENSE))**: Independently authored scripts, docs, and Win32 I/O modules (`magi2_win_io.py`, `v2`, `v3`, `build_d_sidecar.py`) are **MIT**. Adapted upstream modules (`magi2_pro6000_opt.py`, `magi2_damped_ab2.py`, `magi2_win_io_v4.py`), MAGI-2 model weights, and generated outputs are governed by Sand AI's [MAGI Model Community License v1.0](https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE) (local copy: [THIRD_PARTY_LICENSES/MAGI_MODEL_COMMUNITY_LICENSE_v1.0.txt](THIRD_PARTY_LICENSES/MAGI_MODEL_COMMUNITY_LICENSE_v1.0.txt)). Please review the official license directly for all terms of use.

---

<a id="日本語"></a>
## 日本語

### 概要
公式 BF16 推論で「約 240GB 級 GPU × 8 枚」を要求する 482B 動画＋音声モデル **MAGI-2**（量子化版 `MAGI-2-INT4-ConvRot`, 244.85 GB / 228.04 GiB）を、`mesmerlord/ComfyUI-MAGI2Wrapper` ベースで **単一 GPU（96GB Linux / 16GB Windows 実機）** の両環境で極限最適化・完全完走・再現パッケージ化したリポジトリです。

### 実測ハイライト（全単体出力：5.20 秒・44.1 kHz ステレオ音つき・補間/アップスケール/後付け音なし）

| GPU / OS | 解像度・FPS | ベースライン（素） | **非近似 16-step 最速**\* | **最速（12-step Damped AB2）** | 補足 |
|---|---|---:|---:|---:|---|
| **RTX PRO 6000 (96GB)** / Linux | `896×512 / 25fps` | `12m11s–12m16s` (`96.0 Wh`) | **`9m30s–9m32s`**（累計 `1.28×` / `83.4 Wh`） | **`6m06s`**（DiT `5m47s` / `51.5 Wh`†） | 上流 `d175746`+227G (`1.20×`) ＋12行計算 (`+1.07×`) ＋Sage2++ (`8m02s`) ＋12-step AB2（同題材 `1.32×` / 素比 `2.00×`） |
| **RTX PRO 6000 (96GB)** / Linux | `848×480 / 12.5fps` | `5m34s` (`19.41s/st`) | **`4m14s–4m15s`**（`1.31×`） | **`3m01s`**（T3 Warm / DiT `2m43s` / `21.5 Wh`†） | R8 アニメ 12-step：`4m19s` Cold（Warm 換算 `3m01s`） |
| **RTX 5070 Ti (16GB)** / Windows 11 | `848×480 / 12.5fps` | `306.49s` S1（Triton未復旧）<br>`220.13s` S2（素 `d24a32a`） | **`16m31s` Cold / `15m03s` Warm\***（`50.84s/st` / `50.1 Wh` / `11.13 GiB` VRAM） | **`11m36s` Warm（DiT `10m16s` / `13m04s` Cold\*）**（`37.2 Wh` / `11.10 GiB` VRAM） | R8 クジラ 12-step：`10m42s`（Warm テキスト込）/ `11m35s`（Cold テキスト込）。**96GB PRO 6000 比 `SSIM 0.925 / 0.920`！** |

*\*「非近似」は重み転送 100% バイト一致・追加量子化や Attention 近似なしを意味します（通常の CUDA 非決定性により同一構成再実行 `R1 vs R2` でも `SSIM 0.898 / 25.47 dB` の揺らぎが生じます）。5070 Ti Phase 4 は単一のウォーム `WeightSession`（`vram_cache_gb=5.25` でキャッシュ追い出しゼロ）で 4 本連続完走し、実測の Cold Step 1 差 `87.73s` を用いて Cold/Warm 換算も併記しています。*
*† PRO 6000 `T` 系の消費電力量（Wh）は DiT＋VAE＋Mux 合計（共通テキスト処理 `16.1s` ≈ `~1 Wh` 別）。平均電力は `473 W → 529 W` へ上昇しつつ、時間短縮で総消費電力量（Wh）が約 45% 削減されました。*

### 両機のボトルネック対比とブレイクスルー
1. **RTX PRO 6000（96GB・計算律速）**：
   - 上流 `d175746`＋`227.0 GiB` 常駐（Step 3〜16 ディスク読込中央値 `0.000 GB`）で `12m11s → 10m11s`（`1.20×`）。
   - 12 行非近似計算パック（Attention Unchunking・`ConvRot` `swiglu7_rotate`/`pre_rotated`・`BM=128/8-warp` Grouped GEMM）で **`9m30s`**（`+1.07×` / 累計 `1.28×`）。
   - **`SageAttention 2++`（`sm_120`, 自然対数 LSE 自己検証誤差 `0.00021`）** で **`8m02s–8m06s`**（`1.51×`）。
   - **`12-step Damped AB2`（`lower_order_final=True`, `r<=1.2`, 映像 `shift=7` / 音声 `shift=3` 独立）** で **`6m06s`**（25fps では素の 12-step Euler より SSIM/PSNR・目視とも良好）。
2. **物理 RTX 5070 Ti（16GB・Windows 11・I/O＋PCIe Gen4 ×4 律速）**：
   - 埋め込み Python 3.13 に欠落していた `Python.h` / `python313.lib` を公式開発ファイルから補完して Triton 5 カーネルを復旧（`306.49s S1 → 220.13s S2`）。
   - Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` 直接 I/O＋第 2 SSD の 25% Zstd 無劣化サイドカー＋`v4`（12M ブロック・16M ピース・先読み 3.5 GiB/4t・Zstd 4t・Staging 2t・Unchunked SDPA）でディスク待ちを完全隠蔽（`55.08s/step`）。
   - さらに **PCIe Attention-Overlap**（Attention 計算中に次層エキスパート 28 バッチ＝1.33 GiB を非同期 H2D 先送り）＋ **`vram_cache_gb=5.25` ウォーム常駐** で、定常 **`50.84 s/step`**（2-step プローブ `50.25s/step`、素 `d24a32a` Step 2 比 **`4.33–4.38×`**、GPU 使用率 **`97.9–98.1%`**、ピーク VRAM **`11.1 GiB`**、OOM 0、ウォーム 36 ステップ中ページング **`0.000`**）を達成し、**16-step `15分03秒`（Warm）/ `16分31秒`（Cold）**、**12-step AB2 `11分36秒`（Warm・DiT `10分16秒`）** まで短縮しました！
   - しかも **96GB PRO 6000（BF16 テキスト）と物理 16GB RTX 5070 Ti（Q4_K_M テキスト）の同題材比較で `SSIM 0.925`（16-step）／`SSIM 0.920 / 25.81 dB`（12-step AB2）** という極めて高い再現性を実証しました。

### 比較動画ギャラリー（全 8 本・44.1 kHz ステレオ音つき）

各サムネイルをクリックすると [Release `v1.0.0`](https://github.com/hibalos/magi2-single-gpu-bench/releases/tag/v1.0.0) の比較動画 MP4 を直接開けます（一括ダウンロード用 ZIP も Release に同梱）。

| プレビュー（クリックで MP4 を開く） | プレビュー（クリックで MP4 を開く） |
|---|---|
| [![cmp_02 水のクジラ 25fps](comparisons/cmp_02_PRO6000_25fps_whale_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_02_PRO6000_25fps_whale_2x2.mp4)<br>**`cmp_02`**: PRO 6000 25fps 水のクジラ `12m16s → 9m32s → 8m06s` ＋ 480p 12-step | [![cmp_05 96GB vs 16GB 直接比較](comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4)<br>**`cmp_05`**: PRO 6000 (96GB) vs 物理 RTX 5070 Ti (16GB) — `SSIM 0.925 / 0.920` |
| [![cmp_01 和太鼓 25fps 4段階](comparisons/cmp_01_PRO6000_25fps_taiko_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_01_PRO6000_25fps_taiko_2x2.mp4)<br>**`cmp_01`**: PRO 6000 25fps 和太鼓 4 段階（`12m11s → 10m11s → 9m30s → 8m04s`） | [![cmp_06 5070 Ti 16vs12＋2.3倍拡大](comparisons/cmp_06_5070Ti_480p_jumprope_16vs12_2x2.png)](https://github.com/hibalos/magi2-single-gpu-bench/releases/download/v1.0.0/cmp_06_5070Ti_480p_jumprope_16vs12_2x2.mp4)<br>**`cmp_06`**: 物理 RTX 5070 Ti 16GB 内 `16-step vs 12-step AB2/Euler` ＋ 2.3 倍顔拡大 |

- 全 8 本の一覧・直接リンク：[Release `v1.0.0`](https://github.com/hibalos/magi2-single-gpu-bench/releases/tag/v1.0.0) または上部の [Comparison Video Gallery](#comparison-video-gallery-all-8-mp4s-with-441-khz-audio) 参照。

### ドキュメント・実測データ・ライセンス
- Linux 96GB 再現ガイド：[docs/LINUX_96GB_GUIDE.md](docs/LINUX_96GB_GUIDE.md)
- Windows 16GB 再現ガイド：[docs/WINDOWS_16GB_GUIDE.md](docs/WINDOWS_16GB_GUIDE.md)
- 全実測データ：[docs/BENCHMARKS.md](docs/BENCHMARKS.md) · 監査用サニタイズ済生ログ：`results/`
- 未検証事項・不採用知見・今後のロードマップ・注意点：[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)
- SNS 投稿案：[docs/SNS_POST_DRAFTS.md](docs/SNS_POST_DRAFTS.md)
- **ライセンスについて**：独自スクリプトおよび Win32 I/O 基盤（`magi2_win_io.py`, `v2`, `v3`, `build_d_sidecar.py`）は MIT ライセンスですが、上流ラッパー改変ファイル（`magi2_pro6000_opt.py`, `magi2_damped_ab2.py`, `magi2_win_io_v4.py`）・MAGI-2 のモデル重みおよび生成物には Sand AI の [MAGI Model Community License v1.0](https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE)（同梱写し：[THIRD_PARTY_LICENSES/MAGI_MODEL_COMMUNITY_LICENSE_v1.0.txt](THIRD_PARTY_LICENSES/MAGI_MODEL_COMMUNITY_LICENSE_v1.0.txt)）が適用されます。利用条件の詳細はリンク先の公式ライセンス本文をご確認ください。
