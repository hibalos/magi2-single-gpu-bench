# Full Empirical Benchmarks — MAGI-2 (482B INT4 ConvRot) on Single GPU

All timings below are measured from real GPU runs unless explicitly labeled as a derived warm estimate or projection. Every standalone render is raw model output with native 44.1 kHz stereo audio (**no RIFE interpolation**, **no upscaling**, **no post-dubbed audio**). Comparison MP4s in `comparisons/` are downscaled and re-encoded solely for multi-panel viewing.

---

## 1. Tested Hardware & Software Configurations

*(These are the tested configurations, not hard minimum requirements; lower RAM/PCIe configurations remain unverified.)*

| Parameter | Testbed A: 96GB GPU (Linux) | Testbed B: 16GB Consumer GPU (Windows) |
|---|---|---|
| **GPU** | NVIDIA RTX PRO 6000 (96GB GDDR7, `sm_120`, 25fps mean 510–529 W) | NVIDIA GeForce RTX 5070 Ti (16GB GDDR7, `sm_120`, PCIe Gen4 ×4) |
| **Host RAM** | ~150 GiB peak RSS (~180 GB+ host RAM recommended) | 64 GiB installed (61.8 GiB usable) |
| **Storage** | NVMe storage (`~2.73 GB/s` sequential read) | Primary NVMe (`3.97 GB/s` sustained) + Secondary USB SSD (`1.02 GB/s` steady) |
| **OS / Runtime** | Ubuntu Linux, PyTorch `2.11.0+cu130`, CUDA `13.0`, cuDNN `9.19.0`, Triton `3.6.0` | Windows 11 Pro, Embedded Python `3.13.14` (+ dev headers), PyTorch `2.13.0+cu130`, CUDA `13.0`, cuDNN `9.20.0`, `triton-windows 3.8.0.post28` |
| **Wrapper Revision** | `185fb571c5` (baseline) → `d175746d8b` (optimized) | `d24a32aa1e` |
| **Model Footprint** | `MAGI-2-INT4-ConvRot` (244.85 GB / 228.04 GiB) + `Qwen3.5-27B BF16` (55.59 GB) + VAEs = **301.46 GB** | `MAGI-2-INT4-ConvRot` + `Qwen3.5-27B Q4_K_M` (16.74 GB) + VAEs = **262.63 GB** (+ 45.92 GB Zstd sidecar on secondary SSD) |

---

## 2. RTX PRO 6000 (96GB, Linux) — Full Progression

### 2A. Native 25fps (`896×512`, 130 frames, 5.20s — final frame duplicated once per wrapper spec)

| Stage | Run / Scene | Steps & Solver | Total Time (incl. Text Enc) | DiT Total | Step 2+ Median [min–max] | Step 3+ Read Med | NVML VRAM Peak | GPU Util / Mean W / Energy (Wh) | FFmpeg `All` SSIM / PSNR (`n=1`, H.264) | Audio (LUFS / dBTP) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Baseline** | R3 Taiko (Warm) | 16 Euler (`185fb57`) | `12m11s` (`730.8s`) | `709.3s` | `44.32s` [`44.29–44.36`] | `0.000 GB` | `84.90 GiB` | `94.1% / 472.7W / 95.96 Wh` | Reference | `-18.1 / -4.8` |
| **Baseline** | R5 Ink Crane (Warm) | 16 Euler (`185fb57`) | `12m12s` (`731.5s`) | `710.1s` | `44.30s` [`44.28–44.46`] | `0.000 GB` | `84.90 GiB` | `94.0% / 472.2W / 95.97 Wh` | Reference | `-28.3 / -4.8` |
| **Baseline** | R7 Anime Cold (other clip) | 16 Euler (`185fb57`) | `13m01s` (`781.0s`) | `761.8s` | `44.48s` [`44.46–45.29`] | `0.000 GB` | `83.88 GiB` | `88.7% / 448.5W / 97.31 Wh` | Cold ref | — |
| **Baseline** | R8 Water Whale (Warm) | 16 Euler (`185fb57`) | `12m16s` (`735.8s`) | `714.0s` | `44.49s` [`44.43–45.80`] | `0.000 GB` | `83.88 GiB` | `93.8% / 470.8W / 96.24 Wh` | Reference | `-19.6 / -3.6` |
| **P1** | R3 Taiko (`d175746` + 227.0 GiB retained) | 16 Euler (upstream) | `10m11s` (`611.2s`) | `590.4s` | `36.90s` | `0.000 GB` | `94.30 GiB` | `95.3% / 521.8W / 88.57 Wh` | vs Base: `0.940 / 27.74 dB` (`1.20×`) | `-17.4 / -2.9` |
| **P2** | R3 Taiko (+12-LOC non-approx) | 16 Euler | **`9m30s`** (`569.6s`) | `547.3s` | `34.12s` | `0.000 GB` | `94.30 GiB` | `94.8% / 527.1W / 83.39 Wh` | vs Base: `0.874 / 21.30 dB` (`1.07×` vs P1 / `1.28×` cumul.) | `-18.2 / -4.0` |
| **P2** | R8 Whale (+12-LOC non-approx) | 16 Euler | **`9m32s`** (`571.7s`) | `549.1s` | `34.30s` [`34.27–34.38`] | `0.000 GB` | `94.31 GiB` | `94.8% / 527.9W / 83.84 Wh` | vs Base: `0.818 / 22.10 dB` (`1.28×` cumul.) | `-19.9 / -4.5` |
| **P3** | R3 Taiko (+SageAttention 2++) | 16 Euler | **`8m04s`** (`483.6s`) | `461.4s` | `28.81s` | `0.000 GB` | `94.30 GiB` | `94.0% / 512.9W / 68.91 Wh` | vs Base: **`0.930 / 28.10 dB`** · vs P1: `0.917 / 26.90 dB` · vs P2: `0.873 / 21.39 dB` (`1.51×`) | `-17.6 / -5.2` |
| **P3** | R8 Whale (+SageAttention 2++) | 16 Euler | **`8m06s`** (`486.4s`) | `464.0s` | `28.96s` [`28.94–29.09`] | `0.000 GB` | `94.31 GiB` | `93.9% / 510.6W / 68.98 Wh` | vs P2: **`0.870 / 24.68 dB`** · vs Base: `0.812 / 21.90 dB` (`1.51×`) | `-19.7 / -4.5` |
| **P3 (T6)** | Jump Rope (`seed=42`) | 16 Euler + Sage2++ | **`8m02s`** (`482.1s`) | `462.9s` | `28.93s` [`28.91–28.96`] | `0.000 GB` | `94.28 GiB` | `97.7% / 529.2W / 68.51 Wh`† | 25fps 16-step ref | `-28.2 / -7.3` |
| **P4-AB2 (T7)** | **Jump Rope (`seed=42`)** | **12 Damped AB2 + Sage2++** | **`6m06s`** (`366.3s`) | **`347.1s`** | `28.93s` [`28.91–28.94`] | `0.000 GB` | `94.28 GiB` | `97.5% / 529.1W / 51.47 Wh`† | vs T6: **`0.904 / 23.63 dB`** (`1.32×` matched / `2.00×` cross-scene vs R3) | `-27.2 / -6.0` |
| **P4-Euler (T8)** | Jump Rope (`seed=42`) | 12 Plain Euler + Sage2++ | `6m06s` (`366.3s`) | `347.1s` | `28.92s` [`28.89–28.95`] | `0.000 GB` | `94.28 GiB` | `97.6% / 529.1W / 51.47 Wh`† | vs T6: `0.902 / 23.29 dB` (`1.32×` matched) | `-28.5 / -7.6` |

- **True same-config CUDA non-determinism baseline**: `R1` vs `R2` (identical `185fb57` config & seed `1001` at 480p) scored **SSIM `0.898` / PSNR `25.47 dB`**.
- **Energy note (`†`)**: `T6/T7/T8` shared one fresh `Qwen3.5-27B BF16` encoding (`16.09s`), which is included in `Total Time` (`482.1s`, `366.3s`) but excluded from per-arm `Wh` (`~1 Wh` difference). Mean power rose (`473W → 529W`) as GPU utilization increased (`94% → 97.5%`), while total GPU energy (`Wh`) dropped ~45% due to shorter runtime.
- **Retained cache**: `P1–P4` retained **`227.0 GiB`** (`144.97 GiB RAM + 82.00 GiB VRAM`) out of `228.04 GiB` shards; the remaining ~1 GiB stayed in OS page cache (`Step 3–16` read median `0.000 GB`).

### 2B. 480p / 12.5fps (`848×480`, 65 frames, 5.20s — cross-GPU parity resolution)

| Stage | Run / Scene | Steps & Solver | Measured Total Time | Step 2+ Median | Energy (Wh) | FFmpeg `All` SSIM / PSNR |
|---|---|---|---:|---:|---:|---|
| **Baseline Cold** | R1 Taiko (`seed=1001`) | 16 Euler (`185fb57`) | `6m47s` (`407.4s`, Cold S1 `92.3s`) | `19.35s` | `38.56 Wh` | Cold ref |
| **Baseline Warm** | R2 Taiko (`seed=1001`) | 16 Euler (`185fb57`) | `5m34s` (`333.8s`, Warm S1 `20.9s`) | `19.41s` | `36.86 Wh` | vs R1 (same config): **`0.898 / 25.47 dB`** |
| **P2** | R2 Taiko (`seed=1001`) | 16 Euler (12-LOC non-approx) | `4m15s` (`254.6s`, Warm) | `14.57s` | `32.36 Wh` | Non-approx (`1.31×`) |
| **P3** | R2 Taiko (`seed=1001`) | 16 Euler + Sage2++ | **`3m58s`** (`238.4s`, Warm) | `13.53s` | `28.88 Wh` | vs P2: **`0.902 / 24.40 dB`** (`1.40×`) |
| **P2 (T1)** | Jump Rope (`seed=42`) | 16 Euler (12-LOC non-approx) | `5m32s` Cold *(~`4m14s` warm derived)* | `14.66s` | `33.77 Wh` *(cold)*† | 480p ref |
| **P3 (T2)** | Jump Rope (`seed=42`) | 16 Euler + Sage2++ | **`3m56s`** (`236.1s`, Warm) | `13.60s` | `28.65 Wh`† | vs T1: **`0.907 / 23.15 dB`** |
| **P4-AB2 (T3)** | **Jump Rope (`seed=42`)** | **12 Damped AB2 + Sage2++** | **`3m01s`** (`181.5s`, Warm; DiT `2m43s`) | `13.61s` | **`21.47 Wh`**† | vs T1: `0.884 / 22.05 dB` (`1.84×` vs R2) |
| **P4-Euler (T4)** | Jump Rope (`seed=42`) | 12 Plain Euler + Sage2++ | `3m01s` (`181.3s`, Warm; DiT `2m43s`) | `13.60s` | `21.52 Wh`† | vs T1: **`0.890 / 22.51 dB`** (Euler higher on 480p) |
| **P4-AB2 (R8)** | Water Whale (`seed=7026`) | 12 Damped AB2 + Sage2++ | `4m19s` Cold (`259.3s`; `180.6s` = `3m01s` warm derived) | **`13.60s`** | `23.52 Wh` *(cold)* | Clean anime lines (`-20.8 LUFS / -4.8 dBTP`) |

### 2C. Audio-Visual Sync Measurement (Baseline R3 Taiko, 25fps, 40 ms/frame, ±20 ms midpoint uncertainty)
- **Hit 1**: visual stick contact midpoint `0.500s` (`0.480s` → `0.520s`) vs pre-mux 44.1 kHz WAV rise `0.495–0.505s` → **~0 ms offset**.
- **Hit 2**: visual stick contact midpoint `4.020s` (`4.000s` → `4.040s`) vs WAV rise `4.235–4.240s` → **~+215–220 ms audio lag (~5 frames)**.

---

## 3. Physical RTX 5070 Ti (16GB, Windows 11) — Non-Approximate Streaming Progression (`848×480 / 12.5fps`)

### 3A. Step-Time Probes vs Completed Full 16-Step Renders

*(Clearly separated: rows with `Probe (2–3 steps)` are controlled short A/B benchmarks, NOT completed 16-step renders.)*

| Phase / Arm | Run Type | Stack (Byte-Exact Weight Streaming) | Step 1 | Step 2+ | Matched Step Ratio | Completed 16-Step E2E | Peak NVML VRAM | Min Free RAM | Denoise Pages/s | GPU Util |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 0 (Initial)** | 1-step smoke | Portable Python 3.13 missing `Python.h` (Triton fallback) + `mmap` | `306.49s` | *(unmeasured)* | `1.00×` (S1) | *(stopped early)* | `10.07 GiB` | `16.68 GiB` | — | — |
| **Phase 1 Arm A** | 2-step probe | Official Python 3.13 headers/lib (Triton fixed) + `d24a32a` `mmap` | `270.06s` | `220.13s` | `1.00×` (S2) | *(probe only)* | `11.01 GiB` | `16.88 GiB` | `0` | — |
| **Phase 1 Arm B** | 3-step probe | + `magi2_win_io.py` (Win32 `NO_BUFFERING\|OVERLAPPED`) | `171.38s` | `108.02s` | `2.04×` (S2) | *(probe only)* | `11.13 GiB` | `20.80 GiB` | `0` | — |
| **Phase 1 Arm C** | 3-step probe | + `ram=28, experts=32, chunk=1024` | `137.48s` | `91.88s` | `2.40×` (S2) | *(probe only)* | `11.03 GiB` | `17.40 GiB` | `0` | — |
| **Phase 2 Arm D** | **Full 16-step (R8)** | `magi2_win_io_v2.py` (primary NVMe only) | `154.72s` | `116.58s` med | `1.89×` (S2) | **`33m29s`** (`2,009s`, `63.0 Wh`) | `11.15 GiB` | `6.95 GiB` | 2 low spikes | `52.0%` |
| **Phase 3 F3** | **Full 16-step (R8)** | `magi2_win_io_v3.py` (25% Zstd secondary SSD + replay + 580 MiB FP32 cache + ConvRot) | `133.07s` | **`71.45s` med** (`70.88s` S2) | `3.08×` (S2) | **`22m02s`** (`-11m27s` vs Ph2) | **`10.93 GiB`** | `9.76 GiB` | **`0`** | `85.2%` |
| **Phase 3B G2** | 2-step probe (Jump Rope) | `magi2_win_io_v4.py` (`12M/16M`, early lookahead 3.5G/4t, Zstd 4t, staging 2t, Unchunked SDPA) | `144.35s` | **`55.08s`** | `4.00×` (S2) | *(probe only)* | `11.04 GiB` | `11.95 GiB` | **`0`** | **`97.0%`** |
| **Phase 3B G3** | 2-step probe (Jump Rope) | **+ PCIe Attention-Overlap (`28 batches = 1.33 GiB` async H2D during Attention)** | **`136.58s`** | **`50.25s`** | **`4.38×` (S2 vs Arm A)** · `2.24×` (S1 vs Ph0) | *(see §4 below)* | **`12.45 GiB`** | `11.94 GiB` | **`0`**\* | **`97.5%`** |
| **Phase 4 G3 (T1)** | **Full 16-step (Jump Rope)** | Same `v4` + PCIe Overlap + `vram_cache=5.25 GiB` (warm-retainable) | `138.58s` (cold) | **`50.84s` med** [`50.76–51.09`] | **`4.33×` (S2 vs Arm A)** · `2.21×` (S1 vs Ph0) | **`16m31s` cold** (`990.9s`, `50.14 Wh`) / **`15m03s` warm\*** (`903.1s`) | **`11.13 GiB`** | `10.31 GiB` | `529.6` (cold S1 fill) | **`97.9%` (S2+)** |

*\* Phase 3B G3 probe recorded `0.000` pages/s across all 965 telemetry samples from startup through end of Step 2 (`2,896.7` pages/s in one cleanup sample `0.80s` post-Step-2 with `17.81 GiB` RAM free). Phase 4 T1 recorded a brief `529.6` pages/s peak during its cold Step 1 cache-fill (`min_free_ram=10.31 GiB`), after which Runs 2–4 (36 warm denoising steps) recorded `0.000` pages/s.*
*Note on Phase 3 vs Phase 2 R8 output: Phase 3 (`22m02s`) vs Phase 2 (`33m29s`) scored FFmpeg `All` SSIM `0.843` / PSNR `22.32 dB` with visually matched whale trajectory and splash timing (both byte-exact weight transport; difference reflects CUDA non-determinism across runs).*

### 3B. Phase 3B Step-2 Layer Breakdown (`magi2_win_io_v4.py` Effective Overlap Evidence)

| Arm | Layer Class (count) | Wall (ms) | Attn (ms) | MoE (ms) | Host Fill (ms) | H2D (ms) | Direct Read Misses | Wait / SideWait (s) | Overlap Batches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **G1 (v3)** | Mixed (13) / Disk (23) | `1,588` / `2,105` | `395` / `396` | `1,030` / `1,545` | `576` / `1,229` | `908` / `912` | `68.61 GB` (17,507 calls) | `1.199` / `0.000` | `0` |
| **G2 (v4)** | Mixed (13) / Disk (23) | **`1,452` / `1,456`** | `356` / `356` | `934` / `934` | `422` / `433` | `904` / `904` | **`0.000 GB` (0 calls)** | **`0.000` / `0.000`** | `0` |
| **G3 (v4+Ovl)** | Mixed (13) / Disk (23) | **`1,312` / `1,325`** | `405` / `409` | **`741` / `745`** | `431` / `453` | `926` / `905` | `0.084 GB` (6 calls) | **`0.000` / `0.000`** | **`27.9` / `27.8`** |

- In **G2**, disk-backed layers (`1,455.5 ms`) match RAM-mixed layers (`1,452.4 ms`) within **3.1 ms** with `0.000 GB` direct misses and `0.000s` measured worker wait — consistent with storage latency being fully hidden behind the `PCIe Gen4 ×4` H2D floor (`904 ms/layer`).
- In **G3**, overlapping 28 expert batches during `_attention` cuts MoE wall time by **`-190 ms/layer`** (`934 → 745 ms`), saving **`-4.83 s/step`** (`55.08s → 50.25s`).

### 3C. Storage, Zstd & Router/Trajectory Diagnostics (Windows 11)
- **4-pattern primary NVMe sustained read (306 GB total, `NO_BUFFERING|OVERLAPPED`)**: `3.62–3.97 GB/s` across every pattern (`v2` interleaved `3.964 GB/s`, `F3` 6t `3.708 GB/s`, monotonic `2t×16M` `3.869 GB/s`, monotonic `6t×8M` `3.968 GB/s`).
- **Simultaneous bus concurrency**: Primary NVMe `4.22 GB/s` + Secondary USB SSD `1.03 GB/s` + GPU H2D `5.50–7.03 GB/s` simultaneously with zero measurable bus contention.
- **Zstd Level 1 lossless ratio (27,648/27,648 frames byte-identical)**: `W_gate_up` `80.40%`, `W_down` `76.55%`, decode up to `10.13 GB/s` (8t).
- **MoE router activity (1,728 groups = 16 steps × 36 MoE layers × 3 modalities)**: Video tokens activate a median of **`4,029 / 4,096` (98.4%)** experts per layer (`min=2,272, p25=3,964`), ruling out lossless expert skipping.
- **Dual-shift trajectory error (`ab2_vs_trapezoid` rel L2)**: stays low (`0.036–0.055`) across steps 3–15, then spikes at the final step 16 (`reuse=0.196` video / `0.274` audio), empirically confirming why `lower_order_final=True` is mandatory.

### 3D. 16GB VRAM Allocator-Cap Probe (15.5 GiB Cap, 1-Step Full 40 Layers)
- `vram_cache=0` + `tile=256`: Text Encode `1.55 GiB` / DiT `3.56 GiB` / Video VAE `1.93 GiB` / Audio VAE `0.67 GiB` (alloc).
- `480p / 12.5fps` auto (`vram=7`): DiT `10.56 GiB` NVML peak (physical 5070 Ti confirmed `10.93–11.15 GiB` standard, `12.45 GiB` G3 overlap).
- `512p / 25fps` auto (`vram=3`): DiT `9.56 GiB` NVML peak (1-step cap probe only; physical 5070 Ti 25fps full render remains unverified).

---

## 4. Phase 4 Physical RTX 5070 Ti Unified Matrix (Jump Rope `seed=42` & R8 Whale `seed=7026`)

All 4 full clips ran consecutively inside ONE warm `WeightSession` (`2,881.06s` = `48m01s` total wall time, `magi2_win_io_v4.py` Arm G3, `ram_cache_gb=32`, **`vram_cache_gb=5.25`** → `36.97 GiB` total cached weights, `0` cache evictions across Runs 2–4, `0` OOM, `0` I/O errors, `0` sidecar misses). Sanitized raw JSON telemetry is included in [`results/rtx5070ti_phase4_summary.json`](../results/rtx5070ti_phase4_summary.json).

- **Fresh `Qwen3.5-27B Q4_K_M` text encoding**: Prompt A (`jumprope_t2v_jp`, cold OS cache) = **`75.49s`** (`0.62 Wh`); Prompt B (`anime_water_whale`, warm OS cache) = **`22.65s`** (`0.24 Wh`; cold-disk ref from Phase 3 = `93.73s`).
- **Measured cold Step-1 cache-fill penalty**: `138.58s − 50.84s = 87.73s` (used for the explicit `Warm*` / `Cold*` equivalent columns below).

### 4A. Timing, Telemetry & Energy (`848×480 / 12.5fps`, 65 frames, 5.20s, native 44.1 kHz stereo audio)

| Arm | Warm Cache | Step 1 | Step 2+ Med [min–max] | DiT Total | Fresh Text | VAE+Mux | E2E Warm\* (incl. Text) | E2E Cold\* (incl. Text) | Peak NVML VRAM | Min Free RAM | Denoise Pages/s | Steady GPU Util / W | E2E Energy (Wh) | Audio (LUFS / dBTP) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`T1` 16-step Euler (Non-Approx)** | Cold | `138.58s` | **`50.84s`** [`50.76–51.09`] | `15m03s` (`903.3s`) | `75.49s` | `12.05s` | **`15m03s`** (`903.1s`*) | **`16m31s`** (`990.9s`, actual) | **`11.13 GiB`** | `10.31 GiB` | `529.6` (cold fill) | `97.9% / 214.2W` | `50.14 Wh` | `-27.7 / -9.4` |
| **`T3` 12-step Damped AB2** | Warm | `54.55s` | **`50.86s`** [`50.75–52.26`] | **`10m16s`** (`616.2s`) | `75.49s` | `4.35s` | **`11m36s`** (`696.0s`, actual) | `13m04s` (`783.8s`*) | **`11.10 GiB`** | `11.00 GiB` | **`0.000`** | `98.1% / 213.6W` | **`37.18 Wh`** | `-27.1 / -10.4` |
| **`T4` 12-step Plain Euler** | Warm | `54.22s` | **`50.84s`** [`50.72–50.96`] | `10m14s` (`614.2s`) | `75.49s` | `4.34s` | **`11m34s`** (`694.0s`, actual) | `13m02s` (`781.8s`*) | **`11.10 GiB`** | `11.06 GiB` | **`0.000`** | `98.0% / 214.2W` | `37.19 Wh` | `-29.7 / -10.4` |
| **`R8` Whale 12-step Damped AB2** | Warm | `54.36s` | **`50.86s`** [`50.79–50.92`] | `10m15s` (`614.7s`) | `22.65s` (warm) | `4.38s` | **`10m42s`** (`641.7s` actual; `11m35s` w/ `75.5s` txt) | `12m09s` (`729.4s`*; `13m02s` w/ `75.5s` txt) | **`11.10 GiB`** | `10.91 GiB` | **`0.000`** | `98.1% / 213.9W` | **`36.78 Wh`** | `-20.9 / -3.9` |

- **Storage throughput during warm 12-step runs**: `C:` `2.99–3.00 GB/s` (`1,842 GB` per 12-step run), `D:` `0.79 GB/s` (`488 GB` per 12-step run), replay/lookahead misses only `0.69–1.22 GB` total (`52–94` calls over 12 steps), `12,047–12,065` overlapped PCIe batches, `292,605` verified Zstd frames with `0` errors.

### 4B. Within-5070 Ti & Cross-GPU Parity Quality Comparison (FFmpeg `All` SSIM / PSNR, `n=1`, 65 frames)

| Comparison Pair | Condition Difference | SSIM `All` | PSNR Avg | Observation |
|---|---|---:|---:|---|
| **5070 Ti `T3` (12st AB2) vs 5070 Ti `T1` (16st Euler)** | 12 vs 16 steps (same GPU, `seed=42`) | `0.882` | `21.05 dB` | Visibly crisper eyes/bangs/jersey on 2.3× crop (`cmp_06`) |
| **5070 Ti `T4` (12st Euler) vs 5070 Ti `T1` (16st Euler)** | 12 vs 16 steps (same GPU, `seed=42`) | **`0.889`** | **`21.49 dB`** | Mirrors PRO 6000 480p (`0.884` vs `0.890`): Euler +0.44 dB PSNR, AB2 sharper visually |
| **5070 Ti `R8` (12st AB2) vs 5070 Ti Phase 3 `R8` (16st)** | 12 vs 16 steps (`v4` vs `v3`, `seed=7026`) | `0.792` | `20.34 dB` | Clean anime lines/whale/splash; `-26.2%` DiT energy |
| **5070 Ti `T1` (16st) vs PRO 6000 `T1` (16st)** | **16GB Win (`Q4_K_M`) vs 96GB Linux (`BF16`)** | **`0.925`** | **`23.69 dB`** | **Higher than same-GPU `R1 vs R2` CUDA non-determinism (`0.898`)** (`cmp_05`) |
| **5070 Ti `T3` (12st AB2) vs PRO 6000 `T3` (12st AB2)** | **16GB Win (`Q4_K_M`+SDPA) vs 96GB Linux (`BF16`+Sage2++)** | **`0.920`** | **`25.81 dB`** | Near-identical subject identity, lighting, and motion (`cmp_05`) |
| **5070 Ti `R8` (12st AB2) vs PRO 6000 `R8` (12st AB2)** | **16GB Win (`Q4_K_M`+SDPA) vs 96GB Linux (`BF16`+Sage2++)** | `0.760` | `19.11 dB` | Dynamic anime splashes diverge in exact spray shape; composition matched (`cmp_08`) |
