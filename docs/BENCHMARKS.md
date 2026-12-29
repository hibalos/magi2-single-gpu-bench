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

---

## 5. Physical RTX 5070 Ti Stage 1 & 2 — Sequential GGUF Preload, Dynamic `K`-Sweep & 10-Step Paired-`u` (`p=1.25`) Solver Matrix

All Stage 1 and Stage 2 runs executed inside ONE persistent warm `WeightSession` (`3,003.78s` total wall time, `magi2_win_io_v4.py`, `ram_gib=32`, `vram_gib=5.25` → `36.97 GiB` cached weights, `0` cache evictions, `0` OOM, `0` I/O errors, `0` sidecar misses) on the side-profile waist-up jump-rope preset (`jumprope_side_jp`, `seed=42`, `848×480 / 12.5fps`, 65 frames, 5.20s, native 44.1 kHz stereo audio). Sanitized raw JSON telemetry: [`results/rtx5070ti_stage12_summary.json`](../results/rtx5070ti_stage12_summary.json).

### 5A. Stage 1.1 — Sequential 16 MiB GGUF Preload (`Qwen3.5-27B-Q4_K_M.gguf`, 16.74 GB on Secondary SSD)

| Measurement | Preload (`D:` Seq) | `encode_text` | **Total Cold Text** | `D:` Read During `encode_text` | Peak NVML VRAM | Energy |
|---|---:|---:|---:|---:|---:|---:|
| **Phase 4 Baseline** (`mmap` cold, no preload) | — | `75.49s` | `75.49s` | ~16.74 GB (random page faults) | — | `0.62 Wh` |
| **Stage 1.1** (16 MiB sequential preload, `jumprope_side_jp`, `[277, 5120]`) | `18.38s` (`0.91 GB/s`) | `40.09s` | **`58.47s`** (`-17.0s`) | `0.013 GB` (OS cache hit) | `1.64 GiB` | `0.40 Wh` |
| **Stage 3A** (`v5.preload_file_sequential`, `jumprope_side_fem_jp`, `[444, 5120]`) | `18.62s` (`0.90 GB/s`) | `35.43s` | **`54.06s`** (`-21.4s`) | OS cache hit | `1.67 GiB` | `0.36 Wh` |

### 5B. Stage 1.2 — Warm Dynamic PCIe Ring `K`-Sweep (`attn_overlap_batches`, 2-Step Warm Probes after `141.21s` Cold Warmup)

| `K` (`attn_overlap_batches`) | Step 1 | **Step 2** | Step-2 `wait_s` | Direct Misses (S2) | Peak NVML VRAM | WDDM Shared | Min Free RAM | Pages Out/s | Selection |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `28` | `54.43s` | `50.88s` | `0.000s` | `0.168 GB` (12) | `10.903 GiB` | `210 MiB` | `11.05 GiB` | `0.0` | Safe baseline |
| `40` | `51.87s` | `50.85s` | `0.000s` | `0.537 GB` (40) | `11.538 GiB` | `210 MiB` | `10.97 GiB` | `0.0` | Safe |
| **`48`** | **`50.44s`** | **`48.86s`** | `4.509s` | `0.537 GB` (40) | **`11.929 GiB`** | `210 MiB` | `11.07 GiB` | **`0.0`** | **Auto-selected (`K* = 48`)** |
| `56` | `50.55s` | `48.99s` | `7.057s` | `0.738 GB` (56) | `12.319 GiB` | `210 MiB` | `11.08 GiB` | `0.0` | Safe (disk wait rises) |

### 5C. Stage 2 — 4-Way Side-Profile Jump Rope Solver & Paired-`u` Schedule Matrix (`magi2_win_io_v4.py`, `K* = 48`, Warm Session, `seed=42`)

All 4 runs used `magi2_win_io_v4.py` (`K* = 48`) and `u_i = (1 - i / N) ** u_power` paired identically across video (`shift=7.0`) and audio (`shift=3.0`) with `lower_order_final=True`. `E2E Warm` adds the full `58.47s` cold preloaded text encode (`enc_only` without the `18.38s` preload is `18.38s` shorter).

| Arm | Steps / `u_power` / Video+Audio Solver | Step 1 | Step 2+ Med [min–max] | **DiT Total** | **E2E Warm (incl. `58.5s` txt)** | Speedup vs `S1` (DiT / E2E) | Peak NVML VRAM | Min Free RAM | Denoise Peak Pages/s | Steady GPU% / W | E2E Energy | FFmpeg `All` SSIM / PSNR vs `S1` (`n=1`) | Audio (LUFS / dBTP) |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|---|---|
| **`S1`** | `16` / `1.00` / Euler + Euler (Ref) | `50.67s` | `49.01s` [`48.90–49.29`] | `13m07s` (`786.8s`) | `14m12s` (`851.8s`) | `1.00×` / `1.00×` | `11.93 GiB` | `10.90 GiB` | `0.0` | `97.3% / 220.7W` | `48.74 Wh` | Reference | `-28.4 / -10.3` |
| **`S2`** | `12` / `1.00` / AB2(`0.30`) + AB2(`1.20`) | `50.50s` | `48.98s` [`48.87–49.11`] | `9m50s` (`590.1s`) | `10m53s` (`652.9s`) | `1.33×` / `1.30×` | `11.93 GiB` | `11.02 GiB` | `0.0` | `97.4% / 221.1W` | `36.73 Wh` | `0.9205` / `23.65 dB` | `-25.9 / -8.4` |
| **`S3`** | `10` / **`1.25`** / AB2(`0.30`) + AB2(`1.20`) | `50.61s` | `48.95s` [`48.82–49.13`] | **`8m12s`** (`492.1s`) | **`9m15s`** (`554.8s`) | **`1.60×` / `1.54×`** | `11.93 GiB` | `10.88 GiB` | `0.0` | `97.5% / 221.1W` | **`30.70 Wh`** | `0.9228` / `24.64 dB` | `-25.5 / -6.6` |
| **`S4` 🏆** | **`10` / `1.25` / Euler Video + AB2 Audio (`1.20`)** | `50.50s` | **`48.94s`** [`48.89–49.14`] | **`8m12s`** (`492.1s`) | **`9m15s`** (`554.9s`) | **`1.60×` / `1.54×`** | `11.93 GiB` | `10.98 GiB` | `4,674.4`\* | `97.4% / 221.9W` | **`30.81 Wh`** | **`0.9231` / `24.66 dB`** (`+1.01 dB` vs 12st `S2`!) | `-25.5 / -5.8` |

*\* `S1`, `S2`, and `S3` recorded `0.0` pages/s across all denoising steps; `S4` recorded a peak of `4,674.4` pages/s during denoising while `min_free_ram` remained `10.98 GiB` (`0` OOM, `0` I/O errors; summary JSON logs peak rate, not spike count).*
- **Key Stage 2 finding (`v4 K=48`)**: Tail-heavy paired-`u` warping (`p=1.25`) at **10 steps (`S4`)** beat uniform **12 steps (`S2`)** by **`+1.01 dB` PSNR (`24.66` vs `23.65 dB`) and `+0.0026` SSIM** while saving **`1m38s`** and **`5.9 Wh`** (`cmp_09`, `cmp_10`).

---

## 6. Physical RTX 5070 Ti Stage 3 — `magi2_win_io_v5.py` Runtime A/B, FEM Physics Prompt & MAGI-2 6-Step → MiniMax H3 Hybrid

Sanitized raw JSON telemetry: [`results/rtx5070ti_stage3_summary.json`](../results/rtx5070ti_stage3_summary.json). Subject: `jumprope_side_fem_jp` (`seed=42`, different prompt from Stage 2's `jumprope_side_jp`, with visual motion cues adapted from the public 2026-12-29 FEM reduced-order fitting short report).
*(Hash note: `results/rtx5070ti_stage3_summary.json` records `v5_len=28595` / `v5_sha256=193ba0fd...` from the tested file before prepending the 311-byte 4-line license attribution header in `patches/magi2_win_io_v5.py`; the code body is byte-identical.)*

### 6A. Stage 3A — `magi2_win_io_v5.py` Warm A/B & FEM Renders (`848×480 / 12.5fps`, `0` OOM / `0` Errors / `0` Direct Misses / `0.0` Pages/s)

| Trial / Run | `v5` Config (`cross / attn`) | Steps / Solver | Step 1 | Step 2+ Med [min–max] | DiT Total | E2E Warm (incl. `54.1s` txt) | Peak NVML VRAM | `C:` / `D:` GB/s | `wait_s` / Direct GB | Energy (E2E) | Quality / Notes |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---|
| `V5_0_48` (2st probe) | `0 / 48` (cross-layer off) | 2 Euler | `51.16s` | `48.18s` (S2) | — | — | `11.83 GiB` | `3.18 / 0.84` | `4.39s` / `0.000` | — | `prestage_used=1,728` (S2); 2-step sum `99.3s` |
| `V5_28_48` (2st probe) | `28 / 48` | 2 Euler | `55.56s` | `49.21s` (S2) | — | — | `11.83 GiB` | `3.11 / 0.82` | `0.000s` / `0.000` | — | `cross=980, attn=748` (S2) |
| **`V5_28_56` (2st probe)** | **`28 / 56`** | 2 Euler | `54.14s` | **`48.17s`** (S2) | — | — | `12.22 GiB` | `3.18 / 0.84` | `2.18s` / `0.000` | — | Auto-selected on S2 (`-0.02s` vs `0/48`, within `n=1` noise; 2-step sum `102.3s`) |
| **`F1` (10-step FEM)** | `28 / 56` | `10` `p=1.25` EulerVid+AB2Aud | `54.35s` | **`48.27s`** [**`48.00`**–`54.86`] | **`8m27s`** (`507.4s`) | **`9m28s`** (`568.2s`) | `12.23 GiB` | `3.03 / 0.80` | `54.10s` / `0.000` | `31.14 Wh` | `48.00s` single-step min (`48.27s` med); different prompt (no 16st ref); `-25.5 / -8.4` |
| **`F2` (6-step Draft)** | `28 / 56` | `6` `p=1.00` Euler+Euler | `53.90s` | `55.35s`\* [`54.78–61.98`] | **`5m41s`**\* (`341.4s`) | **`6m40s`**\* (`399.8s`) | `12.22 GiB` | `2.71 / 0.72`\* | `132.05s` / `0.000` | **`19.38 Wh`** | **`F2 vs F1`: SSIM `0.9420` / PSNR `26.47 dB`** (`-30.0 / -8.9`) |

*\* `v5` A/B & throughput note: On Step 2 alone, `v5` reached `48.17s` (`28/56`) vs `48.18s` (`0/48`, cross-layer off) — within `n=1` measurement noise (and `0/48` had a faster 2-step sum `99.3s` vs `102.3s`), so cross-layer prestaging's isolated gain over `v5 0/48` is not established on this setup. During the later steps of `F1` and `F2`, measured primary NVMe read throughput fell `3.18 → 3.03 → 2.71 GB/s`; drive temperature was not logged, so the cause is unconfirmed (thermal throttling or background OS/disk I/O are both possible; Stage 2 held `3.13 GB/s` steadily across 50 minutes).*

<a id="6b-stage-3b"></a>
### 6B. Stage 3B — MAGI-2 6-Step Draft → MiniMax H3 (`960×544 / 24fps / 124f / 5.167s`, `sfumato tela 0.6.1`, `seed=42`)

Runtime: `tela 0.6.1` (`--vram-budget 14gb`, `minimax_h3_ref2va_pruned_int8_convrot` + `pika_h3_flex_ref2va_v1_bf16` 6-step LCM + `qwen3vl_32b_minimax_h3_nvfp4_awq`; video VAE encode `fp16`, decode `int8_convrot` `ViT3DDecoder` since stock `tela 0.6.1` lacks CrispVAE decoder). Before Stage 3B, `F2` (`848×480 / 12.5fps`) was resampled via FFmpeg Lanczos to `960×544 / 24fps / 124f` (`_f2_960x544_24fps_124f.mp4`) for H3 input and SSIM/PSNR structural fidelity evaluation.

| Arm | Pipeline | H3 Wall (Load / Enc / DiT / VAE) | **Summed Stage Time (`F2` + H3)**† | H3 Prompt Cache | Peak NVML VRAM (`tela` Peak) | Summed Energy† | Audio Source (LUFS / dBTP) | FFmpeg `All` SSIM / PSNR vs `F2(544p Lanczos)` (`124f`) |
|---|---|---|---:|---|---:|---:|---|---|
| **`H1`** | MiniMax H3 Solo (`denoise=1.0`, no MAGI-2) | **`2m31s`** (`151.5s`; `0.94 / 79.06 / 24.82 / 9.79s`) | `2m31s` (H3 only) | `miss` (cold disk `78.4s`) | `13.02 GiB` (`13.74 GiB`) | `2.89 Wh` | H3 32 kHz (`-25.0 / -1.2`) | `0.8249` / `17.62 dB` (independent motion) |
| **`H2`** | MAGI-2 6st (`F2`) → H3 **Path B Guide Video** (`--guide`, `denoise=1.0`) | **`1m50s`** (`110.0s`; `1.10 / 27.36 / 41.52 / 7.59s`) | **`8m30s`** (`509.8s`) | `miss` (warm OS; `guide=5.5s`) | `13.00 GiB` (`13.68 GiB`) | `24.00 Wh` (`19.38 + 4.62`) | H3 32 kHz (`-38.2 / -11.4`) | `0.9225` / `25.40 dB` |
| **`H3` 🏆** | **MAGI-2 6st (`F2`) → H3 Path A Canvas V2V** (`--canvas`, `--denoise 0.58` sigma, `--diff-diffusion auto`, `--audio none` + MAGI-2 `F2` WAV) | **`1m04s`**\* (`64.2s`; `0.77 / 13.45 / 12.42 / 5.33s`) | **`7m44s`**\* (`463.9s`) | **`hit`**\* (`prompt_ms=7.9 ms`) | `13.02 GiB` (`13.74 GiB`) | **`21.89 Wh`** (`19.38 + 2.51`) | **MAGI-2 44.1 kHz** (`-30.0 / -8.9`) | **`0.9604` / `32.06 dB`** |

> **\* Methodological disclosure on `H3` timing & `†` stage sums**:
> - `Summed Stage Time` (`463.9s` / `509.8s`) and `Summed Energy` sum `F2` + `H3`/`H2` wall times and energy directly; they exclude the separate ~1–2s FFmpeg Lanczos resample (`F2 → 544p/24fps`) and final audio mux step.
> - `H3` shared an isolated `TELA_CACHE` with `H1` on the same prompt, so `tela` logged `cache prompt=hit (prompt_ms=7.9 ms)` and spent `13.45s` encoding the canvas video only. Without a pre-cached H3 prompt embedding, adding `~22s` (warm OS disk, matching `H2`'s `enc - guide`) or `~78.4s` (cold OS disk, matching `H1`'s `prompt_ms`) yields an estimated uncached summed time of **`~8m06s` (warm OS)** to **`~9m02s` (cold OS)** (uncached H3 energy was not directly measured) — still faster than MAGI-2 10-step `F1` (`9m28s`) while outputting **`960×544 / 24fps`** (`1.3×` pixels, `1.92×` framerate) and native 44.1 kHz MAGI-2 audio (`cmp_11`, `cmp_12`).
