# Windows 16GB GPU（RTX 5070 Ti クラス）再現ガイド

482B パラメータの `MAGI-2-INT4-ConvRot`（約 262.6 GB）を、**Windows 11 + 16GB VRAM GPU + 64 GiB RAM + NVMe SSD（＋任意の第 2 SSD）** で非近似（重み転送 100% バイト一致）のまま **`48.86–49.01 秒/step`（`v4 K=48`）／`48.17–48.27 秒/step`（`v5` ランタイム、単一ステップ最小 `48.00 秒`）** まで高速化し、**`v4 K=48` ＋ 10-step `p=1.25` 映像Euler＋音声AB2 を `9分15秒`（DiT `8分12秒`・SSIM `0.9231`）**、さらに **MAGI-2 6-step（`v5`）→ MiniMax H3 経路A Canvas V2V（`960×544 / 24fps`＋44.1 kHz 音声）をステージ合算 `7分44秒`（H3 プロンプトキャッシュヒット時、`21.9 Wh`）** で完走させる再現手順です。

---

## 1. 動作確認済み環境・事前チェック

*(以下は本検証で確認済みの構成であり、32 GiB RAM 等の下限構成は未検証です。)*

| 項目 | 検証済み構成 | 注意点 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti 16GB (`sm_120`, PCIe Gen4 ×4) | `vram_gib=5.25` 併用時の NVML ピーク：`v4 (K=28)` **`11.10–11.13 GiB`**、`v4 (K=48)` **`11.93 GiB`**、`v5 (cross=28, attn=56)` **`12.22–12.23 GiB`** |
| システム RAM / ページファイル | 64 GiB（実効 61.8 GiB）＋ページファイル 24 GiB | `ram_gib=32` 運用で空き RAM 最小 **`10.3–11.2 GiB`**（Stage 3A `v5` 全工程・Stage 2 `S1`–`S3` は推論中ページング `0.0`；`S4` のみ推論中ピーク `4,674.4` pages/s を記録） |
| 主ストレージ | 内蔵 NVMe SSD（実測持続 `3.97 GB/s`） | モデル一式 **`262.63 GB`**＋余裕最低 `50 GB`（推奨空き `320 GB+`）。Stage 3A 終盤では `3.18 → 2.71 GB/s` へ低下（温度未計測のため発熱／バックグラウンド I/O 要因は未確定） |
| 第 2 ストレージ（任意・強く推奨） | 外付け USB SSD（実測 `1.02 GB/s`） | Zstd 25% サイドカー用に **`45.92 GB`**（再作成時は一時的に倍の空き推奨）。USB 切断防止のため省電力スリープ無効化を推奨 |
| ラッパー固定リビジョン | `mesmerlord/ComfyUI-MAGI2Wrapper` @ `d24a32aa1eb78e134819a9fda1929795a2cef6a9` | `git clone` 後に必ず固定コミットへ `checkout` すること |
| パッチ依存チェーン | `magi2_win_io.py` → `v2` → `v3` → `v4` → **`v5`** | `v5` は `v1`〜`v4` を import するため、**5 ファイルを同一 `patches/` フォルダに揃えること** |

**まず高負荷時の PCIe リンク幅を確認してください**（ノート / ミニ PC / 外付け GPU 環境では `×4` 動作が多く、これが H2D 理論下限を決めます）：
```powershell
nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv
```

---

## 2. 最重要トラップ：埋め込み Python 3.13 の Triton 復旧

`ComfyUI_windows_portable` などの埋め込み Python（`python_embeded`）には **`include\Python.h`** と **`libs\python313.lib`** が欠落しています。
このまま実行すると `triton-windows` が入っていても JIT コンパイルが失敗し、**MAGI-2 の Triton 5 カーネルが無言で遅い PyTorch フォールバックに落ちます**。

### 確認コマンド（必ず対象の埋め込み Python を明示実行）
```powershell
$Python = ".\ComfyUI_windows_portable\python_embeded\python.exe"
& $Python -c "import sysconfig, pathlib; inc = pathlib.Path(sysconfig.get_paths()['include']) / 'Python.h'; lib = pathlib.Path(sysconfig.get_config_var('installed_base')) / 'libs' / 'python313.lib'; print('Python.h:', inc.is_file(), '| python313.lib:', lib.is_file(), '| arch:', sysconfig.get_platform())"
```

### 安全な復旧手順（既存の `torch` / `triton-windows` / `transformers` を一切変更しない）
1. `& $Python --version` で正確なパッチバージョン（例：`3.13.14`）を確認し、公式 `python.org` の同バージョン `amd64/dev.msi`（`https://www.python.org/ftp/python/<VERSION>/amd64/dev.msi`）を取得します。
2. 管理者権限不要の展開コマンドで**絶対パス指定**して一時展開します：
   ```powershell
   $TargetDir = (Resolve-Path .).Path + "\py313_dev_extract"
   msiexec /a ".\dev.msi" /qn "TARGETDIR=$TargetDir"
   ```
3. 展開された `include\` と `libs\` を `python_embeded\` 配下へコピーします（`python.exe` や `Lib\site-packages` は触りません）。
4. 再度確認コマンドで `Python.h: True | python313.lib: True` を確認し、Triton 5 カーネル（`unpack`, `grouped_mm`, `swiglu7`, `swiglu7_rotate`, `rms_norm`）がフォールバックゼロで通ることを検証します。

---

## 3. ラッパー固定・モデル取得・Zstd サイドカー作成

```powershell
$Python  = ".\ComfyUI_windows_portable\python_embeded\python.exe"
$Wrapper = ".\ComfyUI-MAGI2Wrapper"
$Models  = ".\magi2_models"
$Sidecar = "D:\magi2_d_sidecar"

git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper $Wrapper
git -C $Wrapper checkout --detach d24a32aa1eb78e134819a9fda1929795a2cef6a9

# モデル取得（合計約 262.6 GB、先に --dry-run 推奨）
& $Python (Join-Path $Wrapper "download.py") --format int4 --text-encoder q4_k_m --models-dir $Models

# 第 2 SSD へ 25% Zstd 無劣化サイドカー作成＋全 27,648 フレームバイト一致検証（約 45.92 GB）
# ※ Git for Windows 同梱の libzstd.dll を使えるため zstandard の追加 pip 導入は不要です
& $Python .\patches\build_d_sidecar.py `
  (Join-Path $Models "MAGI-2-INT4-ConvRot") `
  $Sidecar `
  --mode stripe --ratio 0.25 --batch 32 --codec zstd --level 1 --verify
```
> **重要（モデルコピー時のタイムスタンプ注意）**：サイドカーのマニフェストは元シャードのサイズと更新日時（`mtime`）を照合します。モデルフォルダを別ドライブへコピーしてタイムスタンプが変わると、サイドカーは警告を出して主 SSD 読込へ自動フォールバックします（その場合はサイドカーを再作成してください）。

---

## 4. `magi2_win_io_v4.py`（Arm G3）の実行

### なぜ `v4` でディスク待ちがほぼ完全に消えたのか
`C:` 実シャード 4 パターン計測で「2 GB/s しか出ないのは QLC 物理限界」説を覆し、`C:` 持続 **`3.97 GB/s`**・`C:+D:+H2D` バス競合ゼロを実証しました。低速だった真因は 4 つのソフトウェア設定でした：
1. `v2` の `4 MiB` 細切れ先読みで要求スレッドが追い越し再読込ループ発生 → **`block_mb=12`, `lookahead_workers=4`, `lookahead_gib=3.5`** で解消。
2. `v1` の `8 MiB` ピースが非 4K オフセットで毎回 `8 MiB + 4 KiB` に分割 → **`piece_mb=16`** で吸収。
3. `v3` リプレイ方式で `68.6 GB` の同期ミス読込が発生 → **`early_lookahead=True`** で `direct_bytes` を **`0.000 GB`** へ削減。
4. `sidecar_workers=2` が USB SSD 上限（`1.02 GB/s`）を律速 → **`sidecar_workers=4`** で解放。

さらに **`attn_overlap_batches=28`**（Attention 計算中に次層エキスパート 28 バッチ＝1.33 GiB を非同期 H2D 先送り）と **`unchunked_sdpa=True`** を組み合わせ、**`71.92s → 50.25s/step`**（GPU 使用率 `97.5%`）を達成しています。

### 重要知見：連続生成で 37 GiB キャッシュを保持する `--vram-gib 5.25`
16GB GPU で 2 本目以降も Cold Step 1（`+87.7 秒`）を省くには、同一 `WeightSession` を使い回す際に **`--vram-gib 5.25`** を指定します。
自動 VRAM 上限（`~6.6 GiB`）だと、次クリップ開始時の空き VRAM チェック（`< 8 GiB` ガード）に引っかかり 37 GiB の RAM+VRAM キャッシュが毎回破棄されますが、`5.25 GiB VRAM + 31.72 GiB RAM = 36.97 GiB` に収めることで **キャッシュ追い出し 0 回・ピーク NVML VRAM `11.10 GiB`・全 4 本連続完走（48 分 01 秒）** を達成できます。

### 実行コマンド（PowerShell）
```powershell
# 事前検証（--preflight）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper `
  --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --preset jumprope_jp --mode 480p --steps 16 --solver euler `
  --win-io v4 --sidecar-dir $Sidecar --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 `
  --attn-overlap 28 --preflight

# 本番実行（16-step 非近似：Cold 16分31秒 / Warm 15分03秒；--verified-sidecar は --verify 合格済みのみ指定）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper `
  --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --preset jumprope_jp --mode 480p --steps 16 --solver euler `
  --win-io v4 --sidecar-dir $Sidecar --verified-sidecar `
  --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --attn-overlap 28 --tile-size 512

# 12-step Damped AB2 高速化（Warm 11分36秒・DiT 10分16秒 / Cold 13分04秒）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper `
  --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --preset jumprope_jp --mode 480p --steps 12 --solver ab2 `
  --win-io v4 --sidecar-dir $Sidecar --verified-sidecar `
  --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --attn-overlap 28 --tile-size 512
```

### 安全運用のヒント・トラブルシュート
- **VRAM 余裕を広げたい場合（Arm G2）**：`--attn-overlap 0` にすると NVML ピークが `11.04 GiB`（自動 VRAM 上限時 `12.45 → 11.04 GiB`）へ下がり、`55.08 s/step` で安定動作します。`--vram-gib 5.25` 併用時は `attn_overlap=28` でもピーク `11.10–11.13 GiB` に収まります。
- **ページング（スワップ）が出た場合**：`--ram-gib` を `32 → 28` へ下げてください（Windows WDDM 下では 12.5 GiB 等の大規模 `pin_memory` 確保は `HostCache` と競合するため、`v4` は意図的に非 Pinned 匿名マッピングを使用）。
- **Windows Defender / NVMe 発熱**：本検証ではセキュリティ除外の広範な変更は行わず `50.25 s/step` を達成しました。連続生成時はタスクマネージャや CrystalDiskInfo 等で NVMe 温度と Defender CPU 負荷を監視することを推奨します。
- **`BM=128` は 5070 Ti 480p ではオフ推奨**：PRO 6000（25fps）では有効ですが、5070 Ti 480p 形状では `0.81–0.93×` と遅くなるため `v4`/`v5` では `bm128_grouped=False` を既定にしています。

---

## 5. `v1.1.0` 推奨最速：Stage 2（`v4 K=48`）＆ Stage 3A（`v5`）＋ GGUF 連続プリロード ＋ 10-step `p=1.25`

- **Stage 2 実測ヘッドライン（`S4`、`v4 K=48`、`jumprope_side_jp`）**：`v4` で `--attn-overlap 48`＋16 MiB GGUF 連続プリロード（`58.47s`）＋終盤重視のペアード `u` スケジュール（`u_i = (1 - i/10)^1.25`）＋映像 Euler＋音声 AB2（`r_aud=1.20`）により、**DiT `8分12秒` / E2E `9分15秒`（`48.94s/step`）で 12-step 均等より `+1.01 dB` 高画質（SSIM `0.9231 / 24.66 dB`）・16-step 比 `1.60×` DiT / `1.54×` E2E** を達成しました。
- **Stage 3A（`F1`、`v5`、`jumprope_side_fem_jp`）**：`magi2_win_io_v5.py` は `v4` 上に新プリステージャと Win32 `FILE_FLAG_SEQUENTIAL_SCAN` プリロード（`54.06s`）を統合し、Step 2 `48.17s`（`28/56`）・`48.18s`（`0/48`、クロスレイヤー ON/OFF 差は `n=1` 誤差内）、本番 `F1` 中央値 **`48.27s/step`**（最小 `48.00s`、DiT `8分27秒` / E2E `9分28秒`、別プロンプトのため 16-step 基準なし）を記録しました。
- **タイミング会計の注意**：`--warmup` を付けると GGUF プリロードと OS ページキャッシュがウォームアップ時に消費されるため、2 回目の計測ランの `text_encode_s` はウォーム値になります。本リポジトリの公開 E2E（`9m15s` / `9m28s`）に揃えた値も出力 JSON の `e2e_with_cold_preloaded_text_s` に自動記録されます。

```powershell
# ① Stage 2 ヘッドライン再現（S4: v4 K=48 + GGUF 連続プリロード + 10-step p=1.25 EulerVid/AB2Aud -> DiT 8m12s / E2E 9m15s）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper `
  --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --preset jumprope_side_jp --mode 480p `
  --steps 10 --schedule-power 1.25 `
  --video-solver euler --audio-solver ab2 --audio-r-clamp 1.2 `
  --win-io v4 --attn-overlap 48 --preload-gguf `
  --sidecar-dir $Sidecar --verified-sidecar `
  --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --tile-size 512 --warmup

# ② Stage 3A FEM 再現（F1: v5 cross=28/attn=56 + GGUF 連続プリロード + 10-step p=1.25 -> DiT 8m27s / E2E 9m28s）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper `
  --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --preset jumprope_side_fem_jp --mode 480p `
  --steps 10 --schedule-power 1.25 `
  --video-solver euler --audio-solver ab2 --audio-r-clamp 1.2 `
  --win-io v5 --cross-layer-batches 28 --attn-overlap 56 --min-free-gib 2.0 --preload-gguf `
  --sidecar-dir $Sidecar --verified-sidecar `
  --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --tile-size 512 --warmup
```

---

## 6. 2 段階ハイブリッド：MAGI-2 6-step → MiniMax H3 経路A Canvas V2V（`960×544 / 24fps`）

482B MAGI-2 で `6-step` ドラフト（同一 FEM プロンプトの `F1` 10-step 比 `SSIM 0.9420 / 26.47 dB` ＋ ネイティブ 44.1 kHz 音声）を生成し、[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)（`tela 0.6.1`）上の MiniMax H3（Pika 6-step LCM）で Canvas V2V（`--denoise 0.58`、開始シグマ指定・実効 3 LCM 区間）を掛けることで、**`960×544 / 24fps` へ高精細化＋滑らか化**できます。

> **ライセンス確認**：MiniMax H3 モデル・LoRA・エンコーダおよび `tela` ランタイムは本リポジトリに同梱していません。利用条件については当方で解釈を行わないため、必ず各公式配布元（[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) / [sfumato-ai/tela](https://github.com/sfumato-ai/tela) / [ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela) / [Qwen](https://huggingface.co/Qwen)）を直接ご確認ください。

### Step 1. パス定義・プロンプト書き出し・MAGI-2 6-step ドラフト生成（Warm セッション再現）
```powershell
$TelaExe  = ".\tela\tela.exe"          # ご自身の tela 0.6.1 実行ファイルパスに置換
$H3Models = ".\h3_models"              # MiniMax H3 モデル配置ディレクトリに置換
$OutDir   = ".\outputs"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# 隔離キャッシュ（既存のユーザー既定 TELA_CACHE を汚さない場合）
$env:TELA_CACHE = (Join-Path (Resolve-Path $OutDir).Path "tela_cache")

# prompts/benchmark_prompts.json から正確な FEM プロンプトを UTF-8 で書き出し
$PromptFile = Join-Path $OutDir "prompt_jumprope_side_fem_jp.txt"
& $Python -c "import json, pathlib; p=json.loads(pathlib.Path('prompts/benchmark_prompts.json').read_text(encoding='utf-8'))['presets']['jumprope_side_fem_jp']['prompt']; pathlib.Path(r'$PromptFile').write_text(p, encoding='utf-8')"

# MAGI-2 6-step ドラフト生成（--warmup で Stage 3A のウォーム WeightSession 再利用を再現；単発 Cold 計測時は --warmup を外す）
& $Python .\scripts\run_benchmark.py `
  --wrapper-dir $Wrapper --models-dir $Models `
  --text-encoder (Join-Path $Models "Qwen3.5-27B-Q4_K_M.gguf") `
  --out-dir $OutDir --preset jumprope_side_fem_jp --mode 480p --steps 6 --solver euler `
  --win-io v5 --cross-layer-batches 28 --attn-overlap 56 --min-free-gib 2.0 --preload-gguf `
  --sidecar-dir $Sidecar --verified-sidecar `
  --ram-gib 32 --vram-gib 5.25 --experts 32 --chunk 1024 --tile-size 512 --warmup

# 直近に生成された 6-step MP4 / WAV を取得
$F2Mp4 = (Get-ChildItem $OutDir -Filter "magi2_jumprope_side_fem_jp_*_6st_*.mp4" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$F2Wav = [System.IO.Path]::ChangeExtension($F2Mp4, ".wav")
```

### Step 2. FFmpeg で `960×544 / 24fps / 124f` キャンバス動画へリサンプル（32 倍数・H3 時間グリッド `17k+5` 準拠）
```powershell
$F2Canvas = Join-Path $OutDir "f2_960x544_24fps_124f.mp4"
ffmpeg -y -i $F2Mp4 -an `
  -vf "scale=960:544:flags=lanczos,fps=24" -frames:v 124 `
  -c:v libx264 -preset fast -crf 14 -pix_fmt yuv420p $F2Canvas
```

### Step 3. MiniMax H3 経路A（Canvas V2V、`--denoise 0.58`、`--audio none`）→ MAGI-2 原音 Mux
```powershell
# ※ PowerShell では @ がスプラッティング構文になるため '@...' を必ずクォートすること！
# ※ Tela の --denoise 0.58 は開始シグマ値（12/3 シフトの罠を避け、Pika 6-step LCM の終盤 3 区間のみ再生成）
$PromptArg = "@$PromptFile"
$H3VideoOnly = Join-Path $OutDir "h3_video_only.mp4"
$H3Final     = Join-Path $OutDir "h3_final_544p_24fps.mp4"

& $TelaExe render --models $H3Models --offline `
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors `
  --text-encoder qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors `
  --video-vae minimax_h3_video_vae_fp16.safetensors `
  --video-vae-decode minimax_h3_video_vae_int8_convrot.safetensors `
  --audio-vae minimax_h3_audio_vae_fp32.safetensors `
  --quant dit=int8 --quant text=nvfp4 --quant vae-video-enc=fp16 --quant vae-video-dec=int8 `
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold `
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 `
  --shift 12/3 --cfg 1.0 --spark on `
  --size 960x544 --frames 124 --seed 42 --vram-budget 14gb `
  --preview off --metadata none --prompt $PromptArg `
  --canvas $F2Canvas --denoise 0.58 --diff-diffusion auto --audio none `
  -o $H3VideoOnly

# MAGI-2 ネイティブ 44.1 kHz WAV を無劣化コピー映像へ Mux
ffmpeg -y -i $H3VideoOnly -i $F2Wav `
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -ar 44100 -t 5.167 `
  -movflags +faststart -map_metadata -1 $H3Final
```
> **注記（H3 プロンプトキャッシュ条件）**：Stage 3B で計測した `H3` 単体 `1分04秒`（`F2` とのステージ合算 `7分44秒`、別工程の FFmpeg リサンプル・Mux 約 1–2 秒は除外）は、先に同一プロンプトで `H1`（`--audio generate`・`--canvas` なし）を実行して `$env:TELA_CACHE` に H3 プロンプト埋め込みがキャッシュ済み（`prompt=hit`, `prompt_ms=7.9 ms`）だった状態の実測です。H3 を初回未キャッシュで実行する場合はテキスト処理分（Warm OS 約 `+22秒`〜Cold OS 約 `+78.4秒` → 推定合算 `~8m06s`〜`~9m02s`）が加算されます。
