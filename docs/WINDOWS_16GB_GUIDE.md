# Windows 16GB GPU（RTX 5070 Ti クラス）再現ガイド

482B パラメータの `MAGI-2-INT4-ConvRot`（約 262.6 GB）を、**Windows 11 + 16GB VRAM GPU + 64 GiB RAM + NVMe SSD（＋任意の第 2 SSD）** で非近似（重み転送 100% バイト一致）のまま **`50.25–50.84 秒/step`**（Triton 復旧後の素 `d24a32a` Step 2 `220.13s` 比 **4.33–4.38 倍**、初期ポータブル Step 1 `306.49s` 比 Step 1 同士 **2.21–2.24 倍**）まで高速化し、**16-step 非近似を `15分03秒`（Warm）/ `16分31秒`（Cold）、12-step Damped AB2 を `11分36秒`（Warm・DiT `10分16秒`）** でフル完走させる再現手順です。

---

## 1. 動作確認済み環境・事前チェック

*(以下は本検証で確認済みの構成であり、32 GiB RAM 等の下限構成は未検証です。)*

| 項目 | 検証済み構成 | 注意点 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti 16GB (`sm_120`, PCIe Gen4 ×4) | `vram_gib=5.25`＋`attn_overlap=28` 時は NVML ピーク **`11.10–11.13 GiB`**（自動 VRAM 上限時は `12.45 GiB`、無効時は `11.04 GiB`） |
| システム RAM / ページファイル | 64 GiB（実効 61.8 GiB）＋ページファイル 24 GiB | `ram_gib=32` 運用で空き RAM 最小 **`10.3–11.1 GiB`**・ウォーム推論中ページング **`0.000`**（初回 Cold Step 1 の 32 GiB キャッシュ構築時のみ一時的に `529.6` pages/s を記録） |
| 主ストレージ | 内蔵 NVMe SSD（実測持続 `3.97 GB/s`） | モデル一式 **`262.63 GB`**＋余裕最低 `50 GB`（推奨空き `320 GB+`） |
| 第 2 ストレージ（任意・強く推奨） | 外付け USB SSD（実測 `1.02 GB/s`） | Zstd 25% サイドカー用に **`45.92 GB`**（再作成時は一時的に倍の空き推奨）。USB 切断防止のため省電力スリープ無効化を推奨 |
| ラッパー固定リビジョン | `mesmerlord/ComfyUI-MAGI2Wrapper` @ `d24a32aa1eb78e134819a9fda1929795a2cef6a9` | `git clone` 後に必ず固定コミットへ `checkout` すること |
| パッチ依存チェーン | `magi2_win_io.py` → `v2` → `v3` → `v4` | `v4` は `v1`/`v2`/`v3` を import するため、**4 ファイルを同一 `patches/` フォルダに揃えること** |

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
- **`BM=128` は 5070 Ti 480p ではオフ推奨**：PRO 6000（25fps）では有効ですが、5070 Ti 480p 形状では `0.81–0.93×` と遅くなるため `v4` では `bm128_grouped=False` を既定にしています。
