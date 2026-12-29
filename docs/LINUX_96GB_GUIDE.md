# Linux 96GB GPU（RTX PRO 6000 クラス）再現ガイド

482B パラメータの `MAGI-2-INT4-ConvRot`（244.85 GB / 228.04 GiB）を、**Linux + 96GB GPU（`sm_120`）+ 180 GB+ ホスト RAM** 上で RAM＋VRAM キャッシュにほぼ全常駐（実測 `227.0 GiB`、Step 3〜16 読込中央値 **`0.000 GB/step`**）させ、25fps ネイティブ 5.20 秒動画を **`12m11s → 9m30s（非近似）→ 8m04s（Sage2++）→ 6m06s（12-step Damped AB2）`** まで高速化する再現手順です。

---

## 1. 動作確認済み環境

| コンポーネント | 検証バージョン |
|---|---|
| GPU | NVIDIA RTX PRO 6000 (96GB GDDR7, `sm_120`, 25fps 時平均 510–529 W) |
| Host RAM / Storage | 約 150 GiB RSS 使用（180 GB+ 推奨）/ NVMe ストレージ（350 GB+ 空き推奨） |
| OS / Driver | Ubuntu 24.04 Linux / NVIDIA Driver `580.196.07` |
| Python / PyTorch | Python 3.12 / `torch==2.11.0+cu130` / CUDA `13.0` / cuDNN `9.19.0` / Triton `3.6.0` |
| Wrapper Commit | `mesmerlord/ComfyUI-MAGI2Wrapper` @ `d175746d8b1dec6df2771ec699d4556c76f9d61e` |
| System Tools | `ffmpeg` + `ffprobe` (`libx264`, `aac`, `drawtext`) |

> **注意**：低消費電力枠（例：300W クラス）の 96GB GPU では平均クロックが下がるため、本ベンチマーク（510–529 W 実測）より生成時間が延びます。

---

## 2. セットアップ手順

### Step 1. 仮想環境・PyTorch・ラッパー（固定リビジョン）の導入
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-linux.txt

git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper
git -C ComfyUI-MAGI2Wrapper checkout --detach d175746d8b1dec6df2771ec699d4556c76f9d61e
```

### Step 2. モデルダウンロード（約 301.5 GB）
```bash
python ComfyUI-MAGI2Wrapper/download.py \
  --format int4 --text-encoder bf16 \
  --models-dir ./magi2_models
```
*(初回 `--dry-run` で容量を確認してから実行するのを推奨します)*

### Step 3. （任意）SageAttention 2++ の `sm_120` ソースビルド
16-step `9m30s → 8m04s`、12-step `6m06s` を使う場合のみ導入します（CUDA Toolkit 13.0 / `nvcc` / `g++` が必要）。
```bash
git clone https://github.com/thu-ml/SageAttention /tmp/SageAttention
cd /tmp/SageAttention
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8 pip install --no-build-isolation --no-deps .

# 重要：ソースディレクトリ (/tmp/SageAttention) を離れた場所でインポート確認すること！
# ソースディレクトリ直下で import すると未コンパイルのローカルパッケージが site-packages を隠して ImportError になります。
cd /tmp && python -c "import sageattention; from sageattention.core import sageattn_qk_int8_pv_fp8_cuda; print('SAGE2PP_OK')"
```
> `magi2_pro6000_opt.py` は初回 Attention 実行時に、MAGI-2 の attention sinks に必要な自然対数 LSE（`return_lse=True`）を PyTorch cuDNN SDPA と自動照合します（実測 `lse_mode=direct_ln`, `lse_mean_err=0.00021`, `out_cosine=0.999273`）。誤差閾値を超えると即座に停止します。

---

## 3. 再現実行コマンド

> **Cold vs Warm の注意**：1 回目の実行は NVMe から約 227 GiB の重みをキャッシュへ読み込むため Step 1 に約 93 秒かかります（Cold）。`--warmup` または `--repeat 2` を付けると、同一 `WeightSession` 上の **Warm 時間**（25fps `9m30s / 8m04s / 6m06s`、480p `4m14s / 3m56s / 3m01s`）を再現できます。

```bash
# まず事前チェック（モデル・ラッパー・ffmpeg 検証）
python scripts/run_benchmark.py \
  --wrapper-dir ./ComfyUI-MAGI2Wrapper \
  --models-dir ./magi2_models \
  --preset taiko --mode 25fps --steps 16 --solver euler \
  --pro-opt --preflight

# P2: 12行非近似計算パック（25fps 16-step Warm ~9m30s）
python scripts/run_benchmark.py \
  --wrapper-dir ./ComfyUI-MAGI2Wrapper \
  --models-dir ./magi2_models \
  --preset taiko --mode 25fps --steps 16 --solver euler \
  --pro-opt --warmup --ram-gib 146 --vram-gib 82 --experts 128 --chunk 4096

# P3: + SageAttention 2++（25fps 16-step Warm ~8m04s）
python scripts/run_benchmark.py \
  --wrapper-dir ./ComfyUI-MAGI2Wrapper \
  --models-dir ./magi2_models \
  --preset taiko --mode 25fps --steps 16 --solver euler \
  --pro-opt --sageattn --warmup --ram-gib 146 --vram-gib 82 --experts 128 --chunk 4096

# P4-AB2: + 12-step Damped AB2（25fps Warm ~6m06s / 480p Warm ~3m01s）
python scripts/run_benchmark.py \
  --wrapper-dir ./ComfyUI-MAGI2Wrapper \
  --models-dir ./magi2_models \
  --preset jumprope_jp --mode 25fps --steps 12 --solver ab2 \
  --pro-opt --sageattn --warmup --ram-gib 146 --vram-gib 82 --experts 128 --chunk 4096
```

## 4. ComfyUI GUI サーバー内で使う場合（参考）
`scripts/run_benchmark.py` はヘッドレス CLI 実行用ですが、ComfyUI 起動スクリプト内で `magi2_pro6000_opt.install(...)` を 1 回呼べば通常ワークフローにも適用できます（必ず `--cache-classic` を併用し、ノード側で `keep_cache=True` を維持してください）。
