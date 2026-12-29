# SNS（X Premium）投稿案＆比較動画パッケージガイド

> **公開前チェックルール**：
> - GPU 名と実測値のみ記載し、インフラ種別・クラウド名・ローカルパス・個人識別子は一切書かない。
> - `MAGI-2` のライセンス条件は本文で独自解釈せず、公式ライセンス（`https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE`）のリンクを貼って確認を促す形にする。
> - X の Web 動画アスペクト比上限（`2.39:1`）およびモバイル視認性に合わせ、比較動画は **`2×2`（AR `1.49–1.50`）** または **縦積（`848×1088`）** で書き出す。

---

## X 添付推奨 2 動画（2枚並びカード最適化・2×2 `AR 1.49–1.50`・44.1 kHz 音つき）

X では 4 枚より **2 枚横並び**の方が 1 つひとつのパネルが大きく見やすくなります。アニメ＋実写で被らず、96GB と 16GB の両輪を 2 本で完結できる組み合わせです：

1. **左（1本目・アイキャッチ＆25fps進化）**：`comparisons/cmp_02_PRO6000_25fps_whale_2x2.mp4`
   - PRO 6000 水のクジラ 25fps（`12m16s → 9m32s → 8m06s`）＋ 480p 12-step（`4m19s cold / ~3m01s warm*`）
2. **右（2本目・96GB vs 16GB 実機直接比較）**：`comparisons/cmp_05_PRO6000_vs_5070Ti_480p_jumprope_2x2.mp4`
   - RTX PRO 6000 (96GB Linux) vs 物理 RTX 5070 Ti (16GB Win11) を同一プロンプト・同一シードで直接比較（**16-step `SSIM 0.925` / 12-step AB2 `SSIM 0.920, 25.81 dB`**）

*(差し替え・リプツリー追加候補：`cmp_03` 25fps 6m06s＋2.3倍顔拡大、`cmp_07` 5070 Ti 33m→11m進化、`cmp_01` 和太鼓4段階、`cmp_06` 5070 Ti 16vs12＋顔拡大)*

---

## X Premium 投稿案（冒頭 258 加重文字＝「さらに表示」より上に全フック収容済）

```text
公式「240GB級GPU×8枚」の482B動画＋音声AI『MAGI-2』をGPU 1枚で極限高速化🔊
・RTX PRO 6000 (96GB)：25fps生出力 12分11秒→6分06秒（2.0倍・総Wh約-45%）
・物理RTX 5070 Ti (16GB/Win)：480pフル完走 11分36秒（50.8秒/step・VRAM 11.1GB）
比較動画＋再現パッチをGitHub公開👇

※ 添付動画①：RTX PRO 6000 25fps「水のクジラ」短縮比較（12分16秒→8分06秒＋480p 12-step）／添付動画②：「縄跳び」96GB PRO 6000 vs 物理16GB RTX 5070 Ti 直接比較（残りの和太鼓・2.3倍顔拡大比較等はGitHubに同梱）。
※ 比較動画は並べて見やすくするためリサイズ再エンコードしています。各単体出力はすべてフレーム補間（RIFE）・アップスケール・後付け音なしの生出力（5.20秒・44.1kHzステレオ音つき・MAGI-2-INT4-ConvRot使用）です。

■ ① RTX PRO 6000（96GB・Linux）の段階別実測（896×512 / ネイティブ25fps / Warm）
・最適化前（素 `185fb57` 16-step）：12分11秒〜12分16秒（96.0 Wh）
・上流 `d175746`＋227 GiB 常駐（P1・16-step）：10分11秒（1.20倍 / 88.6 Wh）
・＋12行 非近似計算パック（P2・16-step）：9分30秒〜9分32秒（P1比1.07倍・累計1.28倍 / 83.4 Wh）
・＋SageAttention 2++（P3・近似Attention・16-step）：8分02秒〜8分06秒（1.51倍 / 68.5–69.0 Wh / 和太鼓は素比 SSIM 0.930、クジラはP2比 SSIM 0.870 ※同一構成再実行でもCUDA非決定性でSSIM 0.898）
・＋12-step Damped AB2（最終stepのみ1次Euler維持）：6分06秒（DiT 5分47秒 / 同題材16-step比1.32倍・素の和太鼓/クジラ比2.00倍 / 51.5 Wh※テキスト処理16秒別）
※ 平均電力は473W→529Wへ上がりましたが、時間短縮で1本あたりの総消費電力量（Wh）は約45%減。
※ 480p（12.5fps）も 5分34秒 → 12-step AB2 で 3分01秒（1.84倍）まで短縮。

■ ② 物理 RTX 5070 Ti（16GB・Windows 11実機）の全段階実測（848×480 / 12.5fps）
64GB RAM・PCIe Gen4 ×4・モデル計 262.6 GB（Q4_K_Mテキスト）の実機でフル完走：
・初期ポータブル（Python 3.13のPython.h欠落でTriton無言フォールバック＋mmap）：Step 1 = 306.49秒
・Triton復旧後の素 `d24a32a`（Step 2）：220.13秒/step
・Phase 2（Win32直接I/O・主SSD単体）：フル16-step完走 33分29秒（中央値 116.58秒/step）
・Phase 3（第2 SSDの25% Zstd無劣化並列＋580 MiB FP32常駐＋ConvRot融合）：フル16-step完走 22分02秒（71.45秒/step / VRAM 10.93 GiB）
・Phase 4 Arm G3（v4直接I/O＋PCIe Attention-Overlap＋vram_cache=5.25 GiBウォーム常駐）：
　- 16-step 非近似フル完走：16分31秒 Cold（Warm換算 15分03秒 / DiT 15分03秒 / 50.84秒/step / 50.1 Wh / VRAM 11.13 GiB）
　- 12-step Damped AB2 フル完走：11分36秒 Warm（DiT 10分16秒 / Cold換算 13分04秒 / 37.2 Wh / VRAM 11.10 GiB）
　- 水のクジラ 12-step AB2 フル完走：10分42秒 Warm（Warmテキスト込 / Coldテキスト込 11分35秒 / 36.8 Wh）
※ 素 `d24a32a` Step 2 比 4.33–4.38倍（Step 1同士比 2.21–2.24倍）、定常GPU使用率 97.9–98.1%、OOM 0、ウォーム36ステップ中ページング 0.000（初回Coldキャッシュ充填時のみ一時529.6 pages/s）。
※ 96GB PRO 6000（BF16テキスト）と物理16GB 5070 Ti（Q4_K_Mテキスト）の同題材比較で SSIM 0.925（16-step）／0.920・25.81 dB（12-step AB2）を達成（水のクジラは飛沫差で0.760）。

■ 試して分かった「効かなかったこと・注意点・未検証」
・MoEエキスパート剪定は不成立（Videoトークンは毎層中央値 4,029/4,096＝98.4% が稼働）
・5070 Ti 480pでは BM=128 Grouped GEMM は逆効果（0.81–0.93倍）で不採用
・12-step AB2 vs 素の12-step Euler：25fpsではAB2が僅差勝ち（0.904 vs 0.902・目視も鮮明）だが、480pでは両GPUともEulerが画素PSNR勝ち（PRO: 0.890 vs 0.884 / 5070 Ti: 0.889 vs 0.882）・目視拡大ではAB2がやや鮮明。最終stepは1次Euler維持（lower_order_final=True）が必須
・和太鼓25fps（素）の音同期実測：1打目はほぼ0ms、4秒目の2打目は約+0.2秒（約5フレーム）の音遅れあり
・未検証：物理5070 Tiでの25fpsフル完走、PCIe ×16上限、Windows向けSageAttention 2++ビルド、R2V比較、複数シード統計

※ MAGI-2 のモデル重み・生成物の利用条件（商用利用や生成物の扱い等）は、公式ライセンス（MAGI Model Community License v1.0）をご確認ください：
https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE

再現パッチ・手順書・全実測データ（GitHub）：
https://github.com/hibalos/magi2-single-gpu-bench
```

---

## `v1.1.0` 続報ポスト案（物理 RTX 5070 Ti 16GB：10-step `p=1.25` 9分台 ＋ MAGI-2 6st→MiniMax H3 `544p/24fps` 7分44秒）

### 添付推奨 2 動画（`2×2`, `AR=1.50`, 44.1 kHz 音つき）
1. **左（MAGI-2 単体ブレイクスルー）**：`comparisons/cmp_10_5070Ti_side_jumprope_16vs10_zoom_2x2.mp4`
   - 物理 5070 Ti で 16-step（`14m12s`）vs 10-step 再配分 `p=1.25`（`9m15s` / DiT `8m12s` / SSIM `0.9231`・`24.66 dB`）＋ 2.2 倍横顔拡大比較
2. **右（2 段階ハイブリッド）**：`comparisons/cmp_12_5070Ti_FEM_H1Solo_vs_MAGI2_vs_Hybrids_2x2.mp4`
   - MiniMax H3 単体（`2m31s`）vs MAGI-2 10-step（`9m28s`）vs 6st→H3 経路B（`8m30s`）vs **6st→H3 経路A Canvas V2V（`7m44s` H3 プロンプトキャッシュヒット時・`960×544/24fps`・MAGI-2 44.1kHz 音声・`21.9 Wh`）**

### 投稿テキスト（インパクト重視・短尺版）
```text
物理RTX 5070 Ti (16GB/Win) の 482B『MAGI-2』をさらに詰め切った🔥

① MAGI-2単体 (v4 K=48＋GGUF連続プリロード＋10-step終盤重視 p=1.25)：
　→ 16-step 14m12s → 9m15s (DiT 8m12s / 48.9s/st / 1.60x DiT)
　しかも 12-step均等より +1.01 dB 高画質 (SSIM 0.9231)
　※ v5ランタイム(別FEMプロンプト)は中央値48.3s/st(単一最小48.0s)・10-step 9m28s

② MAGI-2 6-step → MiniMax H3 (Canvas V2V) 2段階ハイブリッド：
　→ ステージ合算 7m44s (H3プロンプトキャッシュヒット時) / 21.9 Wh で
　960×544 / 24fps＋MAGI-2 44.1kHz音声！(544p Lanczos基準比 SSIM 0.960)

※ H3未キャッシュ時はテキスト処理 +22〜78s 見込み（合算 ~8m06s〜9m02s）。比較動画は並べて見やすくするためリサイズ再エンコード済。
※ 各モデル・ランタイムの利用条件は必ず公式ライセンスをご確認ください：
MAGI-2: https://github.com/SandAI-org/MAGI-2/blob/main/LICENSE
MiniMax-H3: https://huggingface.co/MiniMaxAI/MiniMax-H3
tela: https://github.com/sfumato-ai/tela

v1.1.0 パッチ・全実測JSON・比較動画12本（GitHub）：
https://github.com/hibalos/magi2-single-gpu-bench
```
