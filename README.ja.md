<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <b>日本語</b> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">センサデータ欠損下におけるターボファンエンジン故障予測モデルの信頼性監査エージェント</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>北京航空航天大学 中仏航空学院</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 最終論文 PDF をダウンロード（11頁・2段組）</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 GitHub で PDF をプレビュー</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 Word 統合原稿をダウンロード (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 LaTeX ソース（Overleaf XeLaTeX 対応）</a>
</p>

---

## 🎯 概要：本論文は何を解決するのか？

地上整備で運用されるターボファンエンジン故障予測モデルは、認証後に重み・特徴量・警報閾値（`0.35`、予測ホライズン `20` サイクル）が**完全に凍結**されています。一部センサが欠損すると、従来発報されていた警報が消失し、重大な**新規見逃し（missed alarms）**が生じる恐れがあります。

本論文では、センサ補完や再学習を行わず、**厳密に凍結された予測器と極めて限られた実機確認予算（事前登録 `B = 10`）の下で、最悪ケース第1種過誤 `α ≤ 0.05`・ラベルリーク零・危険誤判定零を守りつつ、正しく判定できる欠損シナリオ数を最大化する監査エージェント**を構築します。

---

## ⚙️ アルゴリズムの4ステップ構成

```mermaid
flowchart LR
    A["Frozen Predictor<br/>(threshold=0.35, H=20)"] --> B["18 Single-Sensor<br/>Dropout Scenarios"]
    B --> C["Step 1: Public Bounds<br/>14/18 Decided (0 Reveals)"]
    C --> D["Step 2: Shared Anchors<br/>16/18 Decided (2 Reveals)"]
    D --> E["Step 3: Truncated PPS<br/>FD002 first (n <= 4)"]
    E -->|"Early Stop (m=2 or 3)"| F["Step 4: Transfer Slack<br/>FD004 n=5 Mild (94.09% power)"]
    E -->|"Full n=4"| G["FD004 n=4 Joint-Opt<br/>(90.51% power)"]
    F --> H["Exact Worst-Case Test<br/>alpha <= 0.05 | 0 Dangerous"]
    G --> H
```

1. **公開保守境界による即時判定（0枠 → 14/18）**：消失警報の総数が上限（FD002 ≤ 5、FD004 ≤ 4）未満のシナリオはコスト0で適合確定。
2. **共有アンカーの優先確認（2枠 → 16/18）**：複数シナリオに跨る重要エンジン2機を先に確認し、残る**8枠**を最難関2シナリオ（`FD002/drop_s11`, `FD004/drop_s11`）へ集中投入。
3. **上限打ち切り PPS 非復元抽出**：公開情報 `prob_full` のみで重み付けし、上限カットにより最悪ケース `α ≤ 0.05` の破綻を防止。
4. **逐次早期停止と余剰予算の移転（推奨手法 A1）**：FD002 を先に検査（最大4機）し、早期有効（`m=3, f=3`）または無益（`m=2, f=0`）で即時停止。浮いた枠を FD004 の `n=5` 設計へ移転し、3分岐の重みを結合最適化。

---

## 📊 主な実験結果と可視化ガイド

| 証拠階層 | 手法 | 固定シード (`B=10`) | 厳密設計 `P(18)` | 500シード検証 | 位置づけ |
|---|---|---:|---:|---:|---|
| 保守境界（決定的） | `shared_hard_priority` | **17/18**（危険0） | — | — | `B=10` の決定的上限 |
| 厳密統計保証 (`α ≤ 0.05`) | V1 静的 SRS | 17/18（危険0） | 60.99% | — | 等確率ベースライン |
| 厳密統計保証 (`α ≤ 0.05`) | Q4 打ち切り PPS | 18/18（危険0） | 77.23% | — | 単一段階の静的最適 |
| 厳密統計保証 (`α ≤ 0.05`) | 14B S1 逐次移転 | 18/18（危険0） | 80.26% | 80.4%（危険0） | FD002 先行 → FD004 `n=5` |
| 厳密統計保証 (`α ≤ 0.05`) | **16A A1 結合最適化（推奨）** | **18/18（危険0・誤報0）** | **80.49%** | **81.8%（危険0）** | `B=10` 総合最良 |
| 厳密統計保証 (`α ≤ 0.05`) | 16A A2 逆重み強化 | 17/18（1件不足） | 80.54% | 78.6%（危険0） | 実用上の到達プラトー (~80.5%) |
| モデル補助（対照） | PPI 誤較正テスト | 誤報最大 12.63% | — | — | 保証主線から厳密分離 |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**図1：** 凍結モデル信頼性監査アーキテクチャと厳密 `α ≤ 0.05` 逐次確認プロトコル。

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**図2：** 主実験 `B=10` における V1 (60.99%) → A1 (80.49%) の進化と逆順・双方向逐次の反例比較。

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**図3：** 厳密設計下の正答数分布 (`16/17/18`) と FD004 単体検出力の向上 (`88.04% → 94.09%`)。

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**図4：** `B = 8..14` 厳密 `α ≤ 0.05` 予算相転移曲線。**90% 突破には静的 PPS で `B = 13`（90.85%）、静的 SRS で `B = 14`（90.90%）**が最小予算となる。

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**図5：** 500 乱数シード頑健性（A1 = 81.8%、危険0）および未較正モデル補助 PPI のストレス比較。

---

## 📈 予算相転移早見表 (`B = 8..14`)

| 総予算 `B` | 静的 SRS | 静的打ち切り PPS | 逐次 (`n_max≤4`) | 工学知見 |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | 極小予算 |
| 9 | 35.75% | 59.81% | **70.74%** | 逐次が +10.9pp 優位 |
| **10（主設定）** | 60.99% | 77.23% | **80.48%** | 逐次優位・~80.5% プラトー |
| 11 | 76.73% | 82.12% | **82.90%** | 逐次優位継続 |
| 12 | 71.11% | **85.44%** | 84.01% | 静的 PPS が逆転 |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **静的 PPS が初 90% 突破** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **静的 SRS も 90% 突破** |

---

## 🛡️ 必須開示事項と再現性保証

1. **公開データ再構築**：NASA C-MAPSS (`FD002`/`FD004`) と独自凍結 `HistGradientBoostingClassifier` に基づく公開再現ベンチマーク。
2. **第1週警報変化数の差異開示**：再構築環境（`FD002=7, FD004=3`）と初期文書例（`2, 5`）の差異を改変せず明示。
3. **事前登録仮定**：`B = 10`・`L_rate = 0.02`、`bench/config/locked.json` の SHA-256（`e46580aa...2dab`）は全実験で不変。
4. **3階層厳密分離**：保守境界・厳密統計保証（`α ≤ 0.05`）・モデル補助対照を明確に分離。

---

## 🗂️ ディレクトリ構成と検証コマンド

- `paper/latex/`：LaTeX ソース（Overleaf **XeLaTeX**）、300 DPI 図5枚、最終 PDF。
- `paper/draft/`：統合 Markdown / Word 原稿。
- `bench/`：第1〜16ラウンド全ベンチマーク・検証スクリプト・生 JSON。

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

