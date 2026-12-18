# 传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体

**Reliability Auditing Agent for Turbofan Engine Failure Prediction Models Under Missing Sensor Data**

本仓库包含论文《传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体》的完整可复现实验平台源码、原始实验结果、LaTeX 出版级论文源码（Overleaf XeLaTeX 开箱即用）与最终 PDF/Word 稿件。

## 仓库结构

- `bench/`：本地可复现审计评测平台（基于公开 NASA C-MAPSS `FD002`/`FD004` 与冻结 `HistGradientBoostingClassifier`，涵盖第 1–16 轮全部保守边界、单阶段截断 PPS、序贯自适应、加权富集上限、序贯联合权重优化 A1/A2、`B=8..14` 预算相变分析、合规与精确 Type I 核验脚本及原始结果 JSON）。
  - 锁定配置 `bench/config/locked.json`（SHA-256: `e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab`）全程未修改。
- `paper/latex/`：中文工程核心期刊双栏 LaTeX 源码（`main.tex`、`references.bib`、5 张 300 DPI 标准简体中文核心图 `figures/`、全自动校验脚本 `_claim_check_latex.py` 与最终编译 PDF）。
- `paper/draft/`：汇总终版 Markdown/Word 稿件及自动化构建与核验脚本。

## 核心实验结果（锁定主盘 B = 10, L_rate = 0.02）

| 结论口径 | 代表策略 | 锁盘结果 | 精确设计层 P(18) | 备注 |
|---|---|---|---|---|
| 保守上下界（确定性） | `shared_hard_priority` | 17/18（0 危险） | — | 确定性天花板 |
| 严格统计保证（α ≤ 0.05） | V1（静态 SRS） | 17/18（0 危险） | 60.99% | 基线 |
| 严格统计保证（α ≤ 0.05） | Q4（截断 PPS） | 18/18（0 危险） | 77.23% | 单阶段最优 |
| 严格统计保证（α ≤ 0.05） | S1（序贯早停与余量转移） | 18/18（0 危险） | 80.26% | 先 FD002 后 FD004 |
| 严格统计保证（α ≤ 0.05） | **A1（序贯联合权重优化，主推）** | **18/18（0 危险，0 误报）** | **80.49%** | 500 种子 81.8%，0 危险 |
| 预算相变（B=8..14，未改主盘） | 静态截断 PPS / 静态 SRS | — | 90.85% / 90.90% | 首次跨 90% 分别需 B=13 / B=14 |

## 复现与编译

- **LaTeX / Overleaf**：将 `paper/latex/` 上传至 Overleaf，在 Menu → Compiler 中选择 **XeLaTeX** 即可一键编译。
- **本地合规与数值校验**：运行 `python3 bench/selfcheck/run_selfcheck.py` 与 `python3 paper/latex/_claim_check_latex.py`。
