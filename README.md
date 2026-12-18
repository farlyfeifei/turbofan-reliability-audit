<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</h1>
<p align="center"><em>Reliability Auditing Agent for Turbofan Engine Failure Prediction Models Under Missing Sensor Data</em></p>
<p align="center"><strong>北京航空航天大学 中法航空学院</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 下载终版论文 PDF（11 页双栏精排）</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 在线预览 PDF</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 下载 Word 终版稿件 (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 查看 LaTeX 源码 (Overleaf XeLaTeX)</a>
</p>

---

## 🎯 一图看懂：这篇论文解决什么问题？

地面维修场景中的涡扇发动机故障预警模型一旦通过工程冻结上线，其模型权重、特征流水线与告警阈值（`0.35`，预测窗口 `20` 个循环）均不可随意改动。当某路传感器因退化或通信中断而缺失时，原本会触发的失效告警可能消失——其中真正对应窗口内失效的样本即**新增漏报**。

本文不修补传感器、不重训模型，而是研究：**在严格冻结预测器、全局真实结局复核预算受限（预登记 `B = 10`）的约束下，审计智能体如何规划复核次序并构造严格设计层统计检验（最坏情况第一类错误率 `α ≤ 0.05`、零标签泄漏），在零危险误判的前提下最大化正确判定场景数？**

---

## ⚙️ 核心算法逻辑（四步闭环）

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

1. **公开边界白嫖排雷（0 名额 → 14/18）**：直接统计每个缺失场景下“消失的告警总数”，未超过红线（FD002 上限 5、FD004 上限 4）的场景必然不超限，0 成本直接锁定 **14/18**。
2. **共享锚点一石多鸟（2 名额 → 16/18）**：优先复核跨场景共享的关键发动机，一口气解决 2 个中等难例，把剩余 **8 个名额**集中留给最难的两项场景（`FD002/drop_s11` 与 `FD004/drop_s11`）。
3. **截断概率比例不放回抽样（截断 PPS）**：仅利用公开完整预测概率 `prob_full` 赋权，并对高概率端做截断平滑，避免极端单点顶破 `α ≤ 0.05` 红线。
4. **序贯早停 + 定向余量转移（A1 主推）**：先查 FD002（最多 4 台），一旦提前达标（`m=3, f=3`）或注定无效（`m=2, f=0`）立刻早停，将省下的 1–2 个名额定向转移给 FD004 升级至 `n=5` 温和设计，并经公开网格联合优化三支路权重。

---

## 📊 核心结果总览与可视化解读

| 证据层级 | 代表策略 | 锁定主盘 (`B=10`) | 精确设计层 `P(18)` | 500 种子实测 | 核心定位 |
|---|---|---:|---:|---:|---|
| 保守上下界（确定性） | `conservative_no_review` | 14/18（0 危险） | — | — | 无复核基线 |
| 保守上下界（确定性） | `shared_hard_priority` | **17/18**（0 危险） | — | — | `B=10` 确定性天花板 |
| 严格统计保证（`α ≤ 0.05`） | V1 静态 SRS | 17/18（0 危险） | 60.99% | — | 等概率随机起点 |
| 严格统计保证（`α ≤ 0.05`） | Q4 静态截断 PPS | 18/18（0 危险） | 77.23% | — | 单阶段静态最优 |
| 严格统计保证（`α ≤ 0.05`） | 14B S1 序贯早停转移 | 18/18（0 危险） | 80.26% | 80.4%（0 危险） | 先 FD002 后 FD004 |
| 严格统计保证（`α ≤ 0.05`） | **16A A1 联合权重（主推）** | **18/18（0 危险，0 误报）** | **80.49%** | **81.8%（0 危险）** | `B=10` 综合最优 |
| 严格统计保证（`α ≤ 0.05`） | 16A A2 联合+逆权富集 | 17/18（1 证据不足） | 80.54% | 78.6%（0 危险） | 设计层理论近似上界 |
| 模型辅助（降级对照） | PPI 失准压力测试 | 失准下误报达 12.63% | — | — | 仅作退化对照，不混入主线 |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**图 1：冻结预测器可靠性审计架构与序贯复核协议。** 直观展示从公开边界筛选（14/18）→ 共享锚点（16/18）→ 序贯早停与余量转移 → 精确最坏情况 `α ≤ 0.05` 检验的完整闭环。

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**图 2：主盘 `B=10` 下策略演进与序贯反例机理对比。** 从 V1（60.99%）一路推升至 Q4（77.23%）、S1（80.26%）与 A1（80.49%），同时用红色斜纹柱清晰反证了逆向序贯（73.31%）、3+3+2 双边序贯（74.36%）与 Region-C（66.45%）为何劣于“先 FD002 后 FD004”。

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**图 3：精确设计层正确数分布与 FD004 单库功效抬升机理。** 当 FD002 早停释放余量后，FD004 获得 `n≥5` 的概率质量达 59.75%，单库功效由 Q4 的 88.04% 跃升至 A1 的 94.09%。

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**图 4：`B = 8..14` 严格 `α ≤ 0.05` 预算相变曲线（敏感性分析，未改主盘）。** 紧预算区（`B∈{9,10,11}`）序贯早停显著占优；宽预算区（`B≥12`）静态 PPS 反超，**首次跨过 90% 工程门槛最少需静态 PPS `B=13`（90.85%）或静态 SRS `B=14`（90.90%）**。

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**图 5：500 随机种子稳健性与模型辅助 PPI 失准压力测试对照。** 左侧验证 A1 在 500 种子下达 81.8% 且 0 危险；右侧揭示未校准模型辅助方法在反向失准下误报率飙升至 12.63%、欠覆盖达 24.05%，而保证类主线始终严守 `≤ 5%` 红线。

---

## 📈 `B = 8..14` 预算相变速查表（不修改锁定主盘）

| 总预算 `B` | 静态 SRS (`α≤0.05`) | 静态截断 PPS (`α≤0.05`) | 序贯早停 `n_max≤4` | 工程结论 |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | 极紧预算 |
| 9 | 35.75% | 59.81% | **70.74%** | 序贯领先 +10.9pp |
| **10（锁定主盘）** | 60.99% | 77.23% | **80.48%** | 序贯占优，逼近 ~80.5% 平台 |
| 11 | 76.73% | 82.12% | **82.90%** | 序贯仍占优 |
| 12 | 71.11% | **85.44%** | 84.01% | FD002 解锁 `n=6,f≥4`，静态反超 |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **静态 PPS 首次跨越 90% 门槛** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **静态 SRS 首次跨越 90% 门槛** |

---

## 🛡️ 四项强制披露与合规声明

1. **公开复现非原原型**：实验基于公开 NASA C-MAPSS (`FD002`/`FD004`) 与自建冻结 `HistGradientBoostingClassifier` 构建，非原始闭源原型。
2. **第 1 周告警变化数差异如实披露**：复现平台为 `FD002=7, FD004=3`，与早期说明文档样例（`FD002=2, FD004=5`）存在差异，全程如实报告、绝不凑数。
3. **预登记假设**：`B = 10` 与 `L_rate = 0.02`（上限 `FD002=5, FD004=4`）为本文预登记实验假设；`bench/config/locked.json` SHA-256 全程锁定为 `e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab`。
4. **三层口径严格分列**：保守上下界（17/18）、严格统计保证（最坏 `α ≤ 0.05`，A1 80.49%）、模型辅助（失准降级对照）绝不混谈。

---

## 🗂️ 仓库目录与一键复现

- `paper/latex/`：中文核心期刊双栏 LaTeX 源码（`main.tex`、`references.bib`、5 张 300 DPI 标准简体中文图与终版 PDF）；上传 Overleaf 切换编译器为 **XeLaTeX** 即可一键编译。
- `paper/draft/`：汇总终版 Markdown / Word 稿件及自动核验脚本。
- `bench/`：第 1–16 轮完整评测平台、预登记文件、精确 Type I 校验、合规脚本与全部原始结果 JSON。

```bash
# 1. 运行本地平台合规与锁定哈希自检
python3 bench/selfcheck/run_selfcheck.py

# 2. 运行 LaTeX 与 PDF 全量 96 项真值交叉核验
python3 paper/latex/_claim_check_latex.py
```

