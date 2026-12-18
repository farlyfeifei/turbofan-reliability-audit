<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Reliability Auditing Agent for Turbofan Engine Failure Prediction Models Under Missing Sensor Data</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>Sino-French Engineer School / School of General Engineering, Beihang University</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 Download Final Paper PDF (11-page Two-Column)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 Preview PDF on GitHub</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 Download Consolidated Word Draft (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 View LaTeX Source (Overleaf XeLaTeX Ready)</a>
</p>

---

## 🎯 Overview: What Problem Does This Paper Solve?

Deployed turbofan failure-prediction models in ground maintenance are strictly frozen after certification (fixed weights, feature pipeline, alarm threshold `0.35`, prediction horizon `20` cycles). When a sensor channel drops out, previously triggered failure alarms may vanish—if those units actually fail within the horizon, they become **new missed alarms**.

Instead of imputing missing sensors or retraining the model, we ask: **Under a frozen predictor and a tight global ground-truth inspection budget (`B = 10` pre-registered), how can an auditing agent schedule inspections and design exact design-based tests (worst-case Type I error `α ≤ 0.05`, zero label leakage) to maximize correctly decided scenarios with zero dangerous misjudgments?**

---

## ⚙️ Four-Step Auditing Pipeline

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

1. **Public Conservative Bounds (0 reveals → 14/18)**: Scenarios whose total vanished alarms already fall below the cap (FD002 ≤ 5, FD004 ≤ 4) are proven non-exceeding at zero inspection cost.
2. **Shared-Anchor Resolution (2 reveals → 16/18)**: Inspecting two high-leverage units shared across dropout scenarios resolves two medium-hard cases, preserving **8 reveals** for the two hardest scenarios (`FD002/drop_s11` and `FD004/drop_s11`).
3. **Truncated PPS Without Replacement**: Sample units using only public full-sensor risk probabilities `prob_full` with upper truncation, maximizing power while preventing single high-weight units from breaking the worst-case `α ≤ 0.05` boundary.
4. **Sequential Early Stopping & Slack Transfer (Recommended A1)**: Audit FD002 first (`n ≤ 4`), stop early on efficacy (`m=3, f=3`) or futility (`m=2, f=0`), and transfer saved reveals to upgrade FD004 to `n = 5` mild truncated PPS with jointly optimized branch weights.

---

## 📊 Main Results & Visual Walkthrough

| Evidentiary Tier | Method | Locked Seed (`B=10`) | Exact Design `P(18)` | 500-Seed Check | Role |
|---|---|---:|---:|---:|---|
| Conservative Bounds (Deterministic) | `conservative_no_review` | 14/18 (0 dangerous) | — | — | Zero-reveal baseline |
| Conservative Bounds (Deterministic) | `shared_hard_priority` | **17/18** (0 dangerous) | — | — | Proven deterministic ceiling at `B=10` |
| Exact Guarantee (`α ≤ 0.05`) | V1 Static SRS | 17/18 (0 dangerous) | 60.99% | — | Equal-probability baseline |
| Exact Guarantee (`α ≤ 0.05`) | Q4 Truncated PPS | 18/18 (0 dangerous) | 77.23% | — | Best single-stage static design |
| Exact Guarantee (`α ≤ 0.05`) | 14B S1 Sequential Transfer | 18/18 (0 dangerous) | 80.26% | 80.4% (0 dangerous) | FD002 first → FD004 `n=5` mild |
| Exact Guarantee (`α ≤ 0.05`) | **16A A1 Joint-Opt (Recommended)** | **18/18 (0 dangerous, 0 false-over)** | **80.49%** | **81.8% (0 dangerous)** | Overall best at `B=10` |
| Exact Guarantee (`α ≤ 0.05`) | 16A A2 Joint + Inv-Weight Enrich | 17/18 (1 insufficient) | 80.54% | 78.6% (0 dangerous) | Practical `B=10` plateau (~80.5%) |
| Model-Assisted (Degraded Control) | PPI Miscalibration Stress Test | False-over up to 12.63% | — | — | Explicitly separated from guaranteed line |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**Figure 1: Frozen-Model Reliability Auditing Architecture & Sequential Protocol.** Full workflow from public bound filtering (14/18) and shared anchors (16/18) to sequential early stopping and exact worst-case `α ≤ 0.05` testing.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**Figure 2: Strategy Evolution & Sequential Counterexamples (`B=10`).** Progression from V1 (60.99%) → Q4 (77.23%) → S1 (80.26%) → A1 (80.49%), contrasted with counterexamples (reverse order 73.31%, two-sided 3+3+2 74.36%, Region-C 66.45%).

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**Figure 3: Exact Outcome Distribution & FD004 Power Lift.** Early stopping on FD002 gives FD004 `n ≥ 5` with 59.75% probability mass, lifting FD004 single-dataset power from 88.04% (Q4) to 94.09% (A1).

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**Figure 4: Budget Phase Transition (`B = 8..14`, `α ≤ 0.05`, locked benchmark unchanged).** Sequential early stopping dominates tight budgets (`B∈{9,10,11}`); **crossing 90% under strict `α ≤ 0.05` requires `B = 13` for static truncated PPS (90.85%) and `B = 14` for static SRS (90.90%)**.

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**Figure 5: 500-Seed Robustness & Model-Assisted Miscalibration Stress Test.** Left: A1 achieves 81.8% with 0 dangerous misjudgments across 500 seeds. Right: uncalibrated model-assisted PPI suffers up to 12.63% false-over-alarm and 24.05% under-coverage under reverse miscalibration.

---

## 📈 Budget Phase Transition Table (`B = 8..14`, Post-Hoc Sensitivity)

| Total Budget `B` | Static SRS (`α≤0.05`) | Static Truncated PPS (`α≤0.05`) | Sequential (`n_max≤4`) | Takeaway |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | Ultra-tight budget |
| 9 | 35.75% | 59.81% | **70.74%** | Sequential +10.9pp |
| **10 (Locked)** | 60.99% | 77.23% | **80.48%** | Sequential dominates; ~80.5% plateau |
| 11 | 76.73% | 82.12% | **82.90%** | Sequential still leads |
| 12 | 71.11% | **85.44%** | 84.01% | Static PPS overtakes (`n2=6, f≥4`) |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **First to cross 90% (Static PPS)** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **Static SRS crosses 90%** |

---

## 🛡️ Mandatory Disclosures & Integrity Verification

1. **Public Reconstruction**: Built on public NASA C-MAPSS (`FD002`/`FD004`) with a self-trained frozen `HistGradientBoostingClassifier`, not an external proprietary prototype.
2. **Transparent Baseline Difference**: Reconstructed week-1 alarm-change counts (`FD002=7, FD004=3`) differ from the original plan example (`FD002=2, FD004=5`) and are reported verbatim without adjustment.
3. **Pre-Registered Hypotheses**: `B = 10` and `L_rate = 0.02` (caps `FD002=5, FD004=4`) are pre-registered experimental settings; `bench/config/locked.json` SHA-256 remains `e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab`.
4. **Strict Three-Tier Separation**: Conservative bounds (17/18), exact design-based guarantees (`α ≤ 0.05`, A1 80.49%), and model-assisted controls are strictly separated.

---

## 🗂️ Repository Layout & Reproducibility

- `paper/latex/`: Two-column LaTeX source (`main.tex`, `references.bib`, 5 figures at 300 DPI, final PDF). Upload to Overleaf and set Compiler to **XeLaTeX**.
- `paper/draft/`: Consolidated Markdown/Word manuscript and automated claim checks.
- `bench/`: Complete Rounds 1–16 benchmark, preregistrations, exact Type I verifiers, compliance checks, and raw JSON results.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

