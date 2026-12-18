<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <b>Deutsch</b> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Zuverlässigkeits-Audit-Agent für Turbofan-Triebwerks-Ausfallprognosemodelle bei fehlenden Sensordaten</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>Chinesisch-Französische Ingenieurschule, Beihang-Universität</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 Finale Arbeit als PDF herunterladen (11 Seiten)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 PDF auf GitHub ansehen</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 Word-Manuskript herunterladen (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 LaTeX-Quellen (Overleaf XeLaTeX)</a>
</p>

---

## 🎯 Überblick: Welches Problem löst diese Arbeit?

Eingesetzte Ausfallprognosemodelle für Turbofan-Triebwerke sind nach der Zertifizierung **eingefroren** (Gewichte, Merkmale, Alarmschwelle `0.35`, Horizont `20` Zyklen). Fällt ein Sensor aus, können Warnungen verschwinden und **neue übersehene Ausfälle** verursachen.

Ohne Imputation oder Neutraining untersucht diese Arbeit, wie ein Audit-Agent unter einem strengen Prüfbudget (`B = 10` vorregistriert) und exakten statistischen Tests (`α ≤ 0.05` im Worst Case, ohne Label-Leakage) möglichst viele Szenarien mit **0 gefährlichen Fehlurteilen** korrekt entscheidet.

---

## ⚙️ Vierstufige Algorithmus-Logik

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

1. **Öffentliche konservative Schranken (0 Prüfungen → 14/18)**: Szenarien unterhalb der Obergrenze (FD002 ≤ 5, FD004 ≤ 4) werden kostenfrei zertifiziert.
2. **Gemeinsame Ankerpunkte (2 Prüfungen → 16/18)**: Zwei geteilte Triebwerke lösen zwei mittelschwere Fälle und sichern **8 Prüfungen** für `FD002/drop_s11` und `FD004/drop_s11`.
3. **Abgeschnittenes PPS ohne Zurücklegen**: Gewichtung ausschließlich über öffentliche `prob_full`-Wahrscheinlichkeiten mit oberer Kappung zum Schutz von `α ≤ 0.05`.
4. **Sequenzieller Frühstopp & Budgettransfer (Empfohlen: A1)**: Erst FD002 (`n ≤ 4`), bei Frühstopp Transfer der eingesparten Prüfungen an FD004 (`n = 5`, mildes PPS) mit gemeinsam optimierten Gewichten.

---

## 📊 Hauptergebnisse & Visualisierungen

| Evidenzstufe | Methode | Fixer Seed (`B=10`) | Exaktes `P(18)` | 500 Seeds | Rolle |
|---|---|---:|---:|---:|---|
| Konservative Schranken | `shared_hard_priority` | **17/18** (0 Gefahr) | — | — | Deterministische Obergrenze |
| Exakte Garantie (`α ≤ 0.05`) | V1 Statisches SRS | 17/18 (0 Gefahr) | 60.99% | — | Gleichverteilte Baseline |
| Exakte Garantie (`α ≤ 0.05`) | Q4 Gekapptes PPS | 18/18 (0 Gefahr) | 77.23% | — | Bestes einstufiges Design |
| Exakte Garantie (`α ≤ 0.05`) | 14B S1 Sequenziell | 18/18 (0 Gefahr) | 80.26% | 80.4% (0 Gefahr) | FD002 zuerst → FD004 `n=5` |
| Exakte Garantie (`α ≤ 0.05`) | **16A A1 Gemeinsam opt. (Empf.)** | **18/18 (0 Gefahr, 0 Fehlalarm)** | **80.49%** | **81.8% (0 Gefahr)** | Bestes Gesamtergebnis (`B=10`) |
| Exakte Garantie (`α ≤ 0.05`) | 16A A2 Angereichert | 17/18 (1 unzureichend) | 80.54% | 78.6% (0 Gefahr) | Praktisches Plateau (~80.5%) |
| Modellgestützt (Kontrolle) | PPI-Fehlkalibrierungstest | Fehlalarm bis 12.63% | — | — | Strikt getrennt von Garantien |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**Abb. 1:** Audit-Architektur für eingefrorene Modelle und sequenzielles Prüfprotokoll unter `α ≤ 0.05`.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**Abb. 2:** Strategie-Evolution (`B=10`) von V1 (60.99%) bis A1 (80.49%) sowie sequenzielle Gegenbeispiele.

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**Abb. 3:** Exakte Verteilung korrekter Entscheidungen (`16/17/18`) und Power-Steigerung bei FD004 (`88.04% → 94.09%`).

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**Abb. 4:** Budget-Phasenübergang (`B = 8..14`, `α ≤ 0.05`). **90% werden erstmals bei `B = 13` (statisches PPS, 90.85%) bzw. `B = 14` (statisches SRS, 90.90%) überschritten.**

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**Abb. 5:** 500-Seed-Robustheit (A1 = 81.8%, 0 Gefahr) vs. PPI-Fehlkalibrierungs-Stresstest.

---

## 📈 Budget-Phasenübergang (`B = 8..14`)

| Budget `B` | Statisches SRS | Statisches PPS | Sequenziell (`n_max≤4`) | Fazit |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | Sehr knappes Budget |
| 9 | 35.75% | 59.81% | **70.74%** | Sequenziell +10.9pp |
| **10 (Fix)** | 60.99% | 77.23% | **80.48%** | Sequenziell optimal (~80.5%) |
| 11 | 76.73% | 82.12% | **82.90%** | Sequenziell vorn |
| 12 | 71.11% | **85.44%** | 84.01% | Statisches PPS überholt |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **90%-Schwelle erreicht (PPS)** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **90%-Schwelle erreicht (SRS)** |

---

## 🛡️ Pflichtoffenlegungen & Integrität

1. **Öffentliche Rekonstruktion** auf NASA C-MAPSS (`FD002`/`FD004`) mit eingefrorenem `HistGradientBoostingClassifier`.
2. **Transparente Abweichung**: Rekonstruierte Alarmänderungen (`FD002=7, FD004=3`) weichen vom Beispiel (`2, 5`) ab und bleiben unverändert dokumentiert.
3. **Vorregistrierte Hypothesen**: `B = 10`, `L_rate = 0.02`; unveränderter SHA-256 von `bench/config/locked.json` (`e46580aa...2dab`).
4. **Strikte Dreiteilung**: Konservative Schranken, exakte Garantien (`α ≤ 0.05`) und modellgestützte Kontrollen.

---

## 🗂️ Projektstruktur & Reproduzierbarkeit

- `paper/latex/`: LaTeX-Quellen (Overleaf **XeLaTeX**), 5 Grafiken (300 DPI) & finales PDF.
- `paper/draft/`: Konsolidiertes Markdown-/Word-Manuskript.
- `bench/`: Komplette Benchmark-Plattform (Runden 1–16) & Prüfskripte.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

