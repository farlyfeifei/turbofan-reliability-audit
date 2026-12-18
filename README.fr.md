<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <b>Français</b> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Agent d'Audit de Fiabilité pour Modèles de Prédiction de Pannes de Turboréacteurs sous Données de Capteurs Manquantes</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>École Centrale de Pékin (Sino-French Engineer School), Université Beihang</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 Télécharger le PDF final (11 pages, double colonne)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 Aperçu PDF sur GitHub</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 Télécharger le manuscrit Word (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 Sources LaTeX (Compatible Overleaf XeLaTeX)</a>
</p>

---

## 🎯 Problématique : Quel problème cet article résout-il ?

Dans la maintenance aéronautique, les modèles de prédiction de pannes de turboréacteurs déployés sont **gelés** après certification (poids, caractéristiques, seuil d'alarme `0.35`, horizon `20` cycles). Lorsqu'un capteur tombe en panne, certaines alarmes disparaissent et peuvent masquer de vraies défaillances (**nouvelles non-détections**).

Sans imputer les signaux ni réentraîner le modèle, nous étudions comment un agent d'audit peut planifier un budget global très limité d'inspections réelles (`B = 10` pré-enregistré) et concevoir des tests statistiques exacts (`α ≤ 0.05` dans le pire cas, zéro fuite d'étiquettes) pour maximiser les scénarios correctement tranchés avec **0 erreur dangereuse**.

---

## ⚙️ Logique algorithmique en quatre étapes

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

1. **Bornes publiques conservatrices (0 inspection → 14/18)** : Tout scénario dont le nombre total d'alarmes disparues reste sous le seuil (FD002 ≤ 5, FD004 ≤ 4) est certifié conforme sans coût.
2. **Points d'ancrage partagés (2 inspections → 16/18)** : Deux moteurs partagés entre scénarios résolvent immédiatement 2 cas intermédiaires, réservant **8 inspections** aux deux scénarios les plus difficiles (`FD002/drop_s11` et `FD004/drop_s11`).
3. **Échantillonnage PPS tronqué sans remise** : Pondération basée uniquement sur la probabilité publique `prob_full` avec troncature supérieure afin de préserver la garantie exacte `α ≤ 0.05`.
4. **Arrêt séquentiel précoce et transfert de budget (A1 recommandé)** : Auditer d'abord FD002 (`n ≤ 4`), s'arrêter dès efficacité (`m=3, f=3`) ou futilité (`m=2, f=0`), puis transférer le reliquat vers FD004 (`n = 5`, PPS modéré) avec poids conjointement optimisés.

---

## 📊 Résultats principaux et visualisations

| Niveau de preuve | Stratégie | Graine verrouillée (`B=10`) | `P(18)` exact | 500 graines | Rôle |
|---|---|---:|---:|---:|---|
| Bornes conservatrices | `shared_hard_priority` | **17/18** (0 danger) | — | — | Plafond déterministe à `B=10` |
| Garantie exacte (`α ≤ 0.05`) | V1 SRS statique | 17/18 (0 danger) | 60.99% | — | Référence aléatoire uniforme |
| Garantie exacte (`α ≤ 0.05`) | Q4 PPS tronqué | 18/18 (0 danger) | 77.23% | — | Optimum statique mono-étape |
| Garantie exacte (`α ≤ 0.05`) | 14B S1 Séquentiel | 18/18 (0 danger) | 80.26% | 80.4% (0 danger) | FD002 d'abord → FD004 `n=5` |
| Garantie exacte (`α ≤ 0.05`) | **16A A1 Optimisé (Recommandé)** | **18/18 (0 danger, 0 faux excès)** | **80.49%** | **81.8% (0 danger)** | Meilleur compromis global (`B=10`) |
| Garantie exacte (`α ≤ 0.05`) | 16A A2 Enrichi | 17/18 (1 insuffisant) | 80.54% | 78.6% (0 danger) | Plateau pratique (~80.5%) |
| Assisté par modèle (Dégradé) | Test de stress PPI | Faux excès jusqu'à 12.63% | — | — | Séparé des garanties exactes |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**Figure 1 :** Architecture d'audit sur modèle gelé et protocole séquentiel d'inspection sous garantie exacte `α ≤ 0.05`.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**Figure 2 :** Évolution des performances (`B=10`) de V1 (60.99%) à A1 (80.49%) et contre-exemples séquentiels (ordre inverse 73.31%, bilatéral 74.36%).

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**Figure 3 :** Distribution exacte des décisions correctes (`16/17/18`) et gain de puissance sur FD004 (`88.04% → 94.09%`) grâce au transfert séquentiel.

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**Figure 4 :** Transition de phase budgétaire (`B = 8..14`, `α ≤ 0.05`). Le seuil de **90%** est franchi dès **`B = 13` en PPS statique (90.85%)** et **`B = 14` en SRS statique (90.90%)**.

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**Figure 5 :** Robustesse sur 500 graines aléatoires (A1 = 81.8%, 0 danger) et test de stress sous mauvaise calibration du modèle auxiliaire PPI.

---

## 📈 Transition de phase budgétaire (`B = 8..14`)

| Budget `B` | SRS statique | PPS tronqué statique | Séquentiel (`n_max≤4`) | Conclusion |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | Budget très serré |
| 9 | 35.75% | 59.81% | **70.74%** | Séquentiel +10.9pp |
| **10 (Verrouillé)** | 60.99% | 77.23% | **80.48%** | Optimum séquentiel (~80.5%) |
| 11 | 76.73% | 82.12% | **82.90%** | Avantage séquentiel |
| 12 | 71.11% | **85.44%** | 84.01% | Le PPS statique dépasse |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **Seuil 90% franchi (PPS)** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **Seuil 90% franchi (SRS)** |

---

## 🛡️ Divulgations obligatoires et intégrité

1. **Reconstruction publique** sur NASA C-MAPSS (`FD002`/`FD004`) avec `HistGradientBoostingClassifier` gelé.
2. **Transparence des écarts** : les variations d'alarmes reconstruites (`FD002=7, FD004=3`) diffèrent de l'exemple initial (`2, 5`) et sont rapportées telles quelles.
3. **Hypothèses pré-enregistrées** : `B = 10`, `L_rate = 0.02` ; hachage SHA-256 inchangé de `bench/config/locked.json` (`e46580aa...2dab`).
4. **Séparation stricte en trois niveaux** : bornes conservatrices, garanties statistiques exactes (`α ≤ 0.05`) et témoins assistés par modèle.

---

## 🗂️ Structure et reproductibilité

- `paper/latex/` : Sources LaTeX (Overleaf **XeLaTeX**), 5 figures 300 DPI et PDF final.
- `paper/draft/` : Manuscrit Markdown / Word consolidé.
- `bench/` : Plateforme d'évaluation complète (tours 1–16) et scripts de vérification.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

