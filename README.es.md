<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <b>Español</b> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Agente de Auditoría de Fiabilidad para Modelos de Predicción de Fallos en Motores Turbofán con Datos de Sensores Faltantes</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>Escuela de Ingeniería Chino-Francesa, Universidad de Beihang</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 Descargar PDF final (11 páginas, doble columna)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 Ver PDF en GitHub</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 Descargar manuscrito Word (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 Código fuente LaTeX (Overleaf XeLaTeX)</a>
</p>

---

## 🎯 Resumen: ¿Qué problema resuelve este artículo?

En mantenimiento aeronáutico, los modelos de predicción de fallos en motores turbofán permanecen **congelados** tras su despliegue (pesos, características, umbral `0.35`, horizonte `20` ciclos). Cuando falla un sensor, las alertas pueden desaparecer y ocultar fallos reales (**nuevas omisiones**).

Sin imputar datos ni reentrenar el modelo, diseñamos un agente de auditoría que, con un presupuesto global muy limitado (`B = 10` pre-registrado) y pruebas estadísticas exactas (`α ≤ 0.05` en el peor caso, sin fuga de etiquetas), maximiza los escenarios decididos correctamente con **0 errores peligrosos**.

---

## ⚙️ Lógica del algoritmo en 4 pasos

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

1. **Cotas conservadoras públicas (0 revisiones → 14/18)**: Los escenarios con menos alertas perdidas que el límite (FD002 ≤ 5, FD004 ≤ 4) se certifican sin coste.
2. **Anclajes compartidos (2 revisiones → 16/18)**: Revisar dos motores compartidos resuelve dos casos intermedios, reservando **8 revisiones** para los dos escenarios más difíciles (`FD002/drop_s11` y `FD004/drop_s11`).
3. **Muestreo PPS truncado sin reemplazo**: Ponderación basada únicamente en la probabilidad pública `prob_full` con truncamiento superior para proteger `α ≤ 0.05`.
4. **Parada temprana secuencial y transferencia de presupuesto (A1 recomendado)**: Auditar primero FD002 (`n ≤ 4`), detenerse al lograr eficacia (`m=3, f=3`) o futilidad (`m=2, f=0`) y transferir el sobrante a FD004 (`n = 5`).

---

## 📊 Resultados principales y visualizaciones

| Nivel de evidencia | Estrategia | Semilla fija (`B=10`) | `P(18)` exacto | 500 semillas | Rol |
|---|---|---:|---:|---:|---|
| Cotas conservadoras | `shared_hard_priority` | **17/18** (0 peligro) | — | — | Techo determinista en `B=10` |
| Garantía exacta (`α ≤ 0.05`) | V1 SRS estático | 17/18 (0 peligro) | 60.99% | — | Línea base uniforme |
| Garantía exacta (`α ≤ 0.05`) | Q4 PPS truncado | 18/18 (0 peligro) | 77.23% | — | Óptimo estático de una etapa |
| Garantía exacta (`α ≤ 0.05`) | 14B S1 Secuencial | 18/18 (0 peligro) | 80.26% | 80.4% (0 peligro) | FD002 primero → FD004 `n=5` |
| Garantía exacta (`α ≤ 0.05`) | **16A A1 Optimizado (Principal)** | **18/18 (0 peligro, 0 falsa alarma)** | **80.49%** | **81.8% (0 peligro)** | Mejor resultado en `B=10` |
| Garantía exacta (`α ≤ 0.05`) | 16A A2 Enriquecido | 17/18 (1 insuficiente) | 80.54% | 78.6% (0 peligro) | Meseta práctica (~80.5%) |
| Asistido por modelo | Prueba de estrés PPI | Falsa alarma hasta 12.63% | — | — | Control degradado separado |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**Figura 1:** Arquitectura de auditoría para modelo congelado y protocolo secuencial bajo garantía exacta `α ≤ 0.05`.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**Figura 2:** Evolución de estrategias (`B=10`) de V1 (60.99%) a A1 (80.49%) y contraejemplos secuenciales.

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**Figura 3:** Distribución exacta de decisiones (`16/17/18`) y aumento de potencia en FD004 (`88.04% → 94.09%`).

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**Figura 4:** Transición de fase presupuestaria (`B = 8..14`, `α ≤ 0.05`). Superar el **90%** requiere **`B = 13` con PPS estático (90.85%)** y **`B = 14` con SRS estático (90.90%)**.

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**Figura 5:** Robustez en 500 semillas aleatorias (A1 = 81.8%, 0 peligro) frente a la degradación por mala calibración de PPI.

---

## 📈 Tabla de transición de fase presupuestaria (`B = 8..14`)

| Presupuesto `B` | SRS estático | PPS truncado estático | Secuencial (`n_max≤4`) | Conclusión |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | Presupuesto muy ajustado |
| 9 | 35.75% | 59.81% | **70.74%** | Secuencial +10.9pp |
| **10 (Bloqueado)** | 60.99% | 77.23% | **80.48%** | Dominio secuencial (~80.5%) |
| 11 | 76.73% | 82.12% | **82.90%** | Ventaja secuencial |
| 12 | 71.11% | **85.44%** | 84.01% | PPS estático supera |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **Primer cruce del 90% (PPS)** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **SRS cruza el 90%** |

---

## 🛡️ Declaraciones obligatorias e integridad

1. **Reconstrucción pública** sobre NASA C-MAPSS (`FD002`/`FD004`) con `HistGradientBoostingClassifier` congelado.
2. **Transparencia de diferencias**: los recuentos reconstruidos (`FD002=7, FD004=3`) difieren del ejemplo inicial (`2, 5`) y se informan sin alteración.
3. **Hipótesis pre-registradas**: `B = 10`, `L_rate = 0.02`; hash SHA-256 intacto en `bench/config/locked.json` (`e46580aa...2dab`).
4. **Separación estricta en tres niveles**: cotas conservadoras, garantías exactas (`α ≤ 0.05`) y controles asistidos por modelo.

---

## 🗂️ Estructura y reproducibilidad

- `paper/latex/`: Código LaTeX (Overleaf **XeLaTeX**), 5 figuras a 300 DPI y PDF final.
- `paper/draft/`: Manuscrito consolidado en Markdown / Word.
- `bench/`: Plataforma completa (rondas 1–16) y scripts de verificación.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

