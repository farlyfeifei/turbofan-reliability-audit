<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <b>한국어</b>
</p>

<h1 align="center">센서 데이터 결측 환경에서 터보팬 엔진 고장 예측 모델의 신뢰성 감사 에이전트</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>베이항대학교 중프랑스항공학원</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 최종 논문 PDF 다운로드 (11페이지 2단 조판)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 GitHub에서 PDF 미리보기</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 통합 Word 원고 다운로드 (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 LaTeX 소스 보기 (Overleaf XeLaTeX)</a>
</p>

---

## 🎯 한눈에 보기: 이 논문은 무엇을 해결하나요?

지상 정비에 배포된 터보팬 엔진 고장 예측 모델은 인증 후 가중치·특성·경보 임계값(`0.35`, 예측 구간 `20` 사이클)이 **완전히 동결**됩니다. 센서 결측으로 기존 경보가 사라지면 치명적인 **신규 미탐지(missed alarms)**가 발생할 수 있습니다.

본 논문은 센서 복원이나 모델 재학습 없이, **동결된 예측기와 제한된 실제 검수 예산(사전 등록 `B = 10`) 하에서 최악의 제1종 오류 `α ≤ 0.05`, 레이블 누출 0, 위험 오판 0을 지키며 정확한 판정 시나리오 수를 극대화하는 감사 에이전트**를 제안합니다.

---

## ⚙️ 핵심 알고리즘 4단계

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

1. **공개 보수적 경계 필터링 (0회 → 14/18)**: 사라진 경보 총수가 상한(FD002 ≤ 5, FD004 ≤ 4) 이하인 시나리오는 비용 없이 즉시 확정.
2. **공유 앵커 우선 검수 (2회 → 16/18)**: 여러 시나리오에 걸친 핵심 엔진 2대를 먼저 검수해 중급 난제 2건을 해결하고, 남은 **8회**를 최난제(`FD002/drop_s11`, `FD004/drop_s11`)에 집중.
3. **절단 PPS 비복원 표본추출**: 공개 확률 `prob_full`만 사용해 가중치를 부여하고 상단을 절단해 `α ≤ 0.05` 보장을 유지.
4. **순차 조기 종료 및 잔여 예산 이전 (추천 A1)**: FD002를 먼저 검수(`n ≤ 4`)하고 조기 확정/무효 시 남은 예산을 FD004(`n = 5`)로 이전하며 3개 분기 가중치를 결합 최적화.

---

## 📊 주요 실험 결과 및 시각화

| 증거 계층 | 전략 | 고정 시드 (`B=10`) | 정확 설계 `P(18)` | 500 시드 검증 | 역할 |
|---|---|---:|---:|---:|---|
| 보수적 경계 (결정론) | `shared_hard_priority` | **17/18** (위험 0) | — | — | `B=10` 결정론적 상한 |
| 엄밀 통계 보장 (`α ≤ 0.05`) | V1 정적 SRS | 17/18 (위험 0) | 60.99% | — | 균등 확률 기준선 |
| 엄밀 통계 보장 (`α ≤ 0.05`) | Q4 절단 PPS | 18/18 (위험 0) | 77.23% | — | 단일 단계 정적 최적 |
| 엄밀 통계 보장 (`α ≤ 0.05`) | 14B S1 순차 이전 | 18/18 (위험 0) | 80.26% | 80.4% (위험 0) | FD002 선행 → FD004 `n=5` |
| 엄밀 통계 보장 (`α ≤ 0.05`) | **16A A1 결합 최적화 (추천)** | **18/18 (위험 0, 오경보 0)** | **80.49%** | **81.8% (위험 0)** | `B=10` 종합 최고 |
| 엄밀 통계 보장 (`α ≤ 0.05`) | 16A A2 역가중 보강 | 17/18 (1건 부족) | 80.54% | 78.6% (위험 0) | 실용적 상한선 (~80.5%) |
| 모델 보조 (대조군) | PPI 오보정 스트레스 | 오경보 최대 12.63% | — | — | 보장 본선과 엄격 분리 |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**그림 1:** 동결 모델 신뢰성 감사 아키텍처 및 `α ≤ 0.05` 순차 검수 프로토콜.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**그림 2:** 주 실험(`B=10`) 전략 진화(V1 60.99% → A1 80.49%) 및 역순·양방향 순차 반례 비교.

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**그림 3:** 정확 설계 하 정판정 수 분포(`16/17/18`)와 FD004 단독 검정력 상승(`88.04% → 94.09%`).

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**그림 4:** `B = 8..14` 엄밀 `α ≤ 0.05` 예산 상전이 곡선. **90% 최초 돌파에는 정적 PPS `B = 13`(90.85%), 정적 SRS `B = 14`(90.90%)가 필요합니다.**

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**그림 5:** 500 랜덤 시드 강건성(A1 = 81.8%, 위험 0)과 미보정 PPI 모델 보조 방식의 오보정 비교.

---

## 📈 예산 상전이 요약표 (`B = 8..14`)

| 총 예산 `B` | 정적 SRS | 정적 절단 PPS | 순차 (`n_max≤4`) | 핵심 결론 |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | 초긴축 예산 |
| 9 | 35.75% | 59.81% | **70.74%** | 순차 +10.9pp 우세 |
| **10 (주 설정)** | 60.99% | 77.23% | **80.48%** | 순차 우세 (~80.5% 한계선) |
| 11 | 76.73% | 82.12% | **82.90%** | 순차 우세 유지 |
| 12 | 71.11% | **85.44%** | 84.01% | 정적 PPS 역전 |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **정적 PPS 최초 90% 돌파** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **정적 SRS 90% 돌파** |

---

## 🛡️ 필수 공개 사항 및 무결성

1. **공개 재현 플랫폼**: 공개 NASA C-MAPSS (`FD002`/`FD004`) 및 자체 동결 `HistGradientBoostingClassifier` 기반.
2. **1주차 경보 변화 수 차이 공개**: 재현 수치(`FD002=7, FD004=3`)와 초기 문서 예시(`2, 5`)의 차이를 왜곡 없이 보고.
3. **사전 등록 가정**: `B = 10`, `L_rate = 0.02`; `bench/config/locked.json` SHA-256(`e46580aa...2dab`) 전 과정 불변.
4. **3계층 엄격 분리**: 보수적 경계, 엄밀 통계 보장(`α ≤ 0.05`), 모델 보조 대조군을 명확히 구분.

---

## 🗂️ 저장소 구조 및 재현 명령

- `paper/latex/`: LaTeX 소스(Overleaf **XeLaTeX**), 300 DPI 그림 5장, 최종 PDF.
- `paper/draft/`: 통합 Markdown / Word 원고.
- `bench/`: 1–16라운드 전체 벤치마크 및 검증 스크립트.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```

