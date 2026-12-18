<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.ru.md">Русский</a> · <b>العربية</b> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ko.md">한국어</a>
</p>

<div dir="rtl">

<h1 align="center">وكيل تدقيق الموثوقية لنماذج التنبؤ بأعطال المحركات التوربينية المروحية في ظل فقدان بيانات المستشعرات</h1>
<p align="center"><em>传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体</em></p>
<p align="center"><strong>المدرسة الصينية-الفرنسية للهندسة، جامعة بيهانغ (Beihang University)</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20(FD002%2FFD004)-1f6feb?style=flat-square" alt="NASA C-MAPSS">
  <img src="https://img.shields.io/badge/Type%20I%20Error-%CE%B1%20%E2%89%A4%200.05%20(Exact)-2ea043?style=flat-square" alt="Exact Type I">
  <img src="https://img.shields.io/badge/Dangerous%20Misjudgment-0%2F18-2ea043?style=flat-square" alt="Zero Dangerous">
  <img src="https://img.shields.io/badge/Locked%20Bench%20(B%3D10)-18%2F18%20%7C%20P(18)%3D80.49%25-8957e5?style=flat-square" alt="Main Result">
  <img src="https://img.shields.io/badge/LaTeX-XeLaTeX%20%2F%20Overleaf%20Ready-008080?style=flat-square" alt="Overleaf Ready">
</p>

<p align="center">
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf"><strong>📥 تحميل الورقة البحثية النهائية PDF (11 صفحة)</strong></a> ·
  <a href="paper/latex/%E4%BC%A0%E6%84%9F%E5%99%A8%E6%95%B0%E6%8D%AE%E7%BC%BA%E5%A4%B1%E4%B8%8B%E6%B6%A1%E6%89%87%E5%8F%91%E5%8A%A8%E6%9C%BA%E6%95%85%E9%9A%9C%E9%A2%84%E6%B5%8B%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%8F%AF%E9%9D%A0%E6%80%A7%E5%AE%A1%E8%AE%A1%E6%99%BA%E8%83%BD%E4%BD%93.pdf">📖 معاينة PDF على GitHub</a> ·
  <a href="https://github.com/farlyfeifei/turbofan-reliability-audit/raw/main/paper/draft/%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF_%E6%B1%87%E6%80%BB%E7%BB%88%E7%89%88.docx">📄 تحميل مسودة Word النهائية (.docx)</a> ·
  <a href="paper/latex/main.tex">🧩 ملفات مصدر LaTeX (متوافقة مع Overleaf XeLaTeX)</a>
</p>

---

## 🎯 نظرة عامة: ما المشكلة التي تعالجها هذه الورقة؟

تكون نماذج التنبؤ بأعطال المحركات التوربينية المروحية في الصيانة الأرضية **مجمّدة** بعد اعتمادها (الأوزان، المعالم، عتبة الإنذار `0.35`، أفق التنبؤ `20` دورة). عند تعطل أحد المستشعرات، قد تختفي إنذارات الأعطال السابقة مما يسبب **إنذارات مفقودة جديدة عالية الخطورة**.

بدلاً من تعويض البيانات أو إعادة تدريب النموذج، ندرس كيف يخطط وكيل التدقيق لميزانية فحص حقيقية محدودة جداً (`B = 10` مسجلة مسبقاً) ويبني اختبارات إحصائية دقيقة (`α ≤ 0.05` في أسوأ الحالات دون أي تسريب للتصنيفات) لتعظيم عدد السيناريوهات المحسومة بدقة مع **0 أخطاء خطرة**.

---

## ⚙️ منطق الخوارزمية في أربع خطوات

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

1. **الحدود المحافظة العامة (0 فحوصات ← 14/18)**: أي سيناريو يقل إجمالي إنذاراته المختفية عن الحد الأقصى (FD002 ≤ 5، FD004 ≤ 4) يُحسم فوراً دون تكلفة.
2. **نقاط الارتكاز المشتركة (فحصان ← 16/18)**: فحص محركين مشتركين يحسم سيناريوهين متوسطي الصعوبة، مما يحفظ **8 فحوصات** لأصعب حالتين (`FD002/drop_s11` و `FD004/drop_s11`).
3. **أخذ العينات المتناسب المقتطع دون إرجاع (Truncated PPS)**: الترجيح بالاعتماد فقط على الاحتمال العام `prob_full` مع اقتطاع علوي لحماية ضمان `α ≤ 0.05`.
4. **التوقف المبكر التسلسلي ونقل الفائض (A1 الموصى به)**: تدقيق FD002 أولاً (`n ≤ 4`)، ثم التوقف مبكراً عند التحقق أو عدم الجدوى ونقل الفائض إلى FD004 (`n = 5`).

---

## 📊 ملخص النتائج الرئيسية والرسوم التوضيحية

| مستوى الإثبات | الاستراتيجية | البذرة المقفلة (`B=10`) | احتمال `P(18)` الدقيق | اختبار 500 بذرة | الدور |
|---|---|---:|---:|---:|---|
| الحدود المحافظة | `shared_hard_priority` | **17/18** (0 خطر) | — | — | السقف الحتمي عند `B=10` |
| ضمان دقيق (`α ≤ 0.05`) | V1 عينة عشوائية SRS | 17/18 (0 خطر) | 60.99% | — | خط الأساس المتساوي |
| ضمان دقيق (`α ≤ 0.05`) | Q4 عينة PPS مقتطعة | 18/18 (0 خطر) | 77.23% | — | أفضل تصميم ثابت أحادي المرحلة |
| ضمان دقيق (`α ≤ 0.05`) | 14B S1 تسلسلي | 18/18 (0 خطر) | 80.26% | 80.4% (0 خطر) | FD002 أولاً ثم FD004 `n=5` |
| ضمان دقيق (`α ≤ 0.05`) | **16A A1 محسن مشترك (الموصى به)** | **18/18 (0 خطر، 0 إنذار كاذب)** | **80.49%** | **81.8% (0 خطر)** | أفضل أداء شامل عند `B=10` |
| ضمان دقيق (`α ≤ 0.05`) | 16A A2 مع إثراء عكسي | 17/18 (1 غير كافٍ) | 80.54% | 78.6% (0 خطر) | الهضبة العملية (~80.5%) |
| بمساعدة نموذج (مقارنة) | اختبار إجهاد PPI | إنذار كاذب حتى 12.63% | — | — | مفصول عن المسار المضمون |

<p align="center">
  <img src="paper/latex/figures/fig1_framework.png" width="92%" alt="Figure 1">
</p>

**الشكل 1:** معمارية تدقيق النموذج المجمّد وبروتوكول الفحص التسلسلي تحت ضمان `α ≤ 0.05`.

<p align="center">
  <img src="paper/latex/figures/fig2_strategy_evolution.png" width="92%" alt="Figure 2">
</p>

**الشكل 2:** تطور الاستراتيجيات عند `B=10` من V1 (60.99%) إلى A1 (80.49%) مع الأمثلة المضادة للترتيب العكسي.

<p align="center">
  <img src="paper/latex/figures/fig3_outcome_distribution.png" width="92%" alt="Figure 3">
</p>

**الشكل 3:** التوزيع الدقيق لعدد القرارات الصحيحة (`16/17/18`) وارتفاع قوة الاختبار في FD004 (`88.04% → 94.09%`).

<p align="center">
  <img src="paper/latex/figures/fig4_budget_phase_transition.png" width="92%" alt="Figure 4">
</p>

**الشكل 4:** منحنى التحول الطوري للميزانية (`B = 8..14`, `α ≤ 0.05`). يتطلب تجاوز عتبة **90%** ميزانية **`B = 13` مع PPS الثابت (90.85%)** أو **`B = 14` مع SRS الثابت (90.90%)**.

<p align="center">
  <img src="paper/latex/figures/fig5_robustness_and_miscalibration.png" width="92%" alt="Figure 5">
</p>

**الشكل 5:** المتانة عبر 500 بذرة عشوائية (A1 = 81.8% مع 0 أخطاء خطرة) مقارنة بتدهور طريقة PPI غير المعايرة.

---

## 📈 جدول التحول الطوري للميزانية (`B = 8..14`)

| الميزانية `B` | SRS ثابت | PPS مقتطع ثابت | تسلسلي (`n_max≤4`) | الخلاصة |
|:---:|---:|---:|---:|---|
| 8 | 18.45% | 45.81% | 45.81% | ميزانية ضيقة جداً |
| 9 | 35.75% | 59.81% | **70.74%** | تفوق التسلسلي +10.9 نقطة |
| **10 (المقفلة)** | 60.99% | 77.23% | **80.48%** | تفوق التسلسلي (~80.5%) |
| 11 | 76.73% | 82.12% | **82.90%** | استمرار تفوق التسلسلي |
| 12 | 71.11% | **85.44%** | 84.01% | تقدم PPS الثابت |
| **13** | 85.99% | **90.85% ✅** | 86.19% | **أول تجاوز لعتبة 90% (PPS)** |
| **14** | **90.90% ✅** | **92.94%** | 87.29% | **تجاوز SRS لعتبة 90%** |

---

## 🛡️ الإفصاحات الإلزامية والتحقق من النزاهة

1. **إعادة بناء عامة** على مجموعة بيانات NASA C-MAPSS (`FD002`/`FD004`) باستخدام مصنف `HistGradientBoostingClassifier` مجمّد.
2. **شفافية الفروقات**: أعداد تغير الإنذارات المعاد بناؤها (`FD002=7, FD004=3`) تختلف عن المثال الأولي (`2, 5`) وتُعرض كما هي.
3. **فرضيات مسجلة مسبقاً**: `B = 10` و `L_rate = 0.02`؛ وبصمة SHA-256 لملف `bench/config/locked.json` محفوظة دون تعديل (`e46580aa...2dab`).
4. **فصل صارم لثلاث طبقات**: الحدود المحافظة، والضمانات الإحصائية الدقيقة (`α ≤ 0.05`)، والمقارنات بمساعدة النموذج.

---

## 🗂️ هيكل المستودع وإعادة التشغيل

- `paper/latex/`: ملفات LaTeX (مترجم **XeLaTeX** على Overleaf) والرسوم الخمسة بدقة 300 DPI والملف النهائي PDF.
- `paper/draft/`: المسودة الموحدة بصيغتي Markdown و Word.
- `bench/`: منصة التقييم الكاملة (الجولات 1–16) وبرامج التحقق التلقائي.

```bash
python3 bench/selfcheck/run_selfcheck.py
python3 paper/latex/_claim_check_latex.py
```


</div>
