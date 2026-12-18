# 传感器数据缺失下涡扇发动机故障预测模型的可靠性审计智能体（Overleaf 源码包）

## 编译说明（Overleaf / 本地 TeX Live 通用）
1. 将本压缩包直接上传至 Overleaf（New Project -> Upload Project）。
2. 在 Overleaf 左上角 Menu -> Settings -> Compiler 中，将编译器切换为 **XeLaTeX**（支持 ctexart 与 Fandol 简体中文字体）。
3. 将 Main document 设为 main.tex，点击 Recompile 即可一次生成与本地完全一致的 11 页双栏学术论文 PDF。

## 目录结构
- main.tex：主论文 LaTeX 源码（中文核心期刊双栏版式，兼容 Overleaf 原生 Fandol 简体字体）
- references.bib：35 篇已核验真实参考文献（IEEEtran 编号格式）
- figures/：5 张 300 DPI 标准简体中文高清图表（使用独立提取的 Noto Sans CJK SC 子字体生成）