# -*- coding: utf-8 -*-
"""Automated claim check for LaTeX source (main.tex) and compiled PDF (via pdftotext)."""
import hashlib, json, re, subprocess
from pathlib import Path

LATEX_DIR = Path("/workspace/turbofan-audit-paper/latex_paper")
BENCH = Path("/workspace/turbofan-audit-bench")
TEX = LATEX_DIR / "main.tex"
BIB = LATEX_DIR / "references.bib"
PDF = LATEX_DIR / "涡扇发动机可靠性审计智能体_论文终版.pdf"
LOCKED = BENCH / "config/locked.json"
EXPECTED_SHA = "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab"

checks = []
errors = []

def chk(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    if not cond:
        errors.append(f"FAIL: {name} | {detail}")

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

tex = TEX.read_text(encoding="utf-8")
bib = BIB.read_text(encoding="utf-8")
pdf_txt = subprocess.run(["pdftotext", str(PDF), "-"], capture_output=True, text=True, check=True).stdout
pdf_compact = re.sub(r"\s+", "", pdf_txt)

sha = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
chk("locked.json sha256 unchanged", sha == EXPECTED_SHA, sha)
chk("sha256 in main.tex", EXPECTED_SHA in tex)
chk("sha256 in compiled PDF", EXPECTED_SHA in pdf_compact)

p16 = load(BENCH / "analysis_round16a_seq_opt_and_budget/posthoc_design_success_16a.json")
c16 = load(BENCH / "analysis_round16a_seq_opt_and_budget/compliance_round16a.json")
t16 = load(BENCH / "analysis_round16a_seq_opt_and_budget/typeI_exact_16a.json")
bud = load(BENCH / "analysis_round16a_seq_opt_and_budget/budget_phase_transition_16a.json")
d15a = load(BENCH / "analysis_round15a_twosided_seq/design_public_15a.json")

chk("typeI_exact_16a all_pass", t16["all_pass"] is True)
chk("compliance_round16a pass", c16["pass"] is True and c16["locked_unchanged"] is True)
chk("FD002 n5 SRS ge3 == 0.0726", abs(d15a["typeI"]["FD002|n5|g0.0"]["ge3"] - 0.0726264189886481) < 1e-12)
chk("PPS first >=90% at B=13", bud["first_B_ge_90pct"]["static_PPS"]["B"] == 13)
chk("SRS first >=90% at B=14", bud["first_B_ge_90pct"]["static_SRS"]["B"] == 14)

required_literals = [
    "80.485", "80.536", "80.26", "80.30", "80.294", "77.23", "60.99", "67.43", "73.77",
    "73.31", "74.36", "66.45", "90.85", "90.90", "92.95", "0.0726",
    "81.8", "78.6", "80.4", "79.0", "12.63", "24.05", "17/18", "18/18",
    "0.049980", "0.049901", "0.049842",
]
for s in required_literals:
    chk(f"literal '{s}' in tex", s in tex)
    chk(f"literal '{s}' in PDF", s in pdf_txt)

for tok in ["重建", "FD002=7", "FD004=3", "预登记", "三层结论", "17/18", "并非原始课题原型", "不凑数"]:
    chk(f"disclosure '{tok}' in PDF", tok in pdf_compact)

bib_keys = re.findall(r"@\w+\{([^,]+),", bib)
cited_keys = {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", tex) for k in grp.split(",")}
chk("references.bib has 35 entries", len(bib_keys) == 35, str(len(bib_keys)))
chk("all 35 bib keys cited in main.tex", set(bib_keys) == cited_keys, f"missing={set(bib_keys)-cited_keys}")
chk("[35] rendered in PDF", "[35]" in pdf_txt)
chk("no unresolved [?] in PDF", "[?]" not in pdf_txt)
chk("no unresolved ?? in PDF", "??" not in pdf_txt)

fig_files = [
    "fig1_framework.png",
    "fig2_strategy_evolution.png",
    "fig3_outcome_distribution.png",
    "fig4_budget_phase_transition.png",
    "fig5_robustness_and_miscalibration.png",
]
for f in fig_files:
    p = LATEX_DIR / "figures" / f
    chk(f"figure exists {f}", p.exists() and p.stat().st_size > 50000)
    chk(f"figure included {f}", f in tex)

for fig_lbl in ["fig:framework", "fig:strategy_evolution", "fig:outcome_dist", "fig:budget_phase", "fig:robustness"]:
    chk(f"ref {fig_lbl} in tex", f"\\ref{{{fig_lbl}}}" in tex)

for tab_lbl in ["tab:recon_diff", "tab:prereg", "tab:main_results", "tab:a1_params", "tab:budget_phase", "tab:three_tiers"]:
    chk(f"ref {tab_lbl} in tex", f"\\ref{{{tab_lbl}}}" in tex)

print(f"TOTAL={len(checks)} PASS={sum(1 for _,ok,_ in checks if ok)} FAIL={len(errors)}")
for e in errors:
    print(e)
raise SystemExit(0 if not errors else 1)
