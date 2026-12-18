# -*- coding: utf-8 -*-
"""Claim check for 论文初稿_汇总终版: read verified JSON, compare md+docx."""
import hashlib, json, re, zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path("/workspace/turbofan-audit-paper")
BENCH = Path("/workspace/turbofan-audit-bench")
MD = ROOT / "论文初稿_汇总终版.md"
DOCX = ROOT / "论文初稿_汇总终版.docx"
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

def pct(x, digits=3):
    return f"{100.0*float(x):.{digits}f}%"

md = MD.read_text(encoding="utf-8")
# docx text via zip xml
def docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    texts = [t.text or "" for t in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")]
    return "".join(texts)

docx = docx_text(DOCX)
both = md + "\n" + docx

# --- locked hash ---
sha = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
chk("locked sha256", sha == EXPECTED_SHA, sha)
chk("locked sha in md", EXPECTED_SHA in md)
chk("locked unchanged note", "未改" in md or "未修改" in md)

# --- core JSON ---
p16 = load(BENCH/"analysis_round16a_seq_opt_and_budget/posthoc_design_success_16a.json")
c16 = load(BENCH/"analysis_round16a_seq_opt_and_budget/compliance_round16a.json")
t16 = load(BENCH/"analysis_round16a_seq_opt_and_budget/typeI_exact_16a.json")
bud = load(BENCH/"analysis_round16a_seq_opt_and_budget/budget_phase_transition_16a.json")
p15a = load(BENCH/"analysis_round15a_twosided_seq/posthoc_design_success_15a.json")
d15a = load(BENCH/"analysis_round15a_twosided_seq/design_public_15a.json")
p15b = load(BENCH/"analysis_round15b_weighted_exact/posthoc_design_success_15b.json")

A1 = p16["A1_exact"]["P18"]
A2 = p16["A2_exact"]["P18"]
S1 = p16["S1_ref_exact"]["P18"]
W2 = p15b["W2_exact"]["P18"]
Q4 = p16["component_powers"]["Q4_P18"]
rev = p15a["A1_exact"]["P18"]
bil = p15a["B1_exact"]["P18"]
regC = p15a["C1_exact"]["P18"]

def has_pct(x, places=2):
    s = f"{100*float(x):.{places}f}%"
    return s in both, s

for label, val, places in [
    ("A1 P18", A1, 3),
    ("A2 P18", A2, 3),
    ("S1 P18", S1, 2),
    ("W2 P18", W2, 2),
    ("Q4 P18", Q4, 2),
    ("rev P18", rev, 2),
    ("bil P18", bil, 2),
    ("regC P18", regC, 2),
]:
    ok, s = has_pct(val, places)
    # also accept 3-decimal for S1 etc if 2-decimal form present via rounding display
    if not ok:
        # try alternate roundings used in text
        alts = {f"{100*float(val):.3f}%", f"{100*float(val):.2f}%", f"{100*float(val):.1f}%"}
        ok = any(a in both for a in alts)
        s = "/".join(sorted(alts))
    chk(f"{label} in md+docx", ok, s)

# exact strings required by brief
for s in ["80.485%", "80.536%", "80.26%", "80.30%", "77.23%", "60.99%", "67.43%", "73.77%",
          "73.31%", "74.36%", "66.45%", "90.85%", "90.90%", "0.0726", "81.8%", "78.6%"]:
    chk(f"literal {s}", s in both, "missing in md+docx")

# locked metrics
lm = p16["locked_seed_metrics"]
chk("A1 locked 18", lm["agents.r16a_a1_seq_joint_opt"][0]==18 and "18/18" in md)
chk("A2 locked 17", lm["agents.r16a_a2_seq_joint_opt_enrich"][0]==17 and "17/18" in md)
chk("typeI all_pass", t16["all_pass"] is True)
chk("compliance pass", c16["pass"] is True and c16["locked_unchanged"] is True)
chk("compliance sha match", c16["locked_sha256_actual"]==EXPECTED_SHA)

# 15A mechanism
ge3 = d15a["typeI"]["FD002|n5|g0.0"]["ge3"]
chk("FD002 n5 SRS ge3 ~0.0726", abs(ge3-0.0726264189886481)<1e-12 and "0.0726" in md)

# budget first cross
f90 = bud["first_B_ge_90pct"]
chk("PPS first 90 B=13", f90["static_PPS"]["B"]==13)
chk("SRS first 90 B=14", f90["static_SRS"]["B"]==14)
chk("seq first 90 none", f90["sequential"] is None)
chk("95 none", all(v is None for v in bud["first_B_ge_95pct"].values()))
chk("budget P18 B13 PPS", abs(bud["by_B"]["13"]["static_PPS_best"]["P18"]-0.9085015069880902)<1e-12)
chk("budget P18 B14 SRS", abs(bud["by_B"]["14"]["static_SRS_best"]["P18"]-0.9090201829480004)<1e-12)

# seed sensitivity
chk("A1 500 seed 81.8", p16["seed_sensitivity_A1"]["share_correct_18"]==0.818 and "81.8%" in md)
chk("A2 500 seed 78.6", p16["seed_sensitivity_A2"]["share_correct_18"]==0.786 and "78.6%" in md)
chk("A1 danger 0", p16["seed_sensitivity_A1"]["share_dangerous_gt0"]==0.0)

# four disclosures
for key in ["重建", "FD002=7", "FD004=3", "预登记", "三层结论", "17/18", "非老师"]:
    chk(f"disclosure token {key}", key in md)

# figures exist + referenced
figs = [
    ROOT/"figures/final/序贯顺序与加权富集机理对比.png",
    ROOT/"figures/final/预算相变曲线_B8到14.png",
]
for f in figs:
    chk(f"fig exists {f.name}", f.exists() and f.stat().st_size>10000, str(f.stat().st_size if f.exists() else 0))
    chk(f"fig referenced {f.name}", f"figures/final/{f.name}" in md)

# docx embeds images
with zipfile.ZipFile(DOCX) as z:
    media = [n for n in z.namelist() if n.startswith("word/media/")]
chk("docx has media", len(media)>=2, str(media))

# references 35
refs = re.findall(r"^\[(\d+)\]", md, re.M)
chk("refs count 35", len(refs)==35, str(len(refs)))
chk("no deleted 79/80 as refs", "[79]" not in md and "[80]" not in md)

# no process-log section titles
plog = re.findall(r"^#{2,4} .*第\d+轮", md, re.M)
chk("no round-patch headings", len(plog)==0, str(plog))

# figure captions / section numbers present
chk("图 1 present", "图 1" in md)
chk("图 2 present", "图 2" in md)
chk("sec 5.7 present", "### 5.7" in md)
chk("sec 5.8 present", "### 5.8" in md)

# W2 exact vs text 80.30%
chk("W2 ~80.30", abs(100*W2 - 80.30347921418156)<1e-8)

print("TOTAL", len(checks), "PASS", sum(1 for _,ok,_ in checks if ok), "FAIL", len(errors))
for e in errors:
    print(e)
for name, ok, detail in checks:
    if not ok:
        print("X", name, detail)
Path("/workspace/turbofan-audit-paper/_final_work/claim_check_report.txt").write_text(
    "\n".join([f"{'PASS' if ok else 'FAIL'}\t{name}\t{detail}" for name,ok,detail in checks]) + f"\nTOTAL {len(checks)} FAIL {len(errors)}\n",
    encoding="utf-8",
)
raise SystemExit(0 if not errors else 1)
