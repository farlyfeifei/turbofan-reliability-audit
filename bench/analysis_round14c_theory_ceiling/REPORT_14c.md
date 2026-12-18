# 14C 结果汇报（理论上界 + 多公开特征权重族）

## 1. 严格 α≤0.05 下的理论上界（结论）

**公开规划 / 组合下界（不读 labels）** — `theory_combinatorial_bounds.json`：

- 对任意无放回 n-子集设计，`max_{|A|≤cap} P(|S∩A|≥f*) ≥ Hypergeometric_tail(M, K=cap, n, f*)`（对 A 均匀平均）。
- 在锁定帧规模（FD002: M=20,cap=5；FD004: M=19,cap=4）且 **n=4** 时：
  - **f*=2 对所有设计都不可能**把第一类错误率压到 ≤0.05（平均下界约 0.25 / 0.18 ≫ 0.05）。
  - 因此单阶段 n=4 的拒绝至少需要 **f≥3**。

**事后审计（读 labels，不用于选策略）** — `posthoc_theory_and_design_success.json`：

| 量 | FD002 | FD004 |
|---|---|---|
| 真失败数 K（帧内） | 16 | 14 |
| SRS 功效 P(f∈{3,4}) | 0.838 | 0.728 |
| 联合 SRS（4+4）P18 | 0.610 | |
| 最优固定分割 SRS P18 | **0.610（仍是 4+4）**；`reaches_90=false` |
| 「只在真失败子集上抽样」的 oracle | FD002 在 f*=3 上 size≈0.063>α（**不合法**）；FD004 size≈0.041≤α |

**90% 是否可达：**

- 要联合 ≥0.90，对称时每边约需 P(reject)≥0.949。
- 在 **严格 design-based α≤0.05、未超限须保守证明、B_rem=8、单阶段固定分配** 下：SRS 联合上界仅 ~61%；当前最好的保证型 PPS（Q4）事后精确 P18=**77.23%**；本轮多特征 M1/M2 为 **76.18% / 76.08%**，均远低于 90%。
- **瓶颈：** 不能用 f*=2；合法设计不能把质量过度堆到高风险机上（否则拒绝域从 {3,4} 收成 {4}，功效骤降）；oracle 全失败支撑在 FD002 上不合法。
- **序贯：** 自适应名额可能抬升联合成功率，但两边都大约需要 ≥3 次失败命中才能过检，B_rem=8 信息量仍紧；在不引入无保证的模型辅助假设时，**不期望单靠序贯就稳定跨过 90%**。更现实的冲刺方向是「保 f*=3 的前提下」继续挖公开权重 / 非对称+弱自适应，而不是幻想单阶段保证设计直接到 90%。

## 2. r14c 策略实测

预登记 sha256：`fd13bf2ed2a6228af40c87e1f213ecd819898cf20b16287db1dde2d41206cb87`  
（`analysis_round14c_theory_ceiling/预登记_14c.md`，早于 `agents/r14c_*.py`）

| 策略 | 锁盘分数 | 最大第一类错误率 | 事后设计 P(18/18) | 对照 Q4 |
|---|---|---|---|---|
| `r14c_m1_mix_pm_trunc`（0.9 pf + 0.1 pm，c=0.55/0.7，γ=3.15） | **18/18，危险 0** | FD002 **0.0481**，FD004 **0.0410**（均 ≤0.05） | **76.18%** | Q4 **77.23%** |
| `r14c_m2_mix_pm_trunc_mild`（0.95 pf + 0.05 pm，同上 c/γ） | **18/18，危险 0** | FD002 **0.0474**，FD004 **0.0400** | **76.08%** | 同上 |

说明：公开规划模型下 M1≈Q5（~0.72），略优于粗搜中多数多特征；但在真实结局上 **未超过 Q4 的 77.23%**（多特征把 FD002 功效从 0.877 降到 0.863，FD004 略升不够补偿）。

结果文件：

- `results/r14c_m1_mix_pm_trunc.json`
- `results/r14c_m2_mix_pm_trunc_mild.json`

## 3. 合规 / 重跑 / selfcheck

- 锁定配置 sha256 全程：`e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab`
- 重跑一致性：两策略 `identical_primary=true`，`identical_reviews=true`（`rerun_consistency_r14c.json`）
- selfcheck：`all_pass=true`（`selfcheck_round14c.json`）
- compliance：`compliance_round14c.json` — r14c 两策略 `budget_ok`、`rerun_identical`、`structural_errors=[]`、`session_private_access=[]`、`forbidden_open_stack_contains_agent_code=false`、`n_false_over_alarm=0`；评分阶段打开 labels 与既往轮次相同（栈不在 agent 代码内）

## 4. 对并行主线的含义

- **不要指望单阶段保证设计硬冲 90%**；数学瓶颈在 f*=3 + size 约束。
- 多公开特征（pm/shared/delta）在温和混合时能接近 Q5 规划分，但事后未赢过 Q4；过强倾斜会毁掉 f*=3。
- 若仍要冲高成功率：优先 **保拒绝域含 f=3 的弱自适应/非对称名额**，或接受「90% 可能需放宽保证」并单独标注。
