# Round 15B 报告：加权/评分精确检验 + 子集选择性拒绝域

## 预登记与锁定

- 预登记：`analysis_round15b_weighted_exact/预登记_15b.md`
- sha256：`84242941c8a4f9f3e0f3e6a0fa40772549db4402d227e878d68a7dfda56d4ae9`
- `config/locked.json` sha256：`e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab`（未改）

## 理论与公开设计结论（严格 max_{|K|≤cap} TypeI ≤ 0.05）

1. **Q4 / mild 工作点几乎吃满 α**：FD002 n=4 Q4 的 count `f≥3` TypeI=0.04952（余量 0.00048）；FD004 n=5 mild TypeI=0.04991（余量 0.00009）。
2. **FD004 n=5：enrich 不可能**：对 γ∈{0,0.15,…,0.5}，在 `R={f≥3}∪{f=2,T≥t*}` 下，**不存在**任何能纳入至少一对 `f=2` 的 t*（最坏 K 会转移并把 TypeI 顶破 0.05）。见 `design_public_15b_focused_n5.json`。
3. **n=4 路径可微幅 enrich**：
   - FD002 Q4 + `inv_pihat`：t*=18.585…，TypeI 仍 0.04952；事后单库功效 0.87712→**0.87751**（+0.039pp）
   - FD002 Q4 + `inv_w`：t*=6.098…，功效 →**0.87772**（+0.060pp）
   - FD004 Q4 n=4 + `inv_w`：t*=9.719…，功效 0.88045→**0.88101**（+0.056pp）
4. **逐条 (S,F) 贪心**几乎无规划增益（`design_public_15b_greedy.json`）；阈值 enrich 是有效形式。
5. **Rearrange** 在高功效 γ 下未击败纯 `f≥3`。

## 策略与锁盘

| 策略 | 锁盘 | 危险误判 | 误报超限 | 精确 P(18) | vs 14B S1 | vs Q4 |
|---|---|---|---|---|---|---|
| W1 `r15b_w1_seq_enrich_ipw` | **18/18** | 0 | 0 | **80.294%** | +0.035pp | +3.07pp |
| W2 `r15b_w2_seq_enrich_invw` | **18/18** | 0 | 0 | **80.303%** | +0.045pp | +3.08pp |
| 对照 14B S1 | 18/18 | 0 | 0 | 80.259% | — | +3.03pp |
| 对照 Q4 | 18/18 | 0 | 0 | 77.223% | — | — |

- 500 种子 W1：`share_correct_18=0.79`，危险 0（蒙特卡洛噪声，围绕 ~80.3%）。
- TypeI 全枚举：`typeI_exact_15b.json`，**all_pass=true**。

## 为何推不到 90%

联合成功率几乎完全由「FD002 拒绝 ×（n2≥5 时 FD004 mild 功效 ∨ n2=4 时 FD004 Q4 功效）」决定。  
enrich 只能作用于 **n=4 路径**（约 39% 质量），且单库增益 <0.1pp；**主导的 n=5 路径被组合约束封死 enrich**。因此相对 14B S1 的提升被封顶在约 **+0.05pp** 量级，离 90% 仍差约 9.7pp。

## 合规

见 `compliance_round15b.json`：锁定哈希未变、重跑一致、0 危险、0 误报、agent 源码无 labels/frozen 读取、TypeI all_pass。
