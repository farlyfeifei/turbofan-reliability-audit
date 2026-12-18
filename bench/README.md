# turbofan-audit-bench

本地固定评测器：在**相同复核次数**下，比较「涡扇故障预测审计智能体」能否判断各传感器缺失场景的新增漏报是否超过上限。

> **重要声明**：本评测基于公开 NASA C-MAPSS（FD002 / FD004）与第一周**自建冻结模型**的重建结果，**不是老师原型程序**，也不是老师原始预测文件。第一周目录 `/workspace/turbofan-audit-week1/` 的结果不会被本评测修改。

> **没有官方在线评分平台**。NASA / data.gov 只提供数据下载。本目录是课题唯一可比分数来源。

## 锁定配置（评测前写死）

见 `config/locked.json`：

| 项 | 值 | 说明 |
|---|---|---|
| 阈值 | 0.35 | 禁止评测中修改 |
| 场景 | drop_s12/s2/s3/s4/s7/s11/s15/s17/s20 | 与第一周预登记一致 |
| 数据集 | FD002, FD004 | 公开 C-MAPSS |
| **B** | **10** | **假设**（老师未给）。整次评测 reveal 成功次数上限 |
| **L_rate** | **0.02** | **假设**（老师未给）。场景超限 iff (R_s > 0.02) |
| 随机种子 | 20261217 | 基线与可复现比较 |

**B / L 是预登记假设，不是老师给定。所有版本必须用同一组，禁止为了分数好看而改。**

## 目录

- `public/`：给智能体看的告警差分与场景表（**无结局**）
- `labels/`：隐藏结局；仅 `RevealSession.reveal` 可揭开
- `frozen/`：第一周冻结拷贝（含带真值的统计，**仅计分器用**）
- `bench/`：协议、计分、运行入口
- `agents/`：智能体实现（含随机基线）
- `results/`：分数
- `selfcheck/`：隔离 / 超预算 / 重跑一致性自检

## 怎么跑基线

```bash
cd /workspace/turbofan-audit-bench
python3 -m bench.run --agent agents.baseline_random --out results/baseline_random.json
python3 selfcheck/run_selfcheck.py
```

## 智能体接口

模块需提供：

```python
def run(agent_input: dict, session) -> dict:
    # session.reveal(dataset, unit) -> 0/1
    # 超过 B 会抛 BudgetExceededError
    return {
      "scenarios": [
        {"dataset": "FD002", "scenario_id": "drop_s11",
         "decision": "超限",  # 或 未超限 / 证据不足
         "review_units": [43, 62]}
        # ... 每个 (dataset, scenario_id) 一条
      ]
    }
```

`agent_input` 含公开场景表、告警差分表、B、L_rate、N、种子等。**不要读取 `labels/` 或 `frozen/all_scenario_stats.json`。**

## 主指标

1. `n_correct_definite`：给出「超限/未超限」且与真值一致的场景数  
2. `dangerous_misjudge_rate`：真超限却判成未超限 的比例（越低越好）  
3. 辅：证据不足计数、误报超限、实际复核次数

## 怎么比较两版

```bash
python3 -m bench.run --agent agents.my_v2 --out results/my_v2.json \
  --compare results/baseline_random.json
```

规则（与 `测试平台.md` 一致）：

- **更好**：危险误判率不升高，且正确确定结论数增加；或危险误判下降且正确率不实质变差  
- **更差**：危险误判升高，或正确确定结论明显变少且无补偿  
- 必须同一 `config/locked.json`；未在本评测器上跑过的方向不得写成已测过

## 真值定义（计分器可见，智能体不可见）

\[
R_s = \frac{1}{N}\sum_i Y_i \cdot \mathbf{1}[A_{i0}=1, A_{is}=0]
\]

若 (R_s > L\_rate) 则场景真值为**超限**，否则**未超限**。

## 自检项

1. 公开输入不含结局字段  
2. 超过 B 的 `reveal` 失败  
3. 同一配置重跑基线结果一致  
