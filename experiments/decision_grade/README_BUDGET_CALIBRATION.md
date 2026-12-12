# CarveKV 按预算调参与独立验证

目标是在 40%、50%、60%、70%、80% 五档物理缓存预算下改善相对 Smoothed SnapKV-style MLA 的表现。每档领先是实验目标，最终由独立验证的配对差值决定。

| 保留率 | 在已评测的 320 条样本上新增的配置 |
| --- | --- |
| 40%、50%、60% | Pool 8 (`v2_pool8`)、固定 50/50 配额 (`routed_fixed_quota`) |
| 70% | Pool 8 |
| 80% | 不池化 (`routed_no_pooling`) |

每档复用 `budget_extension` 中的默认 CarveKV 和 Smoothed SnapKV 结果。候选的筛选宏平均分若比默认版高至少 0.25 分，就锁定得分最高的候选，否则保留默认。并列时按表内候选顺序选择。0.25 是筛选阈值，与统计显著性无关。独立验证按固定种子和数据集的长度字段分层抽取 320 条（每任务 40 条），排除原 800 条及本轮 16K/32K 长上下文评测的 ID。验证时同时报告默认版、锁定版和同物理预算的基线。如果某档锁定的是默认版，只生成一次。

在学校服务器项目根目录运行，沿用之前的 Python 环境和代码。需要保留 `results/rebuttal_v2/budget_extension/` 完整目录、`results/rebuttal_v2/code_long/samples.json`、`results/rebuttal_v2/natural16/samples.json` 和 `LongBench_data.zip`。归档放在其他位置时，给 `lock` 加 `--archive /path/to/LongBench_data.zip`。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_budget_calibration_code.zip .
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

将下面的 `0,1` 换成两张空闲 4090 的实际编号。加载前每张卡需有至少 20 GiB 空闲显存。先筛选，再锁定。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m experiments.decision_grade.rebuttal_v2.budget_calibration screen &&
python -m experiments.decision_grade.rebuttal_v2.budget_calibration lock
```

筛选 2,560 次生成，预计 8–11 小时。可以先用 `screen --budget 40` 跑 40%，再运行完整命令补齐其他预算。筛选完成后可先回传 `results/rebuttal_v2/budget_calibration/policy.json`，其中包含每档候选得分、锁定配置和两批样本的哈希。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m experiments.decision_grade.rebuttal_v2.budget_calibration confirm &&
python -m experiments.decision_grade.rebuttal_v2.budget_calibration report
```

独立验证共 3,200–4,800 次生成，取决于锁定版有几档与默认版不同，预计 10–17 小时。中断后重跑相同命令即可续跑。同一个预算的同一阶段目录同时只由一个进程写入。`report` 在五档均完成后输出逐档宏平均差值和未校正的配对 95% 区间。

```bash
python -m zipfile -c rebuttal_budget_calibration_results.zip results/rebuttal_v2/budget_calibration results/rebuttal_v2/budget_extension
```

回传该 ZIP，包含样本、运行清单、逐样本预测和汇总。若压缩包太大，可先回传 `policy.json`、`summary.json`，并保留逐样本记录备查。
