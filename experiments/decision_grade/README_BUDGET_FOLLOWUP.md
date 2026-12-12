# CarveKV 两档后续实验

40% 在已有的 320 条开发样本上新增一组。尾部配额取原配额和 `floor(0.75 × 中间原始 token 保留名额)` 的较小值。池化、其余路由参数和每条输入的物理预算沿用默认配置。与已有的默认版和 Smoothed SnapKV 做配对比较。

60% 在前次确认的 160 条样本上补默认五层委员会 `{4,6,8,12,16}`，与已有三层委员会 `{8,12,16}` 和 Smoothed SnapKV 做逐条比较。这 160 条已用于上一轮确认，此次是同批样本上的补充消融。

在原项目根目录解压更新包，沿用之前跑实验的虚拟环境。保留原来的 `results/rebuttal_v2/budget_extension/` 和 `results/rebuttal_v2/budget_calibration_compact/`，以及生成样本时使用的原始样本池清单和长上下文评测样本清单。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_budget_followup_code.zip .
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
python -m experiments.decision_grade.rebuttal_v2.budget_followup run --budget 40 &&
python -m experiments.decision_grade.rebuttal_v2.budget_followup report --budget 40 &&
python -m experiments.decision_grade.rebuttal_v2.budget_followup run --budget 60 &&
python -m experiments.decision_grade.rebuttal_v2.budget_followup report --budget 60
```

将 `0,1` 改成两张空闲卡的实际编号。预计新增 480 条生成，按历史速度约 1.4–1.7 小时，建议预留 2 小时。中断后重跑原命令续跑。报告核查方法配置、样本清单和实测物理缓存字节，输出各对比的宏平均差值、未校正的配对 95% 区间及分任务差值。

```bash
python -m zipfile -c rebuttal_budget_followup_results.zip results/rebuttal_v2/budget_followup
```

回传这个 ZIP，或先回传其中的 `comparison40.json` 和 `comparison60.json`。
