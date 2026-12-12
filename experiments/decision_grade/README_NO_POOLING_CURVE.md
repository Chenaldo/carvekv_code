# 补齐 CarveKV 的五档预算曲线

沿用 `results/rebuttal_v2/no_pooling_confirm/` 冻结的 160 条样本，每任务 20 条，输入上限 8192 token。40% 复用已完成的逐样本记录。其余四档各运行锁定的 CarveKV 配置和 Smoothed SnapKV-style MLA。每档逐样本匹配物理缓存字节，沿用 BF16 和任务指定的贪心生成上限。

| 保留率 | CarveKV 配置 | 新增生成 |
| --- | --- | ---: |
| 40% | 不池化，复用已完成的确认实验 | 0 |
| 50% | 默认 | 320 |
| 60% | 三层委员会 `{8,12,16}` | 320 |
| 70% | 默认 | 320 |
| 80% | 默认 | 320 |

40% 已先行评估，这次是在同一批样本上补齐预算曲线。每档差值均为锁定版 CarveKV 减 Smoothed SnapKV，报告未校正的配对 95% 区间和八个任务的分数。40% 的默认版数据也随报告保留。

把 ZIP 上传到学校项目根目录。保留上一轮 `no_pooling_confirm` 的完整文件，包括 `source.json`、`inputs/samples.json` 和 `run40/`，以及生成这一批样本时所用的历史排除清单。将 `0,1` 替换为两张空闲 4090 的实际编号。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_no_pooling_curve_code.zip .
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
python -m experiments.decision_grade.rebuttal_v2.no_pooling_curve run &&
python -m experiments.decision_grade.rebuttal_v2.no_pooling_curve report
```

新增 1,280 次生成，按此前 10.5–12.7 秒/条约 3.7–4.5 小时，建议预留 4–5 小时。中断后重跑同一条命令即可续跑。也可使用 `run --budget 50` 单独跑一档，随后运行完整命令会跳过已完成记录。

跑完先回传 `results/rebuttal_v2/no_pooling_curve/summary.json`。完整核对所需结果可如下打包。

```bash
python -m zipfile -c rebuttal_no_pooling_curve_results.zip \
  results/rebuttal_v2/no_pooling_curve results/rebuttal_v2/no_pooling_confirm
```
