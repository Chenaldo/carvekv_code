# CarveKV 40% 预算的局部上下文实验

复用 `results/rebuttal_v2/budget_extension/` 中的原 320 条开发样本和两种参考方法的完整输出。在相同的逐样本物理缓存预算、模型和解码设置下，只补跑两个变体。

| 变体 | 改动 |
| --- | --- |
| `carvekv_tail_smooth5` | 只在尾部配额内部选择 token 时，用宽度 5 的局部平均替代原始排序分。窗口限于中间候选区域。有效支持度、尾部名额、全局排序与 super-token 权重仍使用原分数。 |
| `carvekv_recent128` | 固定保护的最近 token 从 16 增至 128，并在相同物理预算内重新分配中间区名额。 |

在学校服务器项目根目录执行。沿用此前的虚拟环境、模型和完整的旧 40% 结果。将 `0,1` 改为两张空闲 4090 的物理编号。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_budget_local_context_code.zip .
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
python -m experiments.decision_grade.rebuttal_v2.budget_local_context run &&
python -m experiments.decision_grade.rebuttal_v2.budget_local_context report
```

新增 640 条生成记录。按此前 10.5 秒/条估计约 1 小时 52 分，建议预留 2–2.5 小时。中断后重跑同样的命令即可续跑。报告会核对实际缓存字节和输入，列出各方法宏平均分、配对差值和未校正的 95% 区间。

```bash
python -m zipfile -c rebuttal_budget_local_context_results.zip results/rebuttal_v2/budget_local_context
```

回传压缩包，或先发该目录下的 `comparison40.json`。筛选结果来自开发样本。如果候选比默认版高至少 0.5 分，可再锁定一版到未用过的样本上做确认。
