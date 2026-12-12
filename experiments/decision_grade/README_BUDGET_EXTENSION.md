# LongBench 五档缓存预算扩展

使用原始 800 条 LongBench 样本池中尚未用于 `core48` 和上一轮 96 条留出验证的全部 320 条。每个任务 40 条，四个长度层各 10 条。这 320 条来自原始样本池，因此与原始 800 条主评测有重叠。

固定默认 CarveKV 和宽度 5 的 Smoothed SnapKV-style MLA。两种方法在同一批样本上配对比较，物理缓存保留率为 40%、50%、60%、70%、80%，输入上限 8192，沿用 BF16、贪心生成和任务指定的生成上限。分析以每档宏平均差值和未校正的配对 95% bootstrap 区间为准，按任务内样本配对重采样，八个任务等权。五档都报告，无论差值方向如何。

在已经跑过 `budget_tuning` 的学校服务器项目根目录解压更新包。准备阶段需要 `LongBench_data.zip`、`experiments/decision_grade/configs/rebuttal_source_samples.json`、`results/rebuttal_v2/inputs48/samples.json` 和 `results/rebuttal_v2/budget_tuning/holdout/samples.json`。数据包不在根目录时，可在 `prepare` 后加 `--archive /path/to/LongBench_data.zip`。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_budget_extension_code.zip .
python -m experiments.decision_grade.rebuttal_v2.budget_extension prepare
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

下例使用物理卡 0、1。根据 `nvidia-smi` 替换成两张空闲 4090 的实际编号。加载前每张卡至少需要 20 GiB 空闲显存。使用两卡分层放置，切分层为 14。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m experiments.decision_grade.rebuttal_v2.budget_extension run &&
python -m experiments.decision_grade.rebuttal_v2.budget_extension report
```

全量共 3,200 条生成记录，按上一轮确认实验约 10–11 秒/条估计，纯评测约 9–10 小时，预留 **10–13 小时**。中断后重跑 `run` 即可续跑；同一个预算目录同时只能运行一个进程。也可以只运行指定预算，例如 `run --budget 80`。指定预算跑完后继续运行完整 `run` 即可补齐其他预算。`report` 需要五档全部完成。

```bash
python -m json.tool results/rebuttal_v2/budget_extension/budget80/runtime.json
python -m zipfile -c rebuttal_budget_extension_results.zip results/rebuttal_v2/budget_extension
```

`summary.json` 包含每档两种方法的分数、差值、区间，以及正向点估计和区间完全高于零的预算数。它们是两个不同的指标。新队列单独报告，避免将探索队列和扩展队列合并后称为独立验证。
