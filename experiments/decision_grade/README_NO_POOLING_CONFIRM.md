# CarveKV 不池化的 40% 预算独立复测

从原始 LongBench 数据包中按任务与长度冻结 160 条样本，每任务 20 条，四个长度层各 5 条。排除原 800 条样本池、16K/32K 评测、上一轮精简验证和已存在的完整调参验证样本。固定比较 `effective_support_routed`、`routed_no_pooling` 和 `snapkv_mla_smoothed`，逐样本匹配 40% 物理缓存预算。输入上限 8192 token，沿用 BF16 和任务指定的贪心生成长度。

在学校服务器项目根目录解压更新包。沿用原虚拟环境和模型，保留 `results/rebuttal_v2/budget_calibration_compact/fresh/samples.json`、`results/rebuttal_v2/natural16/samples.json` 和 `results/rebuttal_v2/code_long/samples.json`。默认数据包为 `LongBench_data.zip`，若在其他位置可给 `prepare` 加 `--archive /path/to/LongBench_data.zip`。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_no_pooling_confirm_code.zip .
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

python -m experiments.decision_grade.rebuttal_v2.no_pooling_confirm prepare &&
python -m experiments.decision_grade.rebuttal_v2.no_pooling_confirm run &&
python -m experiments.decision_grade.rebuttal_v2.no_pooling_confirm report
```

将 `0,1` 替换为两张空闲 4090 的物理编号。480 次生成预计约 1.4 小时，预留 1.5–2 小时。中断后重跑同样的命令即可续跑。`summary.json` 包含分任务分数、宏平均分和三组未校正的配对 95% 置信区间。这一轮用来确认开发样本上的改善和基线差距。

```bash
python -m zipfile -c rebuttal_no_pooling_confirm_results.zip results/rebuttal_v2/no_pooling_confirm
```

回传该 ZIP，或先回传 `results/rebuttal_v2/no_pooling_confirm/summary.json`。
