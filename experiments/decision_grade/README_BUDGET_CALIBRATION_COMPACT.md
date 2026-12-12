# CarveKV 双卡精简调参

根据 320 条扩展评测，40% 和 60% 是主要调参点。40% 在同一 320 条样本上比较 Pool 8 和固定 50/50 配额。60% 比较三层委员会 `{8,12,16}`。两档均复用默认 CarveKV 和 Smoothed SnapKV 的旧记录。候选比默认版高至少 0.25 个宏平均分才切换配置。50%、70%、80% 沿用默认版。

锁定后在新抽取的 160 条上运行五档，每个任务 20 条，按长度分成四层。排除原 800 条、16K/32K 评测和服务器上已有的完整调参验证样本。每档运行锁定的 CarveKV 和同预算的 Smoothed SnapKV。若某档锁定的是变体，该档默认版的结果来自旧队列，不能与新队列分数直接相减。报告保留五档的配对差值及未校正的 95% 区间。

把更新包上传到学校项目根目录。需要此前的 `budget_extension` 完整结果、`code_long/samples.json`、`natural16/samples.json` 和 `LongBench_data.zip`。数据包在别处时给 `lock` 加 `--archive /path/to/LongBench_data.zip`。

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_budget_calibration_compact_code.zip .
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

将 `0,1` 换成两张空闲 4090 的物理编号，加载前每卡至少留出 20 GiB。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m experiments.decision_grade.rebuttal_v2.budget_calibration_compact screen &&
python -m experiments.decision_grade.rebuttal_v2.budget_calibration_compact lock
```

筛选新增 960 条生成记录，按 10–11 秒/条约 2.7–3.0 小时。锁定后可先回传 `results/rebuttal_v2/budget_calibration_compact/policy.json`。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m experiments.decision_grade.rebuttal_v2.budget_calibration_compact confirm &&
python -m experiments.decision_grade.rebuttal_v2.budget_calibration_compact report
```

五档验证新增 1,600 条生成记录，约 4.4–4.9 小时。合计预留约 8–10 小时，实际速度取决于生成长度和服务器状态。中断后重跑同一命令即可续跑。若旧版调参已完成 `screen40`，可以复制该目录至新输出目录以复用记录，前提是清单中方法依次为 `v2_pool8`、`routed_fixed_quota`，且仍使用同一份 320 条输入和代码。

```bash
python -m zipfile -c rebuttal_budget_calibration_compact_results.zip results/rebuttal_v2/budget_calibration_compact
```

回传该 ZIP。若需复核筛选阶段的配对差值，再附上旧的 `budget_extension` 结果包。
