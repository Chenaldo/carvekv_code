# Offline LongBench on the school server

The server's Network is unreachable error occurs before model loading, while
requesting official `THUDM/LongBench/data.zip`. Use the same official archive
from the local verified Hub cache, without changing tasks or sample protocol.

Archive supplied as `LongBench_data.zip`, 108.65 MiB.
SHA256: `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`

Upload the archive and `rebuttal_offline_patch_20261109.zip` to the project root.
Extract the code patch only (do not extract the LongBench archive):

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
python -m zipfile -e rebuttal_offline_patch_20261109.zip .
sha256sum LongBench_data.zip
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path . --output-dir results/rebuttal_4090/inputs8k \
  --contexts 8192 --samples-per-task 24 \
  --source-samples experiments/decision_grade/configs/rebuttal_source_samples.json \
  --longbench-archive LongBench_data.zip
```

Every subsequent `prepare` command (including 16K/32K) needs the same
`--longbench-archive LongBench_data.zip`. `run` and `analyze` read frozen inputs
and do not need this argument. Keep both selected GPUs and the environment as
before. This patch changes only data input/provenance; no model algorithm or
GPU placement changes, so previously completed GPU smoke need not be repeated.

The archive SHA is stored in samples.json; input IDs and answers are checksummed.
The existing online data loader remains the default if no local path is given.
An explicit local path never contacts the Hub and fails if missing or invalid;
it does not fall back to another dataset. An already frozen manifest with
different parameters is rejected instead of overwritten.
