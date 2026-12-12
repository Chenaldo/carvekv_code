import pytest
import torch
from types import SimpleNamespace

from experiments.decision_grade.fair_system_comparison import (
    FairSystemProtocol,
    build_parser,
    cache_bytes,
    final_token_logits_only,
    latency_metrics,
    manifest_protocol,
    method_order,
    summarize,
    validate_grid,
    validate_paired_physical_bytes,
)


def test_protocol_is_frozen_to_the_approved_grid():
    protocol = FairSystemProtocol()
    assert protocol.context_lengths == (8192, 16384, 32768)
    assert protocol.methods == (
        "effective_support_routed",
        "snapkv_mla_adapted",
    )
    assert protocol.retained_ratio == pytest.approx(0.60)
    assert protocol.generation_tokens == 512
    assert protocol.warmups == 5
    assert protocol.repetitions == 30
    assert protocol.score_queries == 512
    assert protocol.expected_records == 180


def test_cli_can_run_only_h2o_without_rerunning_completed_methods():
    args = build_parser().parse_args(
        ["--output-dir", "unused", "--methods", "h2o_mla_adapted"]
    )
    protocol = FairSystemProtocol(methods=tuple(args.methods))
    assert protocol.methods == ("h2o_mla_adapted",)
    assert protocol.expected_records == 90


def test_manifest_protocol_freezes_the_gpu_identity():
    resolved = manifest_protocol(FairSystemProtocol(), "GPU-deadbeef")
    assert resolved["gpu_uuid"] == "GPU-deadbeef"
    assert resolved["retained_ratio"] == pytest.approx(0.60)


def test_method_order_is_deterministic_and_balanced_over_repetitions():
    protocol = FairSystemProtocol()
    orders = [method_order(protocol.methods, repetition, 2027) for repetition in range(30)]
    assert all(set(order) == set(protocol.methods) for order in orders)
    assert orders == [method_order(protocol.methods, repetition, 2027) for repetition in range(30)]
    assert {order[0] for order in orders} == set(protocol.methods)


def test_grid_requires_one_record_per_context_repetition_and_method():
    protocol = FairSystemProtocol(context_lengths=(8192,), repetitions=2, warmups=0)
    records = [
        {
            "context_length": 8192,
            "repetition": repetition,
            "method": method,
            "physical_cache_bytes": 100,
        }
        for repetition in range(2)
        for method in protocol.methods
    ]
    assert validate_grid(records, protocol) == 4
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_grid(records[:-1], protocol)
    with pytest.raises(RuntimeError, match="duplicate"):
        validate_grid(records + [records[0]], protocol)


def test_paired_methods_must_have_identical_actual_cache_bytes():
    protocol = FairSystemProtocol(context_lengths=(8192,), repetitions=1, warmups=0)
    records = [
        {
            "context_length": 8192,
            "repetition": 0,
            "method": method,
            "physical_cache_bytes": 123456,
        }
        for method in protocol.methods
    ]
    validate_paired_physical_bytes(records, protocol)
    records[1]["physical_cache_bytes"] += 2
    with pytest.raises(RuntimeError, match="physical cache bytes differ"):
        validate_paired_physical_bytes(records, protocol)


def test_latency_accounting_excludes_first_token_from_decode():
    row = latency_metrics(
        ttft_gpu_seconds=2.0,
        ttft_wall_seconds=2.1,
        decode_gpu_seconds=5.11,
        decode_wall_seconds=5.2,
        generation_tokens=512,
    )
    assert row["decode_measured_tokens"] == 511
    assert row["decode_tokens_per_second"] == pytest.approx(100.0)
    assert row["end_to_end_gpu_seconds"] == pytest.approx(7.11)
    assert row["end_to_end_wall_seconds"] == pytest.approx(7.3)


def test_final_token_projection_only_projects_one_position():
    model = SimpleNamespace(lm_head=torch.nn.Linear(4, 3, bias=False))
    hidden = torch.ones(1, 32768, 4)
    with final_token_logits_only(model):
        assert model.lm_head(hidden).shape == (1, 1, 3)
    assert model.lm_head(hidden[:, :2]).shape == (1, 2, 3)


def test_cache_bytes_sums_actual_dynamic_cache_tensors():
    key = torch.zeros(1, 1, 5, 3, dtype=torch.bfloat16)
    value = torch.zeros(1, 1, 5, 2, dtype=torch.bfloat16)
    cache = SimpleNamespace(key_cache=[key], value_cache=[value])
    assert cache_bytes(cache) == (key.numel() + value.numel()) * 2


def test_summary_contains_required_absolute_metrics_and_paired_deltas(tmp_path):
    protocol = FairSystemProtocol(context_lengths=(8192,), repetitions=2, warmups=0)
    metric_names = (
        "prefill_gpu_seconds",
        "ttft_gpu_seconds",
        "ttft_wall_seconds",
        "decode_gpu_seconds",
        "decode_wall_seconds",
        "decode_tokens_per_second",
        "end_to_end_gpu_seconds",
        "end_to_end_wall_seconds",
        "prefill_peak_allocated_bytes",
        "prefill_incremental_peak_bytes",
        "trajectory_peak_allocated_bytes",
        "trajectory_incremental_peak_bytes",
        "physical_cache_bytes",
    )
    records = []
    for repetition in range(2):
        for method_index, method in enumerate(protocol.methods):
            row = {
                "context_length": 8192,
                "repetition": repetition,
                "method": method,
                "physical_cache_bytes": 1000,
            }
            row.update({name: 10.0 + repetition + method_index for name in metric_names})
            row["physical_cache_bytes"] = 1000
            records.append(row)

    summarize(tmp_path, records, protocol, seed=2027)

    import json
    rows = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["rows"]
    absolute = {row["metric"] for row in rows if row["comparison"] == "absolute"}
    paired = {
        row["metric"]
        for row in rows
        if row["comparison"] == "paired_carvekv_minus_snapkv_mla_adapted"
    }
    assert set(metric_names) <= absolute
    assert set(metric_names) <= paired
    assert (tmp_path / "summary.csv").exists()


def test_summary_supports_single_h2o_run_without_paired_rows(tmp_path):
    protocol = FairSystemProtocol(
        context_lengths=(8192,),
        methods=("h2o_mla_adapted",),
        repetitions=1,
        warmups=0,
    )
    record = {
        "context_length": 8192,
        "repetition": 0,
        "method": "h2o_mla_adapted",
        **{metric: 1.0 for metric in (
            "prefill_gpu_seconds",
            "ttft_gpu_seconds",
            "ttft_wall_seconds",
            "decode_gpu_seconds",
            "decode_wall_seconds",
            "decode_tokens_per_second",
            "end_to_end_gpu_seconds",
            "end_to_end_wall_seconds",
            "prefill_peak_allocated_bytes",
            "prefill_incremental_peak_bytes",
            "trajectory_peak_allocated_bytes",
            "trajectory_incremental_peak_bytes",
            "physical_cache_bytes",
        )},
    }
    summarize(tmp_path, [record], protocol, seed=2027)
    import json
    rows = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["rows"]
    assert rows
    assert {row["comparison"] for row in rows} == {"absolute"}
