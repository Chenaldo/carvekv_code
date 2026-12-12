import pytest

from experiments.decision_grade.protocols import protocol_metadata, resolve_protocol
from experiments.decision_grade.common import projected_remaining_seconds


def test_time_bounded_protocol_counts():
    cross = resolve_protocol("cross_layer")
    assert cross.count_per_domain == 40
    assert cross.expected_records == 3600

    longbench = resolve_protocol("longbench")
    assert longbench.samples_per_task == 16
    assert longbench.max_context_tokens == 8192
    assert len(longbench.tasks) == 8
    assert len(longbench.methods) == 8
    assert longbench.expected_records == 1024

    system = resolve_protocol("system")
    assert system.context_lengths == (4096, 16384)
    assert system.repetitions == 30
    assert system.warmups == 5
    assert system.decode_lengths == (128, 512)
    assert system.expected_records == 600


def test_review_scale_longbench_is_the_confirmatory_grid():
    protocol = resolve_protocol("longbench", review_scale=True)
    assert protocol.preset == "review_scale"
    assert protocol.tasks == (
        "qasper", "hotpotqa", "gov_report", "qmsum", "lcc", "repobench-p",
    )
    assert protocol.methods == (
        "full_cache", "carvekv", "hard_eviction", "single_l6", "single_l12",
        "snapkv_mla_adapted",
    )
    assert protocol.samples_per_task == 64
    assert protocol.max_context_tokens == 8192
    assert protocol.expected_records == 2304


def test_calibration_protocol_is_small_but_stratified():
    cross = resolve_protocol("cross_layer", calibration=True)
    assert cross.count_per_domain == 4
    longbench = resolve_protocol("longbench", calibration=True)
    assert longbench.samples_per_task == 2
    assert longbench.max_context_tokens == 8192
    assert longbench.methods == ("full_cache", "carvekv")
    system = resolve_protocol("system", calibration=True)
    assert system.context_lengths == (4096,)
    assert system.repetitions == 2
    assert system.warmups == 1


def test_full_scale_restores_previous_values():
    assert resolve_protocol("cross_layer", full_scale=True).count_per_domain == 300
    longbench=resolve_protocol("longbench", full_scale=True)
    assert longbench.samples_per_task is None
    assert longbench.max_context_tokens == 32768
    system = resolve_protocol("system", full_scale=True)
    assert system.context_lengths == (4096, 8192, 16384, 32768)
    assert len(system.methods) == 7


def test_smoke_has_highest_precedence_only_when_exclusive():
    assert resolve_protocol("cross_layer", smoke=True).count_per_domain == 2
    assert resolve_protocol("longbench", smoke=True).max_context_tokens == 4096
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_protocol("system", smoke=True, calibration=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_protocol("system", calibration=True, full_scale=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_protocol("longbench", smoke=True, review_scale=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_protocol("longbench", full_scale=True, review_scale=True)


def test_unknown_experiment_is_rejected():
    with pytest.raises(ValueError, match="unknown experiment"):
        resolve_protocol("other")


def test_runtime_projection_uses_observed_rate():
    assert projected_remaining_seconds(elapsed=100, completed=20, expected=50) == 150
    assert projected_remaining_seconds(elapsed=100, completed=0, expected=50) is None


def test_protocol_metadata_is_self_describing():
    result=protocol_metadata(resolve_protocol("longbench"),seed=2027,
                             retained_ratio=.60,sample_selection="rank_length_stratified")
    assert result["seed"]==2027
    assert result["retained_ratio"]==.60
    assert result["sample_selection"]=="rank_length_stratified"
