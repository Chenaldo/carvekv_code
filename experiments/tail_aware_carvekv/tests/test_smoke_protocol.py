import pytest

from experiments.tail_aware_carvekv.confirmatory_longbench import (
    parse_confirmatory_args,
)
from experiments.tail_aware_carvekv.smoke_longbench import (
    build_parser,
    resolve_run_protocol,
)
from experiments.tail_aware_carvekv.protocol import (
    ConfirmatoryProtocol,
    METHODS,
    TASKS,
    SmokeProtocol,
    exclusion_ids_from_manifest,
    filter_excluded_records,
    session_limit_reached,
)


def test_smoke_grid_covers_eight_longbench_tasks():
    protocol = SmokeProtocol()
    assert TASKS == (
        "qasper",
        "hotpotqa",
        "gov_report",
        "qmsum",
        "passage_count",
        "passage_retrieval_en",
        "lcc",
        "repobench-p",
    )
    assert METHODS == (
        "full_cache",
        "snapkv_mla_adapted",
        "tail_hybrid_100",
        "effective_support_routed",
    )
    assert protocol.samples_per_task == 4
    assert len(METHODS) == 4
    assert protocol.expected_records == 128
    assert protocol.max_context_tokens == 8192


def test_session_limit_is_per_invocation_and_disabled_by_nonpositive_value():
    assert not session_limit_reached(100.0, 100.0, 0.0)
    assert not session_limit_reached(100.0, 100.0, -1.0)
    assert not session_limit_reached(100.0, 159.9, 1.0)
    assert session_limit_reached(100.0, 160.0, 1.0)


def test_confirmatory_grid_uses_24_examples_for_all_eight_tasks():
    protocol = ConfirmatoryProtocol()

    assert protocol.samples_per_task == 24
    assert protocol.expected_records == 768
    assert protocol.max_runtime_minutes == 75.0


def test_confirmatory_exclusion_removes_every_smoke_sample():
    manifest = {
        "samples": [
            {"task": task, "_id": f"{task}-seen"}
            for task in TASKS
        ]
    }
    excluded = exclusion_ids_from_manifest(manifest, TASKS)
    records = {
        task: [
            {"_id": f"{task}-seen", "length": 10},
            {"_id": f"{task}-new", "length": 20},
        ]
        for task in TASKS
    }

    unseen = filter_excluded_records(records, excluded)

    assert all(
        [row["_id"] for row in unseen[task]] == [f"{task}-new"]
        for task in TASKS
    )


def test_confirmatory_exclusion_requires_every_task():
    with pytest.raises(ValueError, match="missing tasks"):
        exclusion_ids_from_manifest(
            {"samples": [{"task": TASKS[0], "_id": "seen"}]}, TASKS
        )


def test_confirmatory_cli_has_frozen_bounded_defaults():
    args = parse_confirmatory_args(
        [
            "--output-dir",
            "confirmatory-output",
            "--exclude-samples-json",
            "smoke-output/samples.json",
        ]
    )

    assert args.samples_per_task == 24
    assert args.seed == 2028
    assert args.max_runtime_minutes == 75.0


def test_confirmatory_cli_requires_smoke_manifest():
    with pytest.raises(SystemExit):
        parse_confirmatory_args(["--output-dir", "confirmatory-output"])


def test_expanded_cli_can_select_100_examples_methods_and_context_cap():
    args = build_parser().parse_args([
        "--output-dir", "expanded-output",
        "--samples-per-task", "100",
        "--tasks", "qasper", "gov_report",
        "--methods", "full_cache", "effective_support_routed",
        "--max-context-tokens", "32768",
    ])
    protocol = resolve_run_protocol(args)

    assert protocol.samples_per_task == 100
    assert protocol.tasks == ("qasper", "gov_report")
    assert protocol.methods == ("full_cache", "effective_support_routed")
    assert protocol.max_context_tokens == 32768
    assert protocol.expected_records == 400


def test_expanded_cli_supports_complete_task_splits():
    args = build_parser().parse_args([
        "--output-dir", "expanded-output",
        "--all-samples",
    ])
    protocol = resolve_run_protocol(args)
    assert protocol.samples_per_task is None
    assert protocol.expected_records is None
