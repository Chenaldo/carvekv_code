"""Frozen configuration for the bounded Tail-Aware CarveKV smoke test."""

from dataclasses import dataclass
from typing import Optional


TASKS = (
    "qasper",
    "hotpotqa",
    "gov_report",
    "qmsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
)
METHODS = (
    "full_cache",
    "snapkv_mla_adapted",
    "tail_hybrid_100",
    "effective_support_routed",
)


@dataclass(frozen=True)
class SmokeProtocol:
    samples_per_task: Optional[int] = 4
    max_context_tokens: int = 8192
    tasks: tuple[str, ...] = TASKS
    methods: tuple[str, ...] = METHODS

    @property
    def expected_records(self) -> Optional[int]:
        if self.samples_per_task is None:
            return None
        return len(self.tasks) * self.samples_per_task * len(self.methods)


@dataclass(frozen=True)
class ConfirmatoryProtocol(SmokeProtocol):
    samples_per_task: int = 24
    max_runtime_minutes: float = 75.0


def exclusion_ids_from_manifest(
    manifest: dict, tasks: tuple[str, ...] = TASKS
) -> dict[str, frozenset[str]]:
    """Read the exact per-task sample IDs that a confirmatory run must exclude."""
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("exclusion manifest must contain a samples list")
    excluded = {
        task: frozenset(
            str(row["_id"])
            for row in samples
            if row.get("task") == task and "_id" in row
        )
        for task in tasks
    }
    missing_tasks = [task for task, ids in excluded.items() if not ids]
    if missing_tasks:
        raise ValueError(
            "exclusion manifest is missing tasks: " + ", ".join(missing_tasks)
        )
    return excluded


def filter_excluded_records(
    records_by_task: dict[str, list[dict]],
    excluded_ids: dict[str, frozenset[str]],
) -> dict[str, list[dict]]:
    """Remove all smoke samples and reject stale or unrelated manifests."""
    filtered = {}
    for task, records in records_by_task.items():
        available = {
            str(row.get("_id", index)) for index, row in enumerate(records)
        }
        missing = excluded_ids[task] - available
        if missing:
            raise ValueError(
                f"excluded LongBench IDs are missing for {task}: {sorted(missing)}"
            )
        filtered[task] = [
            row
            for index, row in enumerate(records)
            if str(row.get("_id", index)) not in excluded_ids[task]
        ]
    return filtered


def session_limit_reached(started: float, now: float, max_minutes: float) -> bool:
    """Return whether this invocation has consumed its enabled time limit."""
    return max_minutes > 0.0 and (now - started) >= max_minutes * 60.0
