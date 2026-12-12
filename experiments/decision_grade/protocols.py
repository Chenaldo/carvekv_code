"""Resolved, immutable experiment-size presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb
from typing import Optional

TASKS = ("qasper", "hotpotqa", "gov_report", "qmsum", "passage_count",
         "passage_retrieval_en", "lcc", "repobench-p")
ALL_METHODS = ("full_cache", "carvekv", "hard_eviction", "single_l6",
               "single_l12", "fixed_ratio", "snapkv_mla_adapted", "streamingllm")
CONFIRMATORY_TASKS = ("qasper", "hotpotqa", "gov_report", "qmsum", "lcc",
                      "repobench-p")
CONFIRMATORY_METHODS = ("full_cache", "carvekv", "hard_eviction", "single_l6",
                        "single_l12", "snapkv_mla_adapted")
SYSTEM_METHODS = ("full_cache", "carvekv", "hard_eviction",
                  "snapkv_mla_adapted", "streamingllm")
FULL_SYSTEM_METHODS = ("full_cache", "carvekv", "hard_eviction", "single_l6",
                       "fixed_ratio", "snapkv_mla_adapted", "streamingllm")
LAYERS = (0, 1, 2, 4, 6, 8, 10, 12, 16, 20)


@dataclass(frozen=True)
class CrossLayerProtocol:
    preset: str
    count_per_domain: int
    layers: tuple[int, ...] = LAYERS
    window_size: int = 4096
    min_tokens: int = 2048
    score_queries: int = 512
    candidate_window_limit: Optional[int] = None

    @property
    def expected_records(self) -> int:
        return 2 * self.count_per_domain * comb(len(self.layers), 2)


@dataclass(frozen=True)
class LongBenchProtocol:
    preset: str
    samples_per_task: Optional[int]
    max_context_tokens: int = 8192
    tasks: tuple[str, ...] = TASKS
    methods: tuple[str, ...] = ALL_METHODS

    @property
    def expected_records(self) -> Optional[int]:
        if self.samples_per_task is None:
            return None
        return len(self.tasks) * self.samples_per_task * len(self.methods)


@dataclass(frozen=True)
class SuffixPPLProtocol:
    preset: str
    windows: int
    prefix_length: int
    suffix_length: int
    stride: int
    methods: tuple[str, ...]
    retained_ratio: float = 0.60

    @property
    def expected_records(self) -> int:
        return self.windows * len(self.methods)


@dataclass(frozen=True)
class SystemProtocol:
    preset: str
    context_lengths: tuple[int, ...]
    methods: tuple[str, ...]
    repetitions: int
    warmups: int
    decode_lengths: tuple[int, ...]

    @property
    def expected_records(self) -> int:
        return (len(self.context_lengths) * len(self.methods) * self.repetitions
                * len(self.decode_lengths))


def _preset(smoke: bool, calibration: bool, full_scale: bool,
            review_scale: bool = False) -> str:
    chosen = sum(bool(value) for value in (
        smoke, calibration, full_scale, review_scale,
    ))
    if chosen > 1:
        raise ValueError(
            "smoke, calibration, full_scale, and review_scale are mutually exclusive"
        )
    if smoke:
        return "smoke"
    if calibration:
        return "calibration"
    if full_scale:
        return "full_scale"
    if review_scale:
        return "review_scale"
    return "time_bounded"


def resolve_protocol(experiment: str, *, smoke: bool = False,
                     calibration: bool = False, full_scale: bool = False,
                     review_scale: bool = False):
    preset = _preset(smoke, calibration, full_scale, review_scale)
    if experiment == "cross_layer":
        values = {
            "smoke": (2, 16), "calibration": (4, 32),
            "time_bounded": (40, None), "full_scale": (300, None),
        }
        count, limit = values[preset]
        return CrossLayerProtocol(preset, count, candidate_window_limit=limit)
    if experiment == "longbench":
        if preset == "review_scale":
            return LongBenchProtocol(
                preset, 64, max_context_tokens=8192,
                tasks=CONFIRMATORY_TASKS, methods=CONFIRMATORY_METHODS,
            )
        if preset == "calibration":
            return LongBenchProtocol(preset, 2, methods=("full_cache", "carvekv"))
        samples = None if preset == "full_scale" else 2 if preset == "smoke" else 16
        max_context = 32768 if preset == "full_scale" else 4096 if preset == "smoke" else 8192
        return LongBenchProtocol(preset, samples, max_context_tokens=max_context)
    if experiment == "suffix_ppl":
        if preset == "smoke":
            return SuffixPPLProtocol(
                preset, 2, 512, 64, 64, ("full_cache", "carvekv"),
            )
        if preset == "calibration":
            return SuffixPPLProtocol(
                preset, 8, 2048, 256, 256, ("full_cache", "carvekv"),
            )
        if preset == "full_scale":
            return SuffixPPLProtocol(
                preset, 300, 4096, 512, 512, CONFIRMATORY_METHODS,
            )
        return SuffixPPLProtocol(
            preset, 100, 4096, 512, 512, CONFIRMATORY_METHODS,
        )
    if experiment == "system":
        if preset == "smoke":
            return SystemProtocol(preset, (512,), SYSTEM_METHODS, 2, 1, (8,))
        if preset == "calibration":
            return SystemProtocol(preset, (4096,), SYSTEM_METHODS, 2, 1, (128, 512))
        if preset == "full_scale":
            return SystemProtocol(preset, (4096, 8192, 16384, 32768),
                                  FULL_SYSTEM_METHODS, 30, 5, (128, 512))
        return SystemProtocol(preset, (4096, 16384), SYSTEM_METHODS, 30, 5, (128, 512))
    raise ValueError(f"unknown experiment: {experiment}")


def protocol_dict(protocol) -> dict:
    result = asdict(protocol)
    result["expected_records"] = protocol.expected_records
    return result


def protocol_metadata(protocol, *, seed: int, retained_ratio: float | None = None,
                      sample_selection: str | None = None) -> dict:
    """Return the resolved protocol plus run-defining evaluation metadata."""
    result = protocol_dict(protocol)
    result["seed"] = int(seed)
    if retained_ratio is not None:
        result["retained_ratio"] = float(retained_ratio)
    if sample_selection is not None:
        result["sample_selection"] = sample_selection
    return result
