"""Audit baseline comparability before adding numerical paper results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import atomic_write_json


def compatibility_records() -> list[dict]:
    """Return the frozen compatibility audit for the current MLA project."""
    return [
        {
            "baseline": "snapkv_mla_adapted",
            "display_name": "SnapKV-style MLA adaptation",
            "implementation_kind": "in_house_adaptation",
            "official_implementation": False,
            "status": "runnable_in_tree",
            "mla_native": True,
            "same_model": True,
            "same_protocol": True,
            "physical_budget_comparable": True,
            "include_numeric_result": True,
            "source_url": "https://arxiv.org/abs/2404.14469",
            "reason": "Observation-window scoring is reimplemented over absorbed-content and decoupled-RoPE MLA logits; it is not official SnapKV code.",
        },
        {
            "baseline": "streamingllm",
            "display_name": "StreamingLLM-style eviction",
            "implementation_kind": "in_house_adaptation",
            "official_implementation": False,
            "status": "runnable_in_tree",
            "mla_native": True,
            "same_model": True,
            "same_protocol": True,
            "physical_budget_comparable": True,
            "include_numeric_result": True,
            "source_url": "https://arxiv.org/abs/2309.17453",
            "reason": "The sink-plus-recent retention policy is applied to the same physical MLA cache representation.",
        },
        {
            "baseline": "tail_hybrid_100",
            "display_name": "Tail-only soft CarveKV",
            "implementation_kind": "project_ablation",
            "official_implementation": False,
            "status": "runnable_in_tree",
            "mla_native": True,
            "same_model": True,
            "same_protocol": True,
            "physical_budget_comparable": True,
            "include_numeric_result": True,
            "source_url": "",
            "reason": "Internal ablation using exact final-window MLA attention with the same soft-eviction representation.",
        },
        {
            "baseline": "xkv",
            "display_name": "xKV",
            "implementation_kind": "official_external",
            "official_implementation": True,
            "status": "external_reproduction_required",
            "mla_native": True,
            "same_model": True,
            "same_protocol": False,
            "physical_budget_comparable": False,
            "include_numeric_result": False,
            "source_url": "https://github.com/abdelfattah-lab/xKV",
            "reason": "The official repository reports DeepSeek-Coder-V2 MLA support, but uses an external patched runtime and SVD factor-rank storage. A numerical comparison requires running that official environment and matching actual bytes rather than token-entry retention.",
        },
        {
            "baseline": "lca",
            "display_name": "LCA",
            "implementation_kind": "paper_only",
            "official_implementation": False,
            "status": "not_runnable_no_official_code",
            "mla_native": True,
            "same_model": True,
            "same_protocol": False,
            "physical_budget_comparable": False,
            "include_numeric_result": False,
            "source_url": "https://aclanthology.org/2026.acl-long.1176/",
            "reason": "LCA is MLA-native and reports DeepSeek-V2-Lite experiments, but no official executable implementation was located. Its grouped condensation and custom kernel cannot be reproduced fairly by relabeling CarveKV pooling.",
        },
    ]


def validate_compatibility_records(rows: list[dict]) -> None:
    names = [row["baseline"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("baseline compatibility records must be unique")
    for row in rows:
        if row["official_implementation"] and row["implementation_kind"] in {
            "in_house_adaptation", "project_ablation", "paper_only",
        }:
            raise ValueError(
                f"{row['baseline']} cannot be labeled as an official implementation"
            )
        if row["include_numeric_result"] and row["status"] != "runnable_in_tree":
            raise ValueError(
                f"{row['baseline']} cannot include a numeric result with status {row['status']}"
            )
        if row["official_implementation"] and not row["source_url"]:
            raise ValueError(f"official baseline {row['baseline']} requires a source URL")


def write_compatibility_report(output_dir: str | Path) -> list[dict]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = compatibility_records()
    validate_compatibility_records(rows)
    with (out / "table_baseline_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Baseline compatibility audit",
        "",
        "Numerical results are permitted only for rows marked `runnable_in_tree`.",
        "",
        "| Baseline | Status | Official code | MLA-native | Numeric result | Reason |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['display_name']} | `{row['status']}` | "
            f"{'yes' if row['official_implementation'] else 'no'} | "
            f"{'yes' if row['mla_native'] else 'no'} | "
            f"{'yes' if row['include_numeric_result'] else 'no'} | "
            f"{row['reason']} |"
        )
    (out / "baseline_compatibility.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    atomic_write_json(out / "baseline_compatibility.json", {"rows": rows})
    atomic_write_json(out / "paper_numbers.json", {
        "baseline_compatibility": {
            row["baseline"]: {
                "status": row["status"],
                "include_numeric_result": row["include_numeric_result"],
                "score": None,
            }
            for row in rows
        }
    })
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    write_compatibility_report(args.output_dir)
