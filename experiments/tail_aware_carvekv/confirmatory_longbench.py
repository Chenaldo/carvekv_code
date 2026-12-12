"""Pre-specified unseen-sample LongBench confirmation for routed CarveKV."""

from __future__ import annotations

import argparse

from experiments.tail_aware_carvekv.protocol import ConfirmatoryProtocol
from experiments.tail_aware_carvekv.smoke_longbench import build_parser, run


def build_confirmatory_parser() -> argparse.ArgumentParser:
    protocol = ConfirmatoryProtocol()
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(
        samples_per_task=protocol.samples_per_task,
        max_runtime_minutes=protocol.max_runtime_minutes,
        seed=2028,
    )
    return parser


def parse_confirmatory_args(argv=None) -> argparse.Namespace:
    parser = build_confirmatory_parser()
    args = parser.parse_args(argv)
    if args.exclude_samples_json is None:
        parser.error("--exclude-samples-json is required for an unseen confirmatory run")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_confirmatory_args()))
