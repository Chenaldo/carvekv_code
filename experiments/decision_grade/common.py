"""Shared CLI, provenance, checkpoint, and model-loading utilities."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import traceback
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import DEFAULT_HF_ENDPOINT


def projected_remaining_seconds(*, elapsed: float, completed: int, expected: int):
    if completed <= 0:
        return None
    return max(0.0, float(elapsed) / completed * (expected - completed))


class RuntimeTracker:
    def __init__(self, path: str | Path, *, preset: str, expected: int,
                 initial_completed: int = 0,
                 session_started_monotonic: float | None = None,
                 run_started_at: str | None = None):
        self.path = Path(path)
        self.preset = preset
        self.expected = int(expected)
        self.initial_completed = int(initial_completed)
        self.started_monotonic = (time.perf_counter() if session_started_monotonic is None
                                  else float(session_started_monotonic))
        self.started_utc = run_started_at or datetime.now(timezone.utc).isoformat()
        self.base_elapsed = 0.0
        if self.path.exists():
            previous = json.loads(self.path.read_text(encoding="utf-8"))
            if previous.get("preset") != preset or int(previous.get("expected_records", expected)) != self.expected:
                raise ValueError("existing runtime metadata has a different protocol")
            self.base_elapsed = float(previous.get("elapsed_wall_seconds", 0.0))
            self.started_utc = previous.get("run_started_at") or self.started_utc

    def update(self, completed: int, *, finished: bool = False) -> dict[str, Any]:
        elapsed = self.base_elapsed + time.perf_counter() - self.started_monotonic
        projected = projected_remaining_seconds(
            elapsed=elapsed, completed=int(completed), expected=self.expected,
        )
        session_completed = max(0, int(completed) - self.initial_completed)
        record = {
            "preset": self.preset, "run_started_at": self.started_utc,
            "run_finished_at": datetime.now(timezone.utc).isoformat() if finished else None,
            "elapsed_wall_seconds": elapsed, "completed_records": int(completed),
            "expected_records": self.expected,
            "mean_seconds_per_record": elapsed / int(completed) if completed else None,
            "session_new_records": session_completed,
            "projected_remaining_seconds": projected,
        }
        atomic_write_json(self.path, record)
        return record


def set_hf_endpoint(endpoint: str | None = None) -> str:
    resolved = endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT
    os.environ["HF_ENDPOINT"] = resolved
    return resolved


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_metadata(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8",
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")) if run("rev-parse", "HEAD") != "unavailable" else None,
    }


def collect_environment(repo: str | Path = ".") -> dict[str, Any]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for module_name in ("torch", "transformers", "datasets", "numpy", "scipy"):
        try:
            module = __import__(module_name)
            versions[module_name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            versions[module_name] = "not-installed"

    gpu: dict[str, Any] = {"available": False}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "total_memory_bytes": int(props.total_memory),
                "device_count": int(torch.cuda.device_count()),
                "cuda": str(torch.version.cuda),
            }
    except ImportError:
        pass
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "argv": sys.argv,
        "versions": versions,
        "gpu": gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git": _git_metadata(Path(repo).resolve()),
    }


def atomic_write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_or_validate_manifest(path: str | Path, value: dict[str, Any], *, resume: bool) -> None:
    destination = Path(path)
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        current = json.loads(json.dumps(value, ensure_ascii=False))
        if not resume:
            raise FileExistsError(f"run directory already contains {destination.name}")
        if previous.get("parameters") != current.get("parameters"):
            raise ValueError("existing run manifest has different parameters; use a new output directory")
        if previous.get("protocol") != current.get("protocol"):
            raise ValueError("existing run manifest has a different resolved protocol; use a new output directory")
        return
    atomic_write_json(destination, value)


class JsonlStore:
    """Append-only JSONL store with deterministic duplicate suppression."""

    def __init__(self, path: str | Path, *, key_fields: Iterable[str], resume: bool = True):
        self.path = Path(path)
        self.key_fields = tuple(key_fields)
        if not self.key_fields:
            raise ValueError("key_fields must not be empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[tuple[Any, ...]] = set()
        if self.path.exists() and not resume and self.path.stat().st_size:
            raise FileExistsError(f"checkpoint already exists: {self.path}")
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        self._keys.add(self.key(json.loads(line)))
                    except (json.JSONDecodeError, KeyError) as exc:
                        raise ValueError(f"invalid checkpoint line {line_number} in {self.path}") from exc

    def key(self, record: dict[str, Any]) -> tuple[Any, ...]:
        missing = [field for field in self.key_fields if field not in record]
        if missing:
            raise KeyError(", ".join(missing))
        return tuple(record[field] for field in self.key_fields)

    def contains(self, record: dict[str, Any]) -> bool:
        return self.key(record) in self._keys

    def append(self, record: dict[str, Any]) -> bool:
        key = self.key(record)
        if key in self._keys:
            return False
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._keys.add(key)
        return True

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]


def record_failure(path: str | Path, *, key: dict[str, Any], exc: BaseException) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **key,
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "traceback": "".join(traceback.format_exception(exc)),
    }
    with destination.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def failure_counts(path: str | Path, *, key_fields: Iterable[str],
                   successful_keys: set[tuple[Any, ...]]) -> dict[str, int]:
    """Separate historical failed attempts from still-unresolved conditions."""
    destination = Path(path)
    if not destination.exists():
        return {"historical_failure_count": 0, "failure_count": 0}
    records = [
        json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failed_keys = {
        tuple(record[field] for field in key_fields)
        for record in records
    }
    return {
        "historical_failure_count": len(records),
        "failure_count": len(failed_keys - successful_keys),
    }


def resolve_dtype(name: str):
    import torch
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {name}") from exc


def align_tokenizer_context_limit(tokenizer, config) -> None:
    """Use the model's RoPE-supported limit instead of stale tokenizer metadata."""
    maximum = getattr(config, "max_position_embeddings", None)
    if maximum is not None:
        tokenizer.model_max_length = int(maximum)


def load_local_model(model_path: str | Path, *, dtype: str = "bf16", device: str = "cuda",
                     device_map: str | None = None, split_layer: int = 14):
    import torch
    from transformers import AutoTokenizer
    path = str(Path(model_path).resolve())
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    # Load the instrumented source explicitly.  The checkpoint's historical
    # ``auto_map`` points at modeling_deepseek_test.py and would silently bypass
    # the experiment hooks in modeling_deepseek.py.
    if path not in sys.path:
        sys.path.insert(0, path)
    from configuration_deepseek import DeepseekV2Config
    from modeling_deepseek import DeepseekV2ForCausalLM
    config = DeepseekV2Config.from_pretrained(path)
    align_tokenizer_context_limit(tokenizer, config)
    placement = {"": device}
    if device_map is not None:
        from .multigpu import layer_device_map, require_two_gpus
        if device_map != "two_gpu" or device not in ("cuda", "cuda:0"):
            raise ValueError("two_gpu uses logical cuda:0 as the input device")
        require_two_gpus()
        if config.tie_word_embeddings:
            raise ValueError("two_gpu placement requires untied embedding/output weights")
        config._attn_implementation = "eager"
        placement = layer_device_map(config.num_hidden_layers, split_layer)
    model = DeepseekV2ForCausalLM.from_pretrained(
        path, config=config, dtype=resolve_dtype(dtype),
        device_map=placement, low_cpu_mem_usage=True,
    ).eval()
    if device_map is not None:
        for name, expected in placement.items():
            module = model.get_submodule(name)
            if any(p.device != torch.device(expected) for p in module.parameters()):
                raise RuntimeError(f"model placement does not match requested map at {name}")
    return model, tokenizer


def add_common_arguments(parser: argparse.ArgumentParser, *, default_dtype: str = "bf16",
                         include_review_scale: bool = False) -> None:
    parser.add_argument("--model-path", default=".", help="Local DeepSeek-Coder-V2-Lite checkpoint")
    parser.add_argument("--output-dir", required=True, help="Run output directory")
    parser.add_argument("--hf-endpoint", default=None, help=f"HF endpoint (default: HF_ENDPOINT or {DEFAULT_HF_ENDPOINT})")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default=default_dtype)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--smoke-test", action="store_true")
    preset.add_argument("--calibration", action="store_true")
    preset.add_argument("--full-scale", action="store_true")
    if include_review_scale:
        preset.add_argument(
            "--review-scale", action="store_true",
            help="Run the confirmatory single-GPU review protocol",
        )
