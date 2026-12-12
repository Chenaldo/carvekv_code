"""Dataset loading and deterministic token-window preparation."""

from __future__ import annotations

import random
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from .common import atomic_write_json
from typing import Iterable


def deterministic_suffix_windows(
    records: Iterable[dict], tokenizer, *, text_field: str, domain: str,
    count: int, prefix_length: int, suffix_length: int, stride: int,
) -> list[dict]:
    """Build deterministic contiguous prefix/suffix windows from a token stream."""
    if min(count, prefix_length, suffix_length, stride) < 1:
        raise ValueError("window count and lengths must be positive")
    total = prefix_length + suffix_length
    required = (count - 1) * stride + total
    token_stream: list[int] = []
    source_records = 0
    for record in records:
        text = record.get(text_field) or ""
        if not text.strip():
            continue
        token_stream.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
        source_records += 1
        if len(token_stream) >= required:
            break
    if len(token_stream) < required:
        raise ValueError(
            f"dataset yielded {len(token_stream)} tokens; {required} are required"
        )
    windows = []
    for index in range(count):
        offset = index * stride
        ids = token_stream[offset:offset + total]
        digest = hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        windows.append({
            "window_id": f"{domain}-{index:04d}-{offset}-{digest[:12]}",
            "domain": domain,
            "offset": offset,
            "prefix_ids": ids[:prefix_length],
            "suffix_ids": ids[prefix_length:],
            "token_sha256": digest,
            "source_records_scanned": source_records,
        })
    return windows


def deterministic_windows(
    records: Iterable[dict], tokenizer, *, text_field: str, domain: str,
    window_size: int = 4096, min_tokens: int = 2048, count: int = 300,
    seed: int = 2027, candidate_window_limit: int | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    buffer: list[int] = []
    selected: list[dict] = []
    offset = 0
    eligible = 0
    stopped_early = False
    for record in records:
        text = record.get(text_field) or ""
        if text.strip():
            buffer.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
        while len(buffer) >= window_size:
            if candidate_window_limit is not None and eligible >= candidate_window_limit:
                stopped_early = True
                break
            ids = buffer[:window_size]
            del buffer[:window_size]
            item = {"domain": domain, "offset": offset, "token_ids": ids}
            offset += window_size
            eligible += 1
            if len(selected) < count:
                selected.append(item)
            else:
                replacement = rng.randrange(eligible)
                if replacement < count:
                    selected[replacement] = item
        if stopped_early:
            break
    selected.sort(key=lambda item: item["offset"])
    for index, item in enumerate(selected):
        item["sample_id"] = f"{domain}-{index:04d}-{item['offset']}"
        item["sampling_scope"] = "bounded_candidate_pool" if stopped_early else "full_corpus_scan"
    return selected


def load_persistence_windows(tokenizer, *, count_per_domain=300, seed=2027,
                             window_size=4096, min_tokens=2048,
                             candidate_window_limit=None):
    from datasets import load_dataset
    # Train splits are used only as evaluation corpora: unlike WikiText-103's
    # small test split, they contain enough material for 300 independent 4K
    # windows per domain.  No fitting or parameter updates are performed.
    natural = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    code = load_dataset("code-search-net/code_search_net", "python", split="train")
    return (
        deterministic_windows(natural, tokenizer, text_field="text", domain="natural",
                              count=count_per_domain, seed=seed, window_size=window_size,
                              min_tokens=min_tokens, candidate_window_limit=candidate_window_limit)
        + deterministic_windows(code, tokenizer, text_field="whole_func_string", domain="code",
                                count=count_per_domain, seed=seed + 1, window_size=window_size,
                                min_tokens=min_tokens, candidate_window_limit=candidate_window_limit)
    )


def middle_truncate(token_ids: list[int], max_length: int) -> list[int]:
    if len(token_ids) <= max_length:
        return list(token_ids)
    left = max_length // 2
    return list(token_ids[:left]) + list(token_ids[-(max_length - left):])


def load_longbench_records(task: str, archive_path: str | Path | None = None) -> list[dict]:
    """Load official LongBench JSONL without its deprecated dataset script."""
    if archive_path is None:
        from huggingface_hub import hf_hub_download
        archive = hf_hub_download(
            repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset"
        )
    else:
        archive = Path(archive_path)
        if not archive.is_file():
            raise FileNotFoundError(f"LongBench archive not found: {archive}")
    member = f"data/{task}.jsonl"
    with zipfile.ZipFile(archive) as bundle:
        if member not in bundle.namelist():
            raise ValueError(f"LongBench task {task!r} is absent from official data.zip")
        with bundle.open(member) as stream:
            return [json.loads(line.decode("utf-8")) for line in stream if line.strip()]


def _stratum_sample_sizes(count: int, strata_count: int) -> tuple[int, ...]:
    base, remainder = divmod(count, strata_count)
    return tuple(base + (stratum < remainder) for stratum in range(strata_count))


def stratified_longbench_sample(records: list[dict], *, count: int, seed: int):
    """Select examples as evenly as possible from rank-based length strata."""
    if len(records) < count:
        raise ValueError(f"stratified sampling requires {count} records, got {len(records)}")
    strata_count = min(4, count)
    indexed = list(enumerate(records))
    if len({str(row.get("_id", index)) for index, row in indexed}) != len(indexed):
        raise ValueError("LongBench _id values must be unique within a task")
    indexed.sort(key=lambda pair: (int(pair[1].get("length", 0)),
                                  str(pair[1].get("_id", pair[0])), pair[0]))
    sample_sizes = _stratum_sample_sizes(count, strata_count)
    selected = []
    for stratum, members in enumerate(np.array_split(np.asarray(indexed, dtype=object), strata_count)):
        member_list = [(int(pair[0]), pair[1]) for pair in members.tolist()]
        sample_size = sample_sizes[stratum]
        if len(member_list) < sample_size:
            raise ValueError(f"stratum {stratum} cannot provide {sample_size} records")
        rng = random.Random(seed + stratum * 1009)
        for row_index, row in rng.sample(member_list, sample_size):
            selected.append((row_index, row, stratum))
    selected.sort(key=lambda item: str(item[1].get("_id", item[0])))
    chosen = [row for _, row, _ in selected]
    manifest = [{"_id": str(row.get("_id", row_index)),
                 "row_index": row_index, "length": int(row.get("length", 0)),
                 "stratum": stratum}
                for row_index, row, stratum in selected]
    return chosen, manifest


def resolve_longbench_manifest(records_by_task: dict[str, list[dict]], path,
                               *, count: int | None, seed: int, resume: bool):
    """Create an immutable sample manifest or resolve and verify an existing one."""
    destination = Path(path)
    if destination.exists():
        if not resume:
            raise FileExistsError(f"sample manifest already exists: {destination}")
        manifest = json.loads(destination.read_text(encoding="utf-8"))
        if manifest["samples_per_task"] != count:
            raise ValueError("existing LongBench manifest has a different sample count")
        saved_tasks = {row["task"] for row in manifest["samples"]}
        if saved_tasks != set(records_by_task):
            raise ValueError("existing LongBench manifest has different tasks")
        selected = {}
        for task, records in records_by_task.items():
            by_id = {str(row.get("_id", index)): row for index, row in enumerate(records)}
            task_rows = [row for row in manifest["samples"] if row["task"] == task]
            expected_count = len(records) if count is None else count
            if len(task_rows) != expected_count:
                raise ValueError(f"saved LongBench task {task} has {len(task_rows)}/{expected_count} samples")
            if count is not None:
                strata_count = min(4, count)
                expected_sizes = _stratum_sample_sizes(count, strata_count)
                strata_sizes = [sum(row["stratum"] == stratum for row in task_rows)
                                for stratum in range(strata_count)]
                if strata_sizes != list(expected_sizes):
                    raise ValueError(f"saved LongBench strata are unbalanced for {task}: {strata_sizes}")
            if len({row["_id"] for row in task_rows}) != len(task_rows):
                raise ValueError(f"saved LongBench IDs are duplicated for {task}")
            resolved = []
            for saved in task_rows:
                if saved["_id"] not in by_id:
                    raise ValueError(f"saved LongBench id {saved['_id']} is missing")
                record = by_id[saved["_id"]]
                if int(record.get("length", 0)) != int(saved["length"]):
                    raise ValueError(f"official length changed for {task}/{saved['_id']}")
                resolved.append(record)
            selected[task] = resolved
        return selected, manifest

    all_rows = []
    selected = {}
    for task_index, (task, records) in enumerate(records_by_task.items()):
        if count is None:
            chosen = list(records)
            rows = [{"_id": str(row.get("_id", row_index)), "row_index": row_index,
                     "length": int(row.get("length", 0)), "stratum": None}
                    for row_index, row in enumerate(records)]
        else:
            chosen, rows = stratified_longbench_sample(
                records, count=count, seed=seed + task_index * 10007,
            )
        selected[task] = chosen
        all_rows.extend({"task": task, **row} for row in rows)
    selection = "complete_task_splits" if count is None else "rank_length_stratified"
    manifest = {"samples_per_task": count, "selection": selection,
                "seed": seed, "samples": all_rows}
    atomic_write_json(destination, manifest)
    return selected, manifest
