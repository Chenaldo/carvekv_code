"""Contiguous two-GPU placement and process-local memory instrumentation.

This is layer model parallelism, not DDP, tensor parallelism or CPU offload.
CUDA_VISIBLE_DEVICES selects physical cards; maps use logical cuda:0/cuda:1.
"""
from __future__ import annotations

import torch


def layer_device_map(num_layers: int, split_layer: int = 14, *,
                     devices=("cuda:0", "cuda:1")) -> dict[str, str]:
    if not 0 < split_layer < num_layers:
        raise ValueError("split_layer must leave at least one complete layer on each device")
    if len(devices) != 2 or devices[0] == devices[1]:
        raise ValueError("two distinct devices are required")
    result = {"model.embed_tokens": devices[0]}
    result.update({f"model.layers.{i}": devices[0] if i < split_layer else devices[1]
                   for i in range(num_layers)})
    result.update({"model.norm": devices[1], "lm_head": devices[1]})
    return result


def require_two_gpus(*, minimum_free_gib: float = 20.0) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise ValueError("two_gpu requires exactly two visible CUDA GPUs; select free cards with CUDA_VISIBLE_DEVICES")
    for i in range(2):
        free, total = torch.cuda.mem_get_info(i)
        if free < minimum_free_gib * 1024 ** 3:
            raise ValueError(f"cuda:{i} has {free / 1024**3:.2f} GiB free; at least {minimum_free_gib:g} GiB required before loading")


def model_devices(model) -> list[torch.device]:
    return sorted({p.device for p in model.parameters()}, key=str)


def input_device(model) -> torch.device:
    return model.model.embed_tokens.weight.device


def synchronize_devices(model) -> None:
    for device in model_devices(model):
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def reset_cuda_peaks(model) -> None:
    synchronize_devices(model)
    for device in model_devices(model):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(model) -> dict:
    result = {}
    for device in model_devices(model):
        if device.type != "cuda":
            continue
        free, total = torch.cuda.mem_get_info(device)
        result[str(device)] = {
            "name": torch.cuda.get_device_name(device),
            "total_bytes": int(total), "free_bytes": int(free),
            "allocated_process_bytes": torch.cuda.memory_allocated(device),
            "reserved_process_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_process_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_process_bytes": torch.cuda.max_memory_reserved(device),
        }
    return result


def add_model_parallel_arguments(parser) -> None:
    parser.add_argument("--device-map", choices=("two_gpu",), default=None,
                        help="split complete layers across exactly two visible GPUs; no CPU/disk offload")
    parser.add_argument("--split-layer", type=int, default=14,
                        help="first layer on logical cuda:1; default: layers 0-13 / 14-26")


def placement_kwargs(args) -> dict:
    if args.device_map is None:
        return {}
    return dict(device_map=args.device_map, split_layer=args.split_layer)
