"""Two-GPU plumbing/memory checks, not a quality or performance benchmark.

--tiny compares identical FP32 weights on CPU and on two GPUs. Without --tiny,
load the real BF16 checkpoint once and exercise all policies at requested sizes.
Synthetic repeated inputs are used only for this diagnostic, never as task data.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path
import time

import torch
from transformers.cache_utils import DynamicCache

from .common import atomic_write_json, collect_environment, load_local_model, record_failure
from .model_adapter import configure_method, target_cache_entries, assert_matched_budget
from .multigpu import (layer_device_map, require_two_gpus, input_device,
                       reset_cuda_peaks, synchronize_devices, memory_snapshot)
from .rebuttal_longbench import generation_memory

METHODS = ("full_cache", "effective_support_routed", "routed_global_only", "routed_tail_only",
           "routed_fixed_quota", "routed_rank_mean", "routed_single_l16", "routed_no_pooling",
           "snapkv_mla_adapted", "snapkv_mla_smoothed", "h2o_mla_adapted")


def tiny_model():
    from configuration_deepseek import DeepseekV2Config
    from modeling_deepseek import DeepseekV2ForCausalLM
    torch.manual_seed(73)
    config = DeepseekV2Config(vocab_size=64, hidden_size=24, intermediate_size=32,
                             num_hidden_layers=27, num_attention_heads=2,
                             kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4,
                             qk_nope_head_dim=4, v_head_dim=4, n_routed_experts=None,
                             max_position_embeddings=256, bos_token_id=0, eos_token_id=63,
                             pad_token_id=0, attention_dropout=0.0)
    config.rope_scaling = None
    config._attn_implementation = "eager"
    return DeepseekV2ForCausalLM(config).eval()


def smoke_trajectory(model, ids, *, method, decode_tokens, score_queries):
    from modeling_deepseek import _cache_get_layer
    if decode_tokens < 1 or ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("positive decode length and a batch-one prompt are required")
    prompt_length = int(ids.shape[1])
    target = prompt_length if method == "full_cache" else target_cache_entries(prompt_length, .60, protected=20)
    configure_method(model, method, None if method == "full_cache" else target, score_queries=score_queries)
    cache = DynamicCache()
    generated = ids.to(input_device(model))
    logits_rows, prefill_lengths = [], None
    cache_devices, prompt_bytes = [], 0
    reset_cuda_peaks(model)
    started = time.perf_counter()
    try:
        with torch.inference_mode(), generation_memory(model):
            for step in range(decode_tokens):
                prepared = model.prepare_inputs_for_generation(
                    generated, past_key_values=cache, attention_mask=torch.ones_like(generated), use_cache=True)
                output = model(**prepared, return_dict=True)
                cache = output.past_key_values
                lengths = []
                for i, layer in enumerate(model.model.layers):
                    latent, rope = _cache_get_layer(cache, i)
                    device = next(layer.parameters()).device
                    if latent.device != device or rope.device != device:
                        raise AssertionError(f"cache for layer {i} moved off its owning device")
                    lengths.append(int(latent.shape[-2]))
                    if step == 0:
                        cache_devices.append(str(latent.device))
                        prompt_bytes += latent.numel() * latent.element_size() + rope.numel() * rope.element_size()
                if lengths != [target + step] * len(model.model.layers):
                    raise AssertionError(f"cache length mismatch at prediction {step}: {lengths}")
                if step == 0:
                    prefill_lengths = lengths
                    if method != "full_cache":
                        assert_matched_budget(model.get_last_eviction_stats(), target)
                logits_rows.append(output.logits[0, -1].detach().float().cpu())
                token = output.logits[:, -1].argmax(-1, keepdim=True).to(generated.device)
                generated = torch.cat((generated, token), dim=1)
        synchronize_devices(model)
        return {
            "method": method, "context": prompt_length, "decode_tokens": decode_tokens,
            "seconds_including_diagnostics": time.perf_counter() - started,
            "prefill_cache_lengths": prefill_lengths, "final_cache_lengths": lengths,
            "cache_devices": cache_devices, "prompt_cache_bytes": prompt_bytes,
            "generated_token_ids": generated[0, prompt_length:].cpu().tolist(),
            "cuda_memory": memory_snapshot(model), "logits": torch.stack(logits_rows),
        }
    finally:
        model.clear_eviction_experiment_state()


def main(args):
    from accelerate import dispatch_model
    if args.decode_tokens < 1 or args.score_queries < 1:
        raise ValueError("positive decode and scoring lengths are required")
    contexts = args.contexts or ([64] if args.tiny else [1024])
    if min(contexts) < 32 or len(set(contexts)) != len(contexts) or len(set(args.methods)) != len(args.methods):
        raise ValueError("contexts must be unique and >=32, and methods must be unique")
    if args.tiny and max(contexts) + args.decode_tokens > 256:
        raise ValueError("tiny diagnostic is limited to 256 total positions")
    if not args.tiny and not args.model_path:
        raise ValueError("--model-path is required for the real-checkpoint smoke")
    require_two_gpus(minimum_free_gib=0 if args.tiny else 20)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("smoke has no resume; use a new empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    environment = collect_environment(args.model_path or root)
    environment.update({"parameters": vars(args), "peer_access": torch.cuda.can_device_access_peer(0, 1),
                        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                                          for p in ("modeling_deepseek.py", "experiments/decision_grade/common.py",
                                                    "experiments/decision_grade/multigpu.py",
                                                    "experiments/decision_grade/multigpu_smoke.py",
                                                    "experiments/paper_tables_routed.py")}})
    atomic_write_json(out / "environment.json", environment)
    reference, tokenizer = None, None
    rows = []
    try:
        if args.tiny:
            model = tiny_model()
            reference = copy.deepcopy(model)
            model = dispatch_model(model, layer_device_map(27, args.split_layer),
                                   main_device="cuda:0", force_hooks=True,
                                   skip_keys=["past_key_values", "past_key_value"])
            score_queries = min(args.score_queries, 8)
        else:
            model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device="cuda:0",
                                                device_map="two_gpu", split_layer=args.split_layer)
            score_queries = args.score_queries
        atomic_write_json(out / "placement.json", {"device_map": model.hf_device_map,
                                                  "memory_after_loading": memory_snapshot(model)})
        for context in contexts:
            if args.tiny:
                ids = torch.arange(context).remainder(61).view(1, -1)
            else:
                unit = tokenizer.encode("def merge_values(items):\n    return sorted(items)\n", add_special_tokens=False)
                ids = torch.tensor([(unit * ((context + len(unit) - 1) // len(unit)))[:context]])
            for method in args.methods:
                result = smoke_trajectory(model, ids, method=method, decode_tokens=args.decode_tokens,
                                          score_queries=score_queries)
                logits = result.pop("logits")
                if reference is not None:
                    expected = smoke_trajectory(reference, ids, method=method, decode_tokens=args.decode_tokens,
                                                score_queries=score_queries)
                    torch.testing.assert_close(logits, expected["logits"], rtol=1e-4, atol=1e-5)
                    if result["generated_token_ids"] != expected["generated_token_ids"]:
                        raise AssertionError("two-GPU greedy tokens differ from the CPU reference")
                    result["cpu_reference_agreement"] = True
                rows.append(result)
                atomic_write_json(out / "results.json", rows)
                print(f"PASS {method} context={context}; memory={result['cuda_memory']}", flush=True)
        atomic_write_json(out / "summary.json", {
            "complete": True, "tiny": args.tiny, "records": len(rows),
            "quality_evaluation": False, "actual_dtype": "fp32" if args.tiny else args.dtype,
            "contexts": contexts, "methods": args.methods,
            "cpu_reference_checked": args.tiny,
        })
    except Exception as exc:
        record_failure(out / "failures.jsonl", key={"stage": "smoke", "completed_records": len(rows)}, exc=exc)
        atomic_write_json(out / "summary.json", {"complete": False, "completed_records": len(rows),
                                                "error": str(exc)})
        raise
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--split-layer", type=int, default=14)
    parser.add_argument("--contexts", type=int, nargs="+", default=None)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--decode-tokens", type=int, default=8)
    parser.add_argument("--score-queries", type=int, default=512)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    return parser


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
