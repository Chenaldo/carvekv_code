"""Repeated single-GPU prefill/decode benchmark with raw paired measurements."""

from __future__ import annotations

import argparse, random, time
from datetime import datetime, timezone
from pathlib import Path
import torch

from .common import JsonlStore, RuntimeTracker, add_common_arguments, atomic_write_json, collect_environment, failure_counts, load_local_model, record_failure, seed_everything, set_hf_endpoint, write_or_validate_manifest
from .model_adapter import METHODS, assert_matched_budget, configure_method, target_cache_entries
from .protocols import protocol_metadata, resolve_protocol
from .statistics import describe


DEFAULT_METHODS = tuple(m for m in METHODS if m != "single_l12")


def validate_resolved_protocol(protocol):
    if protocol.preset in ("time_bounded","full_scale"):
        if protocol.repetitions < 30:
            raise ValueError("paper protocols require at least 30 repetitions")
        if protocol.warmups < 5:
            raise ValueError("paper protocols require at least five warm-ups")


def system_trajectory_complete(records,context,method,repetition,decode_lengths):
    observed={row["decode_tokens"] for row in records
              if row["context_length"]==context and row["method"]==method
              and row["repetition"]==repetition}
    return observed==set(decode_lengths)


def validate_system_grid(records, protocol):
    expected={(context,method,repetition,decode) for context in protocol.context_lengths
              for method in protocol.methods for repetition in range(protocol.repetitions)
              for decode in protocol.decode_lengths}
    observed=[(row["context_length"],row["method"],row["repetition"],row["decode_tokens"])
              for row in records]
    if len(observed)!=len(set(observed)):
        raise RuntimeError("duplicate system benchmark keys")
    missing,extra=expected-set(observed),set(observed)-expected
    if missing or extra:
        raise RuntimeError(f"incomplete system benchmark grid: missing={len(missing)}, extra={len(extra)}")
    return len(expected)


def validate_protocol(repetitions, warmups, smoke=False):
    if not smoke and repetitions < 30: raise ValueError("full runs require at least 30 repetitions")
    if not smoke and warmups < 5: raise ValueError("full runs require at least five warm-ups")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for the system benchmark")
    if torch.cuda.device_count() != 1: raise RuntimeError("exactly one visible GPU is required; set CUDA_VISIBLE_DEVICES")


def method_order(methods, repetition, seed):
    result=list(methods); random.Random(seed + repetition * 1009).shuffle(result); return result


def cache_bytes(cache):
    if hasattr(cache,"key_cache"):
        tensors=(*cache.key_cache,*cache.value_cache)
    else:
        tensors=(tensor for layer in cache for tensor in layer[:2])
    return sum(t.numel()*t.element_size() for t in tensors)


def gpu_uuid_string(properties):
    value=getattr(properties,"uuid",None)
    return None if value is None else str(value)


def prepare_generation_inputs(model, input_ids, past_key_values):
    """Build reliable inputs for the benchmark's manual greedy decoding loop."""
    attention_mask=torch.ones_like(input_ids, dtype=torch.long)
    return model.prepare_inputs_for_generation(
        input_ids,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        use_cache=True,
    )


def timed_generation(model, input_ids, decode_lengths):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); wall=time.perf_counter(); start.record()
    prepared = prepare_generation_inputs(model,input_ids,past_key_values=None)
    with torch.inference_mode(): out=model(**prepared)
    end.record(); torch.cuda.synchronize()
    prefill_gpu=start.elapsed_time(end)/1000; prefill_wall=time.perf_counter()-wall
    peak_prefill=torch.cuda.max_memory_allocated(); kv=cache_bytes(out.past_key_values)
    generated=input_ids; past=out.past_key_values; next_token=out.logits[:,-1:].argmax(-1)
    checkpoints={}; max_decode=max(decode_lengths); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    dec_start=torch.cuda.Event(enable_timing=True); dec_start.record(); dec_wall=time.perf_counter()
    with torch.inference_mode():
        for step in range(1,max_decode+1):
            generated=torch.cat([generated,next_token],dim=1)
            if step in decode_lengths:
                mark=torch.cuda.Event(enable_timing=True);mark.record();torch.cuda.synchronize()
                checkpoints[step]={"decode_gpu_seconds":dec_start.elapsed_time(mark)/1000,
                                   "decode_wall_seconds":time.perf_counter()-dec_wall,
                                   "decode_peak_allocated_bytes":torch.cuda.max_memory_allocated()}
            if step < max_decode:
                prepared=prepare_generation_inputs(model,generated,past_key_values=past)
                out=model(**prepared); past=out.past_key_values; next_token=out.logits[:,-1:].argmax(-1)
    return {"prefill_gpu_seconds":prefill_gpu,"prefill_wall_seconds":prefill_wall,
            "prefill_peak_allocated_bytes":peak_prefill,"kv_cache_bytes":kv,"decode":checkpoints}


def run(args):
    session_started = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    protocol=resolve_protocol("system",smoke=args.smoke_test,calibration=args.calibration,full_scale=args.full_scale)
    for name,supplied,resolved in (("methods",tuple(args.methods) if args.methods else None,protocol.methods),
                                   ("context-lengths",tuple(args.context_lengths) if args.context_lengths else None,protocol.context_lengths),
                                   ("decode-lengths",tuple(args.decode_lengths) if args.decode_lengths else None,protocol.decode_lengths),
                                   ("repetitions",args.repetitions,protocol.repetitions),
                                   ("warmups",args.warmups,protocol.warmups)):
        if supplied is not None and supplied!=resolved:
            raise ValueError(f"--{name} conflicts with preset {protocol.preset}")
    validate_resolved_protocol(protocol)
    validate_protocol(protocol.repetitions,protocol.warmups,protocol.preset in ("smoke","calibration"))
    set_hf_endpoint(args.hf_endpoint);seed_everything(args.seed)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);model,tok=load_local_model(args.model_path,dtype=args.dtype,device="cuda")
    resolved=protocol_metadata(protocol,seed=args.seed,retained_ratio=args.retained_ratio,
                               sample_selection="fixed_repeated_code_context")
    resolved["score_queries"]=int(args.score_queries)
    manifest={**collect_environment(args.model_path),"parameters":vars(args),"protocol":resolved,"measurement":"single-run CUDA events plus synchronized wall clock"}
    try:
        q=torch.cuda.get_device_properties(0);manifest["gpu"]["uuid"]=gpu_uuid_string(q)
    except Exception: pass
    write_or_validate_manifest(out/"manifest.json",manifest,resume=args.resume);store=JsonlStore(out/"raw.jsonl",key_fields=("context_length","repetition","method","decode_tokens"),resume=args.resume)
    resume_records=store.records();existing=len(resume_records);tracker=RuntimeTracker(out/"runtime.json",preset=protocol.preset,expected=protocol.expected_records,initial_completed=existing,session_started_monotonic=session_started,run_started_at=run_started_at);completed=existing
    snippet=tok.encode("def binary_search(items, target):\n    # deterministic benchmark context\n    return None\n",add_special_tokens=False)
    for length in protocol.context_lengths:
        ids=(snippet*((length+len(snippet)-1)//len(snippet)))[:length];input_ids=torch.tensor([ids],device="cuda")
        target=target_cache_entries(length,args.retained_ratio,20)
        for wi in range(protocol.warmups):
            for method in protocol.methods:
                configure_method(model,method,None if method=="full_cache" else target,args.score_queries);timed_generation(model,input_ids,[min(protocol.decode_lengths)]);model.clear_eviction_experiment_state()
        for rep in range(protocol.repetitions):
            for method in method_order(protocol.methods,rep,args.seed):
                if system_trajectory_complete(resume_records,length,method,rep,protocol.decode_lengths):
                    continue
                configure_method(model,method,None if method=="full_cache" else target,args.score_queries)
                try:
                    measurement=timed_generation(model,input_ids,protocol.decode_lengths)
                except Exception as exc:
                    record_failure(out/"failures.jsonl",key={"context_length":length,"repetition":rep,"method":method},exc=exc)
                    model.clear_eviction_experiment_state();torch.cuda.empty_cache();raise
                stats=model.get_last_eviction_stats()
                if method!="full_cache":assert_matched_budget(stats,target)
                for tokens,d in measurement.pop("decode").items():
                    e2e_gpu=measurement["prefill_gpu_seconds"]+d["decode_gpu_seconds"]
                    e2e_wall=measurement["prefill_wall_seconds"]+d["decode_wall_seconds"]
                    appended=store.append({"context_length":length,"repetition":rep,"method":method,"decode_tokens":tokens,
                                  **measurement,**d,"decode_tokens_per_second":tokens/d["decode_gpu_seconds"],
                                  "end_to_end_gpu_seconds":e2e_gpu,"end_to_end_wall_seconds":e2e_wall,
                                  "end_to_end_tokens_per_second":(length+tokens)/e2e_gpu,
                                  "target_cache_entries":None if method=="full_cache" else target,
                                  "final_cache_lengths":stats["final_cache_lengths"],"early_stop":False})
                    completed+=int(appended)
                    if appended:resume_records.append({"context_length":length,"method":method,"repetition":rep,"decode_tokens":tokens})
                runtime=tracker.update(completed)
                if completed==protocol.expected_records or completed%max(1,protocol.expected_records//100)==0:
                    remaining=runtime["projected_remaining_seconds"];remaining_text="unknown" if remaining is None else f"{remaining/3600:.2f}h"
                    print(f"System {completed}/{protocol.expected_records}; elapsed={runtime['elapsed_wall_seconds']/3600:.2f}h; remaining={remaining_text}",flush=True)
                model.clear_eviction_experiment_state()
    records=store.records();validate_system_grid(records,protocol);tracker.update(len(records),finished=True)
    failures=failure_counts(
        out/"failures.jsonl",
        key_fields=("context_length","repetition","method"),
        successful_keys={(row["context_length"],row["repetition"],row["method"]) for row in records},
    )
    summarize(out,records,args.seed,{**resolved,"observed_valid_records":len(records),**failures})


def summarize(out,records,seed,protocol=None):
    groups={}
    for r in records: groups.setdefault((r["method"],r["context_length"],r["decode_tokens"]),[]).append(r)
    rows=[]
    for i,(key,rs) in enumerate(sorted(groups.items())):
        for metric in ("prefill_gpu_seconds","prefill_wall_seconds","decode_gpu_seconds","decode_wall_seconds","decode_tokens_per_second","end_to_end_gpu_seconds","end_to_end_wall_seconds","end_to_end_tokens_per_second","prefill_peak_allocated_bytes","decode_peak_allocated_bytes","kv_cache_bytes"):
            rows.append({"method":key[0],"context_length":key[1],"decode_tokens":key[2],"metric":metric,"comparison":"absolute",**describe([r[metric] for r in rs],seed=seed+i)})
    lookup={(r["method"],r["context_length"],r["decode_tokens"],r["repetition"]):r for r in records}
    for i,(key,rs) in enumerate(sorted(groups.items())):
        for reference in ("full_cache","carvekv"):
            if key[0]==reference:continue
            for metric in ("prefill_gpu_seconds","prefill_wall_seconds","decode_gpu_seconds","decode_wall_seconds","decode_tokens_per_second","end_to_end_gpu_seconds","end_to_end_wall_seconds","end_to_end_tokens_per_second","prefill_peak_allocated_bytes","decode_peak_allocated_bytes","kv_cache_bytes"):
                differences=[r[metric]-lookup[(reference,key[1],key[2],r["repetition"])][metric] for r in rs if (reference,key[1],key[2],r["repetition"]) in lookup]
                if differences:
                    rows.append({"method":key[0],"context_length":key[1],"decode_tokens":key[2],"metric":metric,"comparison":f"paired_delta_vs_{reference}",**describe(differences,seed=seed+10000+i)})
    atomic_write_json(out/"summary.json",{"protocol":protocol or {},"rows":rows})
    if rows:
        import csv
        with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        selected=[r for r in rows if r["comparison"]=="absolute" and r["metric"] in ("prefill_gpu_seconds","decode_tokens_per_second")]
        label=(protocol or {}).get("label") or (
            f"{str((protocol or {}).get('preset','system')).replace('_',' ').title()} system benchmark: "
            f"{len((protocol or {}).get('context_lengths',()))} contexts, "
            f"{len((protocol or {}).get('methods',()))} methods, "
            f"{(protocol or {}).get('repetitions','?')} repetitions")
        lines=["\\begin{tabular}{lrrlr}",f"\\multicolumn{{5}}{{c}}{{{label}}} \\\\","Method & Context & Decode & Metric & Mean \\\\","\\hline"]
        lines.extend(f"{r['method'].replace('_','-')} & {r['context_length']} & {r['decode_tokens']} & {r['metric'].replace('_','-')} & {r['mean']:.4g} \\\\" for r in selected)
        lines.append("\\end{tabular}");(out/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


def build_parser():
    p=argparse.ArgumentParser(description=__doc__);add_common_arguments(p)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=None);p.add_argument("--context-lengths",nargs="+",type=int,default=None)
    p.add_argument("--decode-lengths",nargs="+",type=int,default=None);p.add_argument("--repetitions",type=int,default=None);p.add_argument("--warmups",type=int,default=None)
    p.add_argument("--retained-ratio",type=float,default=.60);p.add_argument("--score-queries",type=int,default=512);return p
if __name__=="__main__":run(build_parser().parse_args())
