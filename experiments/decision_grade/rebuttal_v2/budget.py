"""Offline two-domain calibration/test budget study; token-weighted teacher NLL."""
import argparse,json,math,random,time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from .. import rebuttal_longbench as e
from ..common import atomic_write_json,JsonlStore,load_local_model
from ..datasets import load_longbench_records
from ..model_adapter import configure_method,cache_lengths,assert_matched_budget
from ..multigpu import input_device,memory_snapshot,synchronize_devices,reset_cuda_peaks
from ..adaptive_budget_validation import match_equal_average_physical_budget
from experiments.paper_tables_routed import _lazy_prefill_causal_mask


def prepare(a):
    if min(a.prefix_tokens,a.suffix_tokens,a.calibration_per_domain,a.test_per_domain)<1:raise ValueError('positive counts required')
    tokenizer=AutoTokenizer.from_pretrained(a.model_path,trust_remote_code=True,local_files_only=True)
    windows=[]
    for domain,task in [('natural','gov_report'),('code','repobench-p')]:
        rows=load_longbench_records(task,a.longbench_archive)
        random.Random(2027).shuffle(rows)
        eligible=[];seen=set()
        for i,row in enumerate(rows):
            ids=tokenizer.encode(row['context'],add_special_tokens=False)
            if len(ids)>=a.prefix_tokens+a.suffix_tokens:
                fingerprint=e.digest(ids[:a.prefix_tokens+a.suffix_tokens])
                if fingerprint in seen:continue
                seen.add(fingerprint)
                eligible.append(dict(window_id=domain+':'+str(row.get('_id',i)),domain=domain,
                                     prefix_ids=ids[:a.prefix_tokens],suffix_ids=ids[a.prefix_tokens:a.prefix_tokens+a.suffix_tokens]))
            if len(eligible)==a.calibration_per_domain+a.test_per_domain:break
        if len(eligible)<a.calibration_per_domain+a.test_per_domain:raise ValueError('insufficient independent long documents')
        for i,row in enumerate(eligible):windows.append({**row,'split':'calibration' if i<a.calibration_per_domain else 'test'})
    frozen=dict(windows=windows,tokenizer=e.tokenizer_identity(a.model_path),archive_sha=e.file_hash(a.longbench_archive))
    frozen['sha']=e.digest(frozen)
    e.check_identity(Path(a.output_dir)/'windows.json',frozen)
    print('Frozen',len(windows),'non-overlapping document windows')


def evaluate(model,window,condition,target=None):
    device=input_device(model)
    configure_method(model,'full_cache' if condition=='full_cache' else 'effective_support_routed',target)
    cache=DynamicCache();prefix=window['prefix_ids'];suffix=window['suffix_ids']
    reset_cuda_peaks(model);started=time.perf_counter()
    try:
        with torch.inference_mode():
            out=model.model(torch.tensor([prefix],device=device),attention_mask=torch.ones(1,len(prefix),device=device,dtype=torch.long),
                            past_key_values=cache,use_cache=True,return_dict=True)
            lengths=cache_lengths(cache)
            if len(set(lengths))!=1:raise ValueError('inconsistent cache')
            if target is not None:assert_matched_budget(model.get_last_eviction_stats(),target)
            physical=lengths[0]
            total=0.
            if window['split']=='test':
                logits=model.lm_head(out.last_hidden_state[:,-1:])[:, -1].float()
                for i,token in enumerate(suffix):
                    total-=float(logits.log_softmax(-1)[0,token].item())
                    if i+1<len(suffix):
                        out=model.model(torch.tensor([[token]],device=device),
                                        position_ids=torch.tensor([[len(prefix)+i]],device=device),
                                        attention_mask=torch.ones(1,cache.get_seq_length()+1,device=device,dtype=torch.long),
                                        past_key_values=cache,use_cache=True,return_dict=True)
                        logits=model.lm_head(out.last_hidden_state[:,-1:])[:, -1].float()
        synchronize_devices(model)
        return dict(window_id=window['window_id'],domain=window['domain'],split=window['split'],condition=condition,
                    prefix_tokens=len(prefix),physical_cache_tokens=physical,
                    runtime_seconds=time.perf_counter()-started,
                    nll_sum=total if window['split']=='test' else None,
                    scored_tokens=len(suffix) if window['split']=='test' else 0,cuda_memory=memory_snapshot(model))
    finally:model.clear_eviction_experiment_state()


def run(a):
    frozen=json.loads(Path(a.windows_json).read_text(encoding='utf8'))
    if frozen['sha']!=e.digest({k:v for k,v in frozen.items() if k!='sha'}):raise ValueError('corrupt windows')
    if frozen['tokenizer']!=e.tokenizer_identity(a.model_path):raise ValueError('different tokenizer')
    out=Path(a.output_dir)
    e.check_identity(out/'manifest.json',dict(windows_sha=frozen['sha'],split_layer=a.split_layer,
                     checkpoint_index_sha=e.file_hash(Path(a.model_path)/'model.safetensors.index.json'),dtype='bf16',
                     source={p:e.file_hash(e.ROOT/p) for p in ['modeling_deepseek.py','experiments/decision_grade/common.py',
                               'experiments/decision_grade/rebuttal_v2/budget.py']}))
    store=JsonlStore(out/'raw.jsonl',key_fields=('window_id','condition'))
    model,_=load_local_model(a.model_path,dtype='bf16',device='cuda:0',device_map='two_gpu',split_layer=a.split_layer)
    cal=[w for w in frozen['windows'] if w['split']=='calibration']
    test=[w for w in frozen['windows'] if w['split']=='test']
    if not cal or not test:raise ValueError('independent calibration and test windows required')
    expected={(w['window_id'],c) for w in cal+test for c in (('adaptive',) if w['split']=='calibration' else ('full_cache','adaptive','fixed_equal_average'))}
    keys=[(r['window_id'],r['condition']) for r in store.records()]
    if len(keys)!=len(set(keys)) or set(keys)-expected:raise ValueError('unexpected or duplicate budget records')
    with _lazy_prefill_causal_mask(model):
        for w in cal:
            if not store.contains(dict(window_id=w['window_id'],condition='adaptive')):
                store.append(evaluate(model,w,'adaptive'))
        rows=[r for r in store.records() if r['split']=='calibration']
        match=match_equal_average_physical_budget(sequence_lengths=[r['prefix_tokens'] for r in rows],
                     adaptive_physical_entries=[r['physical_cache_tokens'] for r in rows],protected_tokens=20,pool_ratio=4)
        ratio=match['fixed_retention_ratio']
        from ..model_adapter import solve_original_keep_count
        for w in test:
            n=len(w['prefix_ids']);target=int(n*ratio+0.5)
            # Calibration uses fixed-size prefixes, so the matched target must be realizable.
            solve_original_keep_count(n,target,20,4)
            for condition in ('full_cache','adaptive','fixed_equal_average'):
                if store.contains(dict(window_id=w['window_id'],condition=condition)):continue
                store.append(evaluate(model,w,condition,target if condition=='fixed_equal_average' else None))
                print(len(store.records()),'records',flush=True)
    summary=[]
    for condition in ('full_cache','adaptive','fixed_equal_average'):
        rows=[r for r in store.records() if r['split']=='test' and r['condition']==condition]
        tokens=sum(r['scored_tokens'] for r in rows);nll=sum(r['nll_sum'] for r in rows)
        summary.append(dict(condition=condition,windows=len(rows),tokens=tokens,nll=nll/tokens,ppl=math.exp(nll/tokens),
                            mean_retention=sum(r['physical_cache_tokens']/r['prefix_tokens'] for r in rows)/len(rows)))
    atomic_write_json(out/'summary.json',dict(complete=True,calibrated_fixed_ratio=ratio,rows=summary,
                                            note='Report actual test budget gap; calibration equality does not guarantee test equality.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('prepare');q.add_argument('--model-path',default='.');q.add_argument('--longbench-archive',default='LongBench_data.zip')
    q.add_argument('--output-dir',required=True);q.add_argument('--prefix-tokens',type=int,default=8192);q.add_argument('--suffix-tokens',type=int,default=512)
    q.add_argument('--calibration-per-domain',type=int,default=20);q.add_argument('--test-per-domain',type=int,default=40);q.set_defaults(func=prepare)
    q=s.add_parser('run');q.add_argument('--model-path',default='.');q.add_argument('--windows-json',required=True);q.add_argument('--output-dir',required=True)
    q.add_argument('--split-layer',type=int,default=14);q.set_defaults(func=run)
    a=p.parse_args();a.func(a)
