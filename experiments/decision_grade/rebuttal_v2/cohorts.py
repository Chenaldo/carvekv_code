"""Nested immutable cohorts, selected independently of prediction quality."""
import argparse
import json
import random
from pathlib import Path
from transformers import AutoTokenizer
from .. import rebuttal_longbench as engine
from ..datasets import load_longbench_records
from ..common import atomic_write_json


def nested_subset(pool, old, count, seed):
    if count%4:raise ValueError('count must be divisible by four')
    lookup={(r['task'],r['sample_id']):r for r in pool}
    if len(lookup)!=len(pool):raise ValueError('duplicate pool IDs')
    for r in old:
        if lookup.get((r['task'],r['sample_id']))!=r:raise ValueError('old inputs changed or missing')
    if len({(r['task'],r['sample_id']) for r in old})!=len(old):raise ValueError('duplicate old IDs')
    result=[]
    for i,task in enumerate(sorted({r['task'] for r in pool})):
        for s in range(4):
            retained=[r for r in old if r['task']==task and r['stratum']==s]
            need=count//4-len(retained)
            if need<0:raise ValueError('cannot shrink an existing stratum')
            available=sorted([r for r in pool if r['task']==task and r['stratum']==s and r not in retained],key=lambda r:r['sample_id'])
            if len(available)<need:raise ValueError('insufficient candidates')
            result+=retained+random.Random(seed+i*10007+s*1009).sample(available,need)
    return sorted(result,key=lambda r:(r['task'],r['sample_id']))


def main(args):
    base=json.loads(Path(args.base_samples).read_text(encoding='utf8'))
    if base['samples_sha']!=engine.digest(base['samples']):raise ValueError('corrupted base cohort')
    if engine.tokenizer_identity(args.model_path)!=base['identity']['tokenizer']:raise ValueError('different tokenizer')
    if args.subset:
        pool=base['samples']; old=[]
    else:
        config=json.loads(engine.CONFIG.read_text(encoding='utf8'))
        source=json.loads(Path(args.source_samples).read_text(encoding='utf8'))['samples']
        tasks=base['identity']['tasks']
        tokenizer=AutoTokenizer.from_pretrained(args.model_path,trust_remote_code=True,local_files_only=True)
        pool=engine.select_samples({t:load_longbench_records(t,args.longbench_archive) for t in tasks},tokenizer,config,
                                  count=100,seed=base['identity']['seed'],contexts=base['identity']['contexts'],source=source)
        old=base['samples']
    selected=nested_subset(pool,old,args.samples_per_task,base['identity']['seed'])
    result=dict(identity={**base['identity'],'count':args.samples_per_task},samples=selected,samples_sha=engine.digest(selected),
                parent_samples_sha=base['samples_sha'])
    engine.check_identity(Path(args.output_dir)/'samples.json',result)
    print('Frozen',len(selected),'samples')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-samples',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--model-path',default='.');p.add_argument('--samples-per-task',type=int,default=48)
    p.add_argument('--subset',action='store_true')
    p.add_argument('--source-samples',default='experiments/decision_grade/configs/rebuttal_source_samples.json')
    p.add_argument('--longbench-archive',default='LongBench_data.zip')
    main(p.parse_args())
