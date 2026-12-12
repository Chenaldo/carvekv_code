"""Validate an externally reproduced xKV export; does not run or reimplement xKV."""
import argparse,json
from pathlib import Path
from ..common import atomic_write_json


def main(a):
    manifest=json.loads(Path(a.manifest).read_text(encoding='utf8'))
    required=('official_commit','checkpoint','tokenizer_sha','prompt_protocol','generation_protocol','byte_accounting')
    if any(not manifest.get(k) for k in required):raise ValueError('official export lacks required provenance')
    if manifest['checkpoint']!='deepseek-ai/DeepSeek-Coder-V2-Lite-Base':raise ValueError('wrong checkpoint family')
    rows=[json.loads(l) for l in Path(a.predictions).read_text(encoding='utf8').splitlines() if l.strip()]
    keys=[]
    for row in rows:
        for k in ('task','sample_id','method','prediction','physical_cache_bytes'):
            if k not in row:raise ValueError('missing export field '+k)
        if row['method'] not in ('full_cache','xkv'):raise ValueError('not an official xKV/full export')
        if row['physical_cache_bytes']<=0:raise ValueError('invalid measured byte footprint')
        keys.append((row['task'],row['sample_id'],row['method'],row['physical_cache_bytes']))
    if not rows or len(keys)!=len(set(keys)):raise ValueError('empty or duplicate export')
    atomic_write_json(a.output,dict(provenance_validated=True,records=len(rows),manifest=manifest,
                                  numerical_comparison_ready=False,
                                  remaining='Match frozen prompt token IDs, actual byte budgets, full reference and scores before comparison.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
    main(p.parse_args())
