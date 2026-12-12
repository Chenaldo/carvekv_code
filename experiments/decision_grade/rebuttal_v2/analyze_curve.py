"""Analyze separate retained-ratio runs with strict cross-budget identity checks."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from ..common import atomic_write_json,JsonlStore
from .. import rebuttal_longbench as e


def main(a):
    frozen=json.loads(Path(a.samples_json).read_text(encoding='utf8'))
    groups=defaultdict(dict);identity=None
    for directory in a.run_dirs:
        p=Path(directory);m=json.loads((p/'manifest.json').read_text(encoding='utf8'))
        current={k:v for k,v in m.items() if k not in ('methods','retained_ratio')}
        if m['samples_sha']!=frozen['samples_sha'] or (identity is not None and identity!=current):raise ValueError('incompatible runs')
        identity=current
        for row in JsonlStore(p/'predictions.jsonl',key_fields=('task','sample_id','context','method')).records():
            if row['method'] not in ('full_cache','effective_support_routed','snapkv_mla_smoothed'):continue
            ratio=1.0 if row['method']=='full_cache' else m['retained_ratio']
            key=(row['task'],row['sample_id'],row['context'],row['method'])
            if key in groups[ratio] and groups[ratio][key]!=row:raise ValueError('conflicting curve record')
            groups[ratio][key]=row
    results={}
    for ratio in (0.4,0.5,0.6,0.7,0.8,1.0):
        methods=['full_cache'] if ratio==1 else ['effective_support_routed','snapkv_mla_smoothed']
        rows=list(groups[ratio].values())
        result=e.summarize(rows,frozen['samples'],frozen['identity']['contexts'],methods)
        if not result['complete']:raise ValueError(f'incomplete curve at {ratio}')
        result['mean_cache_bytes']={m:float(np.mean([r['physical_cache_bytes'] for r in rows if r['method']==m])) for m in methods}
        results[str(ratio)]=result
    atomic_write_json(Path(a.output_dir)/'curve.json',results)
    print('Complete five-point curve')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-json',required=True);p.add_argument('--run-dirs',nargs='+',required=True);p.add_argument('--output-dir',required=True)
    main(p.parse_args())
