"""Strict subset import; no force switch and no cross-source equivalence guesses."""
import argparse
import json
from pathlib import Path
from ..common import JsonlStore,atomic_write_json
from .. import rebuttal_longbench as engine


def import_records(source_dir,old_samples,new_samples,destination):
    src,dst=Path(source_dir),Path(destination)
    before=json.loads(Path(old_samples).read_text(encoding='utf8'))
    after=json.loads(Path(new_samples).read_text(encoding='utf8'))
    for frozen in (before,after):
        if frozen['samples_sha']!=engine.digest(frozen['samples']):raise ValueError('corrupt cohort')
    old=json.loads((src/'manifest.json').read_text(encoding='utf8'))
    new=json.loads((dst/'manifest.json').read_text(encoding='utf8'))
    if old['samples_sha']!=before['samples_sha'] or new['samples_sha']!=after['samples_sha']:raise ValueError('cohort/run mismatch')
    def common(m):return {k:v for k,v in m.items() if k not in ('methods','samples_sha','v2_extension_sha')}
    if common(old)!=common(new):raise ValueError('different source/checkpoint/placement/protocol; import rejected')
    if old.get('v2_extension_sha') and old['v2_extension_sha']!=new.get('v2_extension_sha'):raise ValueError('different extensions')
    old_lookup={(r['task'],r['sample_id']):r for r in before['samples']}
    new_lookup={(r['task'],r['sample_id']):r for r in after['samples']}
    overlap=set(old_lookup)&set(new_lookup)
    if not overlap or any(new_lookup[k]!=old_lookup[k] for k in overlap):raise ValueError('old input changed or missing')
    rows=JsonlStore(src/'predictions.jsonl',key_fields=('task','sample_id','context','method')).records()
    engine.validate_records(rows,before['samples'],old['contexts'],old['methods'])
    store=JsonlStore(dst/'predictions.jsonl',key_fields=('task','sample_id','context','method'))
    existing={engine.record_key(r):r for r in store.records()}
    count=0
    for row in rows:
        if (row['task'],row['sample_id']) not in new_lookup:continue
        if row['method'] not in new['methods']:continue
        if row['method'].startswith('v2_') and old.get('v2_extension_sha')!=new.get('v2_extension_sha'):raise ValueError('extension condition mismatch')
        key=engine.record_key(row)
        if key in existing and existing[key]!=row:raise ValueError('conflicting record')
        count+=int(store.append(row))
    atomic_write_json(dst/'import_audit.json',dict(source=str(src.resolve()),imported=count,
                                                 source_manifest_sha=engine.file_hash(src/'manifest.json')))
    if not (dst/'runtime.json').exists():
        imported=store.records()
        atomic_write_json(dst/'runtime.json',dict(preset=engine.VERSION,
            expected_records=len(after['samples'])*len(new['contexts'])*len(new['methods']),
            elapsed_wall_seconds=sum(r['runtime_seconds'] for r in imported)))
    print('Imported',count,'records; old files untouched')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source-dir','old-samples','new-samples','destination'):p.add_argument('--'+name,required=True)
    a=p.parse_args();import_records(a.source_dir,a.old_samples,a.new_samples,a.destination)
