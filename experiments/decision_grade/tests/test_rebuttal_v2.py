import pytest
from experiments.decision_grade.rebuttal_v2.cohorts import nested_subset
from experiments.decision_grade.rebuttal_v2.conditions import OPTIONS
from experiments.decision_grade.tests.test_rebuttal_methods import model


def test_nested_expansion_keeps_old_inputs_and_balances_strata():
    pool=[dict(task='qasper',sample_id=str(i),stratum=i%4,token_ids=[i],answers=['a']) for i in range(100)]
    old=pool[:24]
    expanded=nested_subset(pool,old,48,2027)
    assert len(expanded)==48
    assert all(r in expanded for r in old)
    assert [sum(r['stratum']==s for r in expanded) for s in range(4)]==[12]*4
    with pytest.raises(ValueError):nested_subset(pool,[{**old[0],'token_ids':[999]}],48,2027)


def test_conditions_change_independent_query_budgets():
    assert OPTIONS['v2_qg128']=={'global_queries':128}
    assert OPTIONS['v2_qt128']=={'tail_queries':128}
    assert OPTIONS['v2_pool2']=={'pool_ratio':2}


@pytest.mark.parametrize('method',list(OPTIONS))
def test_new_conditions_real_tiny_budget(model,method):
    import torch
    from transformers.cache_utils import DynamicCache
    from experiments.decision_grade.rebuttal_v2.conditions import configure
    length,target=(128,77) if method=='v2_pool2' else (64,38)
    configure(model,method,target,score_queries=8)
    with torch.inference_mode():
        model(torch.arange(length).remainder(31).view(1,-1),past_key_values=DynamicCache(),use_cache=True)
    assert model.get_last_eviction_stats()['final_cache_lengths']==[target]*17
    configure(model,'effective_support_routed',38,score_queries=8)
    assert model.model.layers[16].self_attn.latent_eviction_rope_complete_score


def test_budget_teacher_scores_true_targets_and_calibration_is_prefix_only(model):
    from experiments.decision_grade.rebuttal_v2.budget import evaluate
    w=dict(window_id='x',domain='code',split='calibration',prefix_ids=[1,2]*64,suffix_ids=[3,4])
    result=evaluate(model,w,'adaptive')
    assert result['scored_tokens']==0 and result['nll_sum'] is None
    result=evaluate(model,{**w,'split':'test'},'fixed_equal_average',77)
    assert result['scored_tokens']==2 and result['nll_sum']>0
    assert result['physical_cache_tokens']==77


def test_launch_commands_have_explicit_two_gpu_placement():
    from experiments.decision_grade.rebuttal_v2.launch import commands
    tasks=commands()
    for task in ('core','mechanisms','sensitivity','curve40','natural16','code_long','niah'):
        assert '--device-map' in tasks[task] and 'two_gpu' in tasks[task]


def test_import_rejects_source_and_input_changes(tmp_path):
    import json
    from experiments.decision_grade import rebuttal_longbench as e
    from experiments.decision_grade.rebuttal_v2.import_records import import_records
    before=dict(samples=[dict(task='qasper',sample_id='x',token_ids=[1])])
    before['samples_sha']=e.digest(before['samples'])
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    a=tmp_path/'a.json';b=tmp_path/'b.json'
    a.write_text(json.dumps(before));b.write_text(json.dumps(before))
    identity=dict(samples_sha=before['samples_sha'],methods=['full_cache'],contexts=[1],source_sha={'x':'a'})
    (old/'manifest.json').write_text(json.dumps(identity))
    (new/'manifest.json').write_text(json.dumps({**identity,'source_sha':{'x':'b'}}))
    with pytest.raises(ValueError,match='different source'):import_records(old,a,b,new)


def test_matching_import_is_idempotent_and_preserves_old_file(tmp_path):
    import json
    from experiments.decision_grade import rebuttal_longbench as e
    from experiments.decision_grade.rebuttal_v2.import_records import import_records
    samples=[dict(task='qasper',sample_id='x',token_ids=[1])]
    oldf=dict(samples=samples,samples_sha=e.digest(samples))
    newf=dict(samples=samples+[dict(task='qasper',sample_id='y',token_ids=[2])]);newf['samples_sha']=e.digest(newf['samples'])
    a=tmp_path/'a.json';b=tmp_path/'b.json';a.write_text(json.dumps(oldf));b.write_text(json.dumps(newf))
    src=tmp_path/'old';dst=tmp_path/'new';src.mkdir();dst.mkdir()
    m=dict(samples_sha=oldf['samples_sha'],methods=['full_cache'],contexts=[1],source_sha={'x':'a'})
    (src/'manifest.json').write_text(json.dumps(m));(dst/'manifest.json').write_text(json.dumps({**m,'samples_sha':newf['samples_sha']}))
    row=dict(task='qasper',sample_id='x',method='full_cache',context=1,score=10,runtime_seconds=1)
    raw=json.dumps(row)+'\n';(src/'predictions.jsonl').write_text(raw)
    import_records(src,a,b,dst);import_records(src,a,b,dst)
    assert len((dst/'predictions.jsonl').read_text().splitlines())==1
    assert (src/'predictions.jsonl').read_text()==raw
