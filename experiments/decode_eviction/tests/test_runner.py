import math
import pytest
from experiments.decode_eviction.run import validate_protocol, summarize, read_examples, split_tokens


def test_protocol_rejects_infeasible_protection():
    with pytest.raises(ValueError, match='protected'):
        validate_protocol(max_cache_entries=16, eviction_chunk=8, sink_tokens=4, recent_tokens=8)


def test_summary_is_token_weighted_not_mean_perplexity():
    rows=[{'method':'x','sample_id':'a','repetition':0,'nll_sum':2.,'tokens':1,'decode_seconds':1.,'decode_forwards':1,'max_cache_bytes':10,'mean_cache_bytes':8},
          {'method':'x','sample_id':'b','repetition':0,'nll_sum':6.,'tokens':3,'decode_seconds':3.,'decode_forwards':3,'max_cache_bytes':20,'mean_cache_bytes':12}]
    result=summarize(rows)[0]
    assert result['nll']==2
    assert result['ppl']==pytest.approx(math.exp(2))
    assert result['decode_forwards_per_second']==1


def test_jsonl_duplicate_ids_are_rejected(tmp_path):
    p=tmp_path/'x.jsonl';p.write_text('{"id":"a","text":"x"}\n{"id":"a","text":"y"}\n',encoding='utf8')
    with pytest.raises(ValueError,match='duplicate'):
        read_examples(p)


def test_split_uses_joint_tokenization_and_exact_lengths():
    class Tokenizer:
        def encode(self,text,add_special_tokens=False):return list(range(len(text)))
    assert split_tokens(Tokenizer(),{'text':'abcdef'},3,2)==([0,1,2],[3,4])
    with pytest.raises(ValueError,match='insufficient'):
        split_tokens(Tokenizer(),{'text':'abcd'},3,2)

def test_teacher_forcing_alignment_and_reference_kl(monkeypatch):
    import torch
    from types import SimpleNamespace
    from experiments.decode_eviction import run

    class Cache:
        def __init__(self,n):self.n=n
        def get_seq_length(self):return self.n
    class Model:
        def __init__(self):self.p=torch.nn.Parameter(torch.zeros(1));self.inputs=[]
        def parameters(self):return iter([self.p])
        def configure_decode_eviction(self,**kwargs):pass
        def get_decode_eviction_stats(self,cache):return {'evictions':0,'metadata_bytes':0}
        def __call__(self,input_ids,past_key_values=None,**kwargs):
            self.inputs.append(input_ids.tolist()[0])
            expected_position=0 if past_key_values is None else past_key_values.n
            assert kwargs['position_ids'].tolist()[0] == list(range(expected_position,expected_position+input_ids.shape[1]))
            logits=torch.zeros(1,input_ids.shape[1],9)
            logits.scatter_(2,((input_ids+1)%9).unsqueeze(-1),4.)
            return SimpleNamespace(logits=logits,past_key_values=Cache(expected_position+input_ids.shape[1]))
    monkeypatch.setattr(run,'_cache_bytes',lambda cache:cache.n*8)
    model=Model()
    reference=torch.zeros(3,9);reference[:,4]=4.
    reference=reference.log_softmax(-1).numpy()
    # Each target distribution moves by one; record a reference pass rather than reusing a fixed distribution.
    import numpy as np
    recorded=np.empty((3,9),dtype='float32')
    run.trajectory(model,[1,2,3],[4,5,6],method='full_cache',config={},reference_writer=recorded)
    model.inputs=[]
    traces=[]
    result=run.trajectory(model,[1,2,3],[4,5,6],method='full_cache',config={},reference=recorded,trace_callback=traces.append)
    assert model.inputs==[[1,2,3],[4],[5]]
    assert result['tokens']==3 and result['decode_forwards']==2
    assert result['nll_sum']==pytest.approx(3*math.log(1+8*math.exp(-4)),abs=1e-6)
    assert result['kl_sum']==pytest.approx(0,abs=1e-7)
    assert [r['input_position'] for r in traces]==[3,4]
    assert result['max_cache_bytes']==40

@pytest.mark.parametrize('method',['full_cache','prefill_only','committee_ema'])
def test_real_tiny_model_incremental_runner(method):
    from experiments.decision_grade.tests.test_decode_eviction import tiny_model
    from experiments.decode_eviction.run import trajectory
    model=tiny_model()
    config=dict(max_cache_entries=10,eviction_chunk=3,sink_tokens=1,recent_tokens=2,
                decay=.9,score_layers=[0,1,2],seed=4)
    result=trajectory(model,list(range(1,13)),list(range(13,25)),method=method,config=config)
    assert math.isfinite(result['nll_sum'])
    assert result['tokens']==12 and result['decode_forwards']==11
    if method=='committee_ema':
        assert result['final_stats']['evictions']>=3
        assert result['final_stats']['cache_entries']<10
    else:
        expected=23 if method=='full_cache' else 18
        assert result['final_stats']['cache_entries']==expected


def test_online_layers_override_preserves_prefill_layers_and_reaches_model():
    from experiments.decode_eviction.run import build_parser, _configure
    args=build_parser().parse_args(['--model-path','x','--data','x','--output','x',
                                   '--score-layers','0','1','2','--online-score-layers','2'])
    class Model:
        def configure_decode_eviction(self,**kwargs):self.config=kwargs
    model=Model()
    _configure(model,'committee_ema',dict(score_layers=args.score_layers,online_score_layers=args.online_score_layers))
    assert model.config['score_layers']==[0,1,2]
    assert model.config['online_score_layers']==[2]

@pytest.mark.parametrize('mode',['teacher','generate','system'])
def test_cli_writes_complete_artifacts_with_local_tiny_model(tmp_path,monkeypatch,mode):
    import json
    from experiments.decision_grade.tests.test_decode_eviction import tiny_model
    from experiments.decision_grade import common
    from experiments.decode_eviction.run import main
    class Tokenizer:
        eos_token_id=39
        def encode(self,text,add_special_tokens=False):return [int(x) for x in text.split()]
        def decode(self,ids,skip_special_tokens=True):return ' '.join(map(str,ids))
    monkeypatch.setattr(common,'load_local_model',lambda *a,**kw:(tiny_model(),Tokenizer()))
    monkeypatch.setattr(common,'collect_environment',lambda *a,**kw:{'test':'cpu-tiny'})
    data=tmp_path/'data.jsonl';data.write_text(json.dumps({'id':'s','text':' '.join(map(str,range(1,25)))})+'\n',encoding='utf8')
    output=tmp_path/'out'
    argv=['--model-path','unused','--data',str(data),'--output',str(output),'--mode',mode,
          '--prompt-tokens','12','--decode-tokens','12','--max-cache-entries','10',
          '--eviction-chunk','3','--sink-tokens','1','--recent-tokens','2',
          '--score-layers','0','1','2','--online-score-layers','2',
          '--device','cpu','--dtype','fp32','--methods','committee_ema','--warmups','0']
    assert main(argv)==0
    assert {p.name for p in output.iterdir()}=={'manifest.json','results.jsonl','steps.jsonl','predictions.jsonl','summary.json'}
    row=json.loads((output/'results.jsonl').read_text())
    assert row['decode_forwards']==11
    assert row['final_stats']['evictions']>=3
    if mode=='teacher':
        assert row['kl_tokens']==12 and math.isfinite(row['kl_sum'])
    elif mode=='generate':
        assert isinstance(row['generated_text'],str)
    assert len((output/'predictions.jsonl').read_text().splitlines())==12


def test_system_replay_feeds_fixed_tokens_not_policy_greedy(monkeypatch):
    import torch
    from types import SimpleNamespace
    from experiments.decode_eviction import run
    class Cache:
        def __init__(self,n):self.n=n
        def get_seq_length(self):return self.n
    class Model:
        def __init__(self):self.p=torch.nn.Parameter(torch.zeros(1));self.inputs=[]
        def parameters(self):return iter([self.p])
        def configure_decode_eviction(self,**kwargs):pass
        def get_decode_eviction_stats(self,cache):return {}
        def __call__(self,input_ids,past_key_values=None,**kwargs):
            self.inputs.append(input_ids.tolist()[0])
            return SimpleNamespace(logits=torch.zeros(1,input_ids.shape[1],9),
                                   past_key_values=Cache((0 if past_key_values is None else past_key_values.n)+input_ids.shape[1]))
    monkeypatch.setattr(run,'_cache_bytes',lambda cache:cache.n*8)
    for method in ['streaming','committee_ema']:
        model=Model()
        result=run.trajectory(model,[1,2,3],[7,2,1],method=method,config={},mode='replay')
        assert model.inputs==[[1,2,3],[7],[2]]
        assert result['decode_forwards']==2 and 'nll_sum' not in result


def test_reference_failure_closes_memmap_and_preserves_original_error(tmp_path,monkeypatch):
    import json
    from experiments.decision_grade.tests.test_decode_eviction import tiny_model
    from experiments.decision_grade import common
    from experiments.decode_eviction import run
    class Tokenizer:
        def encode(self,text,add_special_tokens=False):return [int(x) for x in text.split()]
    monkeypatch.setattr(common,'load_local_model',lambda *a,**kw:(tiny_model(),Tokenizer()))
    monkeypatch.setattr(common,'collect_environment',lambda *a,**kw:{'test':'cpu-tiny'})
    captured=[]
    original_error=RuntimeError('simulated reference OOM')
    def fail_reference(*args,**kwargs):
        captured.append(kwargs['reference_writer'])
        assert not captured[-1]._mmap.closed
        raise original_error
    monkeypatch.setattr(run,'trajectory',fail_reference)
    data=tmp_path/'data.jsonl'
    data.write_text(json.dumps({'id':'s','text':' '.join(map(str,range(1,25)))})+'\n',encoding='utf8')
    output=tmp_path/'out'
    argv=['--model-path','unused','--data',str(data),'--output',str(output),
          '--prompt-tokens','12','--decode-tokens','12','--max-cache-entries','10',
          '--eviction-chunk','3','--sink-tokens','1','--recent-tokens','2',
          '--score-layers','0','1','2','--device','cpu','--dtype','fp32']
    with pytest.raises(RuntimeError,match='simulated reference OOM') as error:
        run.main(argv)
    assert error.value is original_error
    assert len(captured)==1 and captured[0]._mmap.closed
    assert not list(output.glob('reference-*'))
