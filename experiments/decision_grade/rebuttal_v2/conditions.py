from functools import wraps
from types import MethodType
import torch
from ..model_adapter import configure_method as base_configure

OPTIONS = {
    'v2_raw_mean': {'aggregation':'raw_mean'},
    'v2_no_value': {'no_value':True},
    'v2_content_only': {'content_only':True},
    'v2_qg128': {'global_queries':128}, 'v2_qg256': {'global_queries':256},
    'v2_qt128': {'tail_queries':128}, 'v2_qt256': {'tail_queries':256},
    'v2_committee3': {'layers':[8,12,16]},
    'v2_committee_alt': {'layers':[2,6,10,14,16]},
    'v2_pool2': {'pool_ratio':2}, 'v2_pool8': {'pool_ratio':8},
}


def configure(model, method, target_entries, score_queries=512, **kwargs):
    # Restore wrapped methods before configuring the next trajectory.
    for layer in model.model.layers:
        attn=layer.self_attn
        for name in ('_compute_importance_scores','_compute_observation_window_importance'):
            saved='_v2_original'+name
            if hasattr(attn,saved):
                setattr(attn,name,getattr(attn,saved))
    metadata=base_configure(model, 'effective_support_routed' if method in OPTIONS else method,
                            target_entries,score_queries,**kwargs)
    options=OPTIONS.get(method,{})
    for layer in model.model.layers:
        a=layer.self_attn
        a._latent_experiment_method=method
        if not options:continue
        a.latent_eviction_score_queries=options.get('global_queries',score_queries)
        a.latent_eviction_tail_window=options.get('tail_queries',score_queries)
        a.latent_eviction_pool_ratio=options.get('pool_ratio',4)
        a.latent_eviction_committee_aggregation=options.get('aggregation','rank_coverage')
        a.latent_eviction_score_layers=options.get('layers',[4,6,8,12,16])
        if options.get('no_value'):
            original=a._compute_importance_scores
            a._v2_original_compute_importance_scores=original
            def without_value(self, compressed_kv, q_abs=None, W_UV=None, q_pe=None, cached_kpe=None, _original=original):
                return _original(compressed_kv,q_abs=q_abs,W_UV=None,q_pe=q_pe,cached_kpe=cached_kpe)
            a._compute_importance_scores=MethodType(without_value,a)
        if options.get('content_only'):
            a.latent_eviction_rope_complete_score=False
            original=a._compute_observation_window_importance
            a._v2_original_compute_observation_window_importance=original
            def content_tail(self,q_abs,q_pe,cached_latent,cached_kpe,window_queries=None,_original=original):
                return _original(q_abs,torch.zeros_like(q_pe),cached_latent,cached_kpe,window_queries)
            a._compute_observation_window_importance=MethodType(content_tail,a)
    if options:
        a=model.model.layers[0].self_attn
        metadata.update(pool_ratio=a.latent_eviction_pool_ratio,
                        score_layers=a.latent_eviction_score_layers,
                        committee_aggregation=a.latent_eviction_committee_aggregation,
                        global_queries=a.latent_eviction_score_queries,tail_queries=a.latent_eviction_tail_window)
        metadata.update(uses_rope_complete_committee=not options.get('content_only',False),
                        value_modulation=not options.get('no_value',False))
    return {**metadata,'method':method,'v2_changes':options}
