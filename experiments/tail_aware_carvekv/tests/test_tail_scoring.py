from types import SimpleNamespace

import pytest
import torch

from modeling_deepseek import (
    DeepseekV2Attention,
    DeepseekV2ForCausalLM,
    _aggregate_committee_scores,
    _effective_support_route,
    _percentile_rank,
    _quota_select_indices,
    _rank_fuse_scores,
    _stratified_query_positions,
)


TAIL_METHODS = {
    "tail_hybrid_020": 0.20,
    "tail_hybrid_035": 0.35,
    "tail_hybrid_050": 0.50,
    "tail_hybrid_065": 0.65,
    "tail_hybrid_080": 0.80,
    "tail_hybrid_100": 1.00,
}

ROPE_COMMITTEE_METHODS = {
    "rope_rank_mean": "rank_mean",
    "rope_rank_coverage": "rank_coverage",
}


def test_effective_support_route_allocates_support_sized_tail_quota():
    focused = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    diffuse = torch.ones(1, 4)

    focused_alpha, focused_support, focused_quota = _effective_support_route(
        focused, keep_count=2
    )
    diffuse_alpha, diffuse_support, diffuse_quota = _effective_support_route(
        diffuse, keep_count=2
    )

    assert focused_alpha == pytest.approx(0.5)
    assert focused_support == pytest.approx(1.0)
    assert focused_quota == 1
    assert diffuse_alpha == pytest.approx(1.0)
    assert diffuse_support == pytest.approx(4.0)
    assert diffuse_quota == 2


def test_effective_support_route_does_not_saturate_when_support_is_below_budget():
    alpha, effective_support, tail_quota = _effective_support_route(
        torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]), keep_count=4
    )

    assert effective_support == pytest.approx(2.0)
    assert alpha == pytest.approx(0.5)
    assert tail_quota == 2


def test_effective_support_route_handles_zero_keep_budget():
    alpha, effective_support, tail_quota = _effective_support_route(
        torch.tensor([[1.0, 1.0, 0.0]]), keep_count=0
    )

    assert effective_support == pytest.approx(2.0)
    assert alpha == 0.0
    assert tail_quota == 0


def test_effective_support_route_uses_global_fallback_for_zero_mass():
    alpha, effective_support, tail_quota = _effective_support_route(
        torch.zeros(1, 5), keep_count=3
    )

    assert alpha == 0.0
    assert effective_support == 5.0
    assert tail_quota == 0


@pytest.mark.parametrize(
    "scores",
    [torch.tensor([[1.0, float("nan")]]), torch.tensor([[1.0, -0.1]])],
)
def test_effective_support_route_rejects_invalid_scores(scores):
    with pytest.raises(ValueError, match="finite and non-negative"):
        _effective_support_route(scores, keep_count=1)


def test_effective_support_route_uses_explicit_half_up_quota_rounding():
    alpha, _, tail_quota = _effective_support_route(
        torch.tensor([[0.55, 0.25, 0.15, 0.05, 0.0]]), keep_count=3
    )

    assert tail_quota == int(torch.floor(torch.tensor(alpha * 3.0 + 0.5)).item())


def test_quota_selection_preserves_tail_quota_and_skips_duplicates():
    tail = torch.tensor([[0.0, 10.0, 0.0, 0.0]])
    global_scores = torch.tensor([[9.0, 8.0, 7.0, 6.0]])

    selected = _quota_select_indices(
        tail, global_scores, tail_quota=1, keep_count=3
    )

    assert selected.tolist() == [[0, 1, 2]]


def test_quota_selection_breaks_score_ties_by_lower_position():
    tail = torch.tensor([[5.0, 5.0, 1.0, 0.0]])
    global_scores = torch.tensor([[10.0, 9.0, 8.0, 7.0]])

    selected = _quota_select_indices(
        tail, global_scores, tail_quota=2, keep_count=3
    )

    assert selected.tolist() == [[0, 1, 2]]


def _fake_model(n_layers=20):
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(layer_idx=index))
        for index in range(n_layers)
    ]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def _attention_stub():
    stub = SimpleNamespace(
        latent_eviction_score_queries=2,
        latent_eviction_keep_ratio=0.5,
        latent_eviction_h2o_recent_ratio=0.25,
        latent_eviction_target_cache_size=2,
        softmax_scale=0.5,
    )
    stub._compute_observation_window_importance = (
        DeepseekV2Attention._compute_observation_window_importance.__get__(stub)
    )
    stub._compute_prompt_wide_importance = (
        DeepseekV2Attention._compute_prompt_wide_importance.__get__(stub)
    )
    return stub


def test_observation_window_importance_matches_exact_mla_attention():
    stub = _attention_stub()
    q_abs = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]]]
    )
    q_pe = torch.tensor(
        [[[[0.5], [1.0], [-0.5], [1.5]]]]
    )
    cached_latent = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 2.0]]]]
    )
    cached_kpe = torch.tensor([[[[1.0], [-1.0], [0.5], [2.0]]]])

    importance = DeepseekV2Attention._compute_observation_window_importance(
        stub,
        q_abs,
        q_pe,
        cached_latent,
        cached_kpe,
        window_queries=2,
    )

    q_start = q_abs.shape[2] - 2
    content = torch.matmul(q_abs[:, :, q_start:, :], cached_latent.transpose(-1, -2))
    rope = torch.matmul(q_pe[:, :, q_start:, :], cached_kpe.transpose(-1, -2))
    logits = (content + rope) * stub.softmax_scale
    row_pos = torch.arange(q_start, q_abs.shape[2]).unsqueeze(1)
    col_pos = torch.arange(cached_latent.shape[2]).unsqueeze(0)
    logits = logits.masked_fill(
        (col_pos > row_pos).unsqueeze(0).unsqueeze(0),
        float("-inf"),
    )
    expected = torch.softmax(logits, dim=-1, dtype=torch.float32)
    expected = expected.to(q_abs.dtype).sum(dim=2).mean(dim=1)

    assert importance.shape == (q_abs.shape[0], cached_latent.shape[2])
    torch.testing.assert_close(importance, expected)


def test_prompt_wide_h2o_importance_uses_stratified_exact_mla_queries():
    stub = _attention_stub()
    q_abs = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]]]
    )
    q_pe = torch.tensor(
        [[[[0.5], [1.0], [-0.5], [1.5]]]]
    )
    cached_latent = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 2.0]]]]
    )
    cached_kpe = torch.tensor([[[[1.0], [-1.0], [0.5], [2.0]]]])

    importance = DeepseekV2Attention._compute_prompt_wide_importance(
        stub, q_abs, q_pe, cached_latent, cached_kpe
    )

    positions = _stratified_query_positions(4, 2, q_abs.device)
    logits = (
        torch.matmul(q_abs.index_select(2, positions), cached_latent.transpose(-1, -2))
        + torch.matmul(q_pe.index_select(2, positions), cached_kpe.transpose(-1, -2))
    ) * stub.softmax_scale
    col_pos = torch.arange(4).unsqueeze(0)
    logits = logits.masked_fill(
        (col_pos > positions.unsqueeze(1)).unsqueeze(0).unsqueeze(0),
        float("-inf"),
    )
    expected = torch.softmax(logits, dim=-1, dtype=torch.float32)
    expected = expected.to(q_abs.dtype).sum(dim=2).mean(dim=1)
    torch.testing.assert_close(importance, expected)


def test_observation_window_helper_preserves_snapkv_keep_indices():
    stub = _attention_stub()
    generator = torch.Generator().manual_seed(2027)
    q_abs = torch.randn(2, 3, 5, 4, generator=generator)
    q_pe = torch.randn(2, 3, 5, 2, generator=generator)
    cached_latent = torch.randn(2, 1, 5, 4, generator=generator)
    cached_kpe = torch.randn(2, 1, 5, 2, generator=generator)

    importance = DeepseekV2Attention._compute_observation_window_importance(
        stub, q_abs, q_pe, cached_latent, cached_kpe
    )
    n_keep = stub.latent_eviction_target_cache_size
    n_recent = max(1, int(cached_latent.shape[2] * stub.latent_eviction_h2o_recent_ratio))
    n_recent = min(n_recent, n_keep - 1)
    protected = importance[0].clone()
    protected[-n_recent:] = float("inf")
    expected = protected.topk(n_keep).indices.sort().values

    actual = DeepseekV2Attention._observation_window_keep_indices(
        stub, q_abs, q_pe, cached_latent, cached_kpe
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("window_queries", [0, -1, 1.5, True])
def test_observation_window_importance_rejects_invalid_window(window_queries):
    stub = _attention_stub()
    q_abs = torch.ones(1, 1, 2, 1)
    q_pe = torch.ones(1, 1, 2, 1)
    cached_latent = torch.ones(1, 1, 2, 1)
    cached_kpe = torch.ones(1, 1, 2, 1)

    with pytest.raises(ValueError, match="window_queries must be a positive integer"):
        DeepseekV2Attention._compute_observation_window_importance(
            stub,
            q_abs,
            q_pe,
            cached_latent,
            cached_kpe,
            window_queries=window_queries,
        )


def test_percentile_rank_is_per_batch_and_affine_scale_invariant():
    scores = torch.tensor([[30.0, 10.0, 20.0], [4.0, 8.0, 6.0]])
    expected = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])

    torch.testing.assert_close(_percentile_rank(scores), expected)
    torch.testing.assert_close(_percentile_rank(scores * 7.0 + 13.0), expected)


def test_rank_fusion_lambda_endpoints_recover_percentile_rankings():
    committee = torch.tensor([[30.0, 10.0, 20.0], [4.0, 8.0, 6.0]])
    tail = torch.tensor([[2.0, 3.0, 1.0], [9.0, 7.0, 8.0]])

    torch.testing.assert_close(
        _rank_fuse_scores(committee, tail, 0.0),
        _percentile_rank(committee),
    )
    torch.testing.assert_close(
        _rank_fuse_scores(committee, tail, 1.0),
        _percentile_rank(tail),
    )


def test_rank_fusion_interior_lambda_matches_expected_convex_combination():
    committee = torch.tensor([[30.0, 10.0, 20.0], [4.0, 8.0, 6.0]])
    tail = torch.tensor([[2.0, 3.0, 1.0], [9.0, 7.0, 8.0]])
    expected = torch.tensor([[0.825, 0.35, 0.325], [0.35, 0.65, 0.5]])

    torch.testing.assert_close(_rank_fuse_scores(committee, tail, 0.35), expected)


def test_percentile_rank_uses_stable_ordinal_tie_breaking():
    scores = torch.tensor([[5.0, 5.0, 1.0, 5.0]])
    expected = torch.tensor([[1.0 / 3.0, 2.0 / 3.0, 0.0, 1.0]])

    torch.testing.assert_close(_percentile_rank(scores), expected)


def test_percentile_rank_preserves_large_int64_ordering():
    scores = torch.tensor([[16_777_217, 16_777_216]], dtype=torch.int64)
    expected = torch.tensor([[1.0, 0.0]])

    torch.testing.assert_close(_percentile_rank(scores), expected)


def test_percentile_rank_handles_empty_and_singleton_rows():
    empty = torch.empty(2, 0, dtype=torch.float64)
    singleton = torch.tensor([[7], [3]], dtype=torch.int64)

    empty_rank = _percentile_rank(empty)
    assert empty_rank.shape == (2, 0)
    assert empty_rank.dtype == torch.float32
    torch.testing.assert_close(
        _percentile_rank(singleton),
        torch.ones(2, 1, dtype=torch.float32),
    )


@pytest.mark.parametrize("scores", [torch.ones(3), torch.ones(1, 2, 3)])
def test_percentile_rank_rejects_non_2d_input(scores):
    with pytest.raises(ValueError, match="scores must be a 2D tensor"):
        _percentile_rank(scores)


def test_rank_fusion_returns_float32_on_the_input_device():
    committee = torch.tensor([[3, 1, 2]], dtype=torch.int64)
    tail = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)

    fused = _rank_fuse_scores(committee, tail, 0.35)

    assert fused.dtype == torch.float32
    assert fused.device == committee.device == tail.device


def test_rank_fusion_has_tensor_and_float_type_annotations():
    assert _rank_fuse_scores.__annotations__ == {
        "committee": torch.Tensor,
        "tail": torch.Tensor,
        "tail_lambda": float,
        "return": torch.Tensor,
    }


@pytest.mark.parametrize("tail_lambda", [-0.01, 1.01, float("nan"), float("inf")])
def test_rank_fusion_rejects_invalid_lambda(tail_lambda):
    scores = torch.ones(2, 3)

    with pytest.raises(ValueError, match="tail_lambda must be between 0 and 1"):
        _rank_fuse_scores(scores, scores, tail_lambda)


def test_rank_fusion_rejects_shape_mismatch():
    with pytest.raises(
        ValueError,
        match="committee and tail scores must have identical shapes",
    ):
        _rank_fuse_scores(torch.ones(2, 3), torch.ones(2, 4), 0.5)


def test_stratified_query_positions_cover_the_full_mid_interval():
    assert _stratified_query_positions(10, 4, torch.device("cpu")).tolist() == [1, 3, 6, 8]
    assert _stratified_query_positions(3, 8, torch.device("cpu")).tolist() == [0, 1, 2]


def test_rope_rank_committee_aggregations_are_scale_invariant_and_cover_layers():
    scores = [
        torch.tensor([[1.0, 3.0, 2.0]]),
        torch.tensor([[30.0, 10.0, 20.0]]),
        torch.tensor([[2.0, 1.0, 3.0]]),
    ]
    scaled = [scores[0] * 9.0 + 2.0, scores[1] * 0.1, scores[2] + 100.0]
    expected_mean = torch.tensor([[0.5, 1.0 / 3.0, 2.0 / 3.0]])
    expected_coverage = torch.tensor([[0.625, 5.0 / 12.0, 17.0 / 24.0]])

    torch.testing.assert_close(
        _aggregate_committee_scores(scores, "rank_mean"), expected_mean
    )
    torch.testing.assert_close(
        _aggregate_committee_scores(scaled, "rank_mean"), expected_mean
    )
    torch.testing.assert_close(
        _aggregate_committee_scores(scores, "rank_coverage"), expected_coverage
    )


def test_rope_complete_importance_matches_prompt_wide_stratified_attention():
    stub = SimpleNamespace(
        latent_eviction_sink_tokens=1,
        latent_eviction_recent_tokens=1,
        latent_eviction_score_queries=2,
        latent_eviction_query_sampling="stratified",
        latent_eviction_rope_complete_score=True,
        latent_eviction_window=32,
        softmax_scale=0.5,
        layer_idx=4,
        _latent_importance_observer=None,
    )
    compressed = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0], [-1.0, 2.0], [0.5, 0.5]]]
    )
    q_abs = compressed.unsqueeze(1)
    q_pe = torch.tensor(
        [[[[0.0], [0.5], [1.0], [-0.5], [1.5], [0.0]]]]
    )
    cached_kpe = torch.tensor(
        [[[[0.0], [1.0], [-1.0], [0.5], [2.0], [0.0]]]]
    )

    actual = DeepseekV2Attention._compute_importance_scores(
        stub,
        compressed,
        q_abs=q_abs,
        W_UV=None,
        q_pe=q_pe,
        cached_kpe=cached_kpe,
    )

    sample_pos = torch.tensor([1, 3])
    mid_latent = compressed[:, 1:5, :]
    q_abs_sampled = q_abs[:, :, 1:5, :][:, :, sample_pos, :]
    q_pe_sampled = q_pe[:, :, 1:5, :][:, :, sample_pos, :]
    mid_kpe = cached_kpe[:, :, 1:5, :]
    logits = (
        torch.matmul(q_abs_sampled, mid_latent.unsqueeze(1).transpose(-1, -2))
        + torch.matmul(q_pe_sampled, mid_kpe.transpose(-1, -2))
    ) * stub.softmax_scale
    causal = torch.arange(4).unsqueeze(0) > sample_pos.unsqueeze(1)
    logits = logits.masked_fill(causal[None, None], float("-inf"))
    expected = torch.softmax(logits, dim=-1, dtype=torch.float32).sum(dim=2).mean(dim=1)

    torch.testing.assert_close(actual, expected)


def test_effective_support_method_routes_one_shared_mask_and_pool_score():
    stub = SimpleNamespace(
        latent_eviction_sink_tokens=1,
        latent_eviction_recent_tokens=1,
        latent_eviction_target_cache_size=7,
        latent_eviction_pool_ratio=4,
    )
    compressed = torch.zeros(1, 10, 2)
    tail_full = torch.tensor(
        [[99.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99.0]]
    )
    global_scores = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]])

    keep_indices, pool_scores, diagnostics = (
        DeepseekV2Attention._effective_support_keep_indices(
            stub, compressed, global_scores, tail_full
        )
    )

    assert keep_indices.tolist() == [[0, 1, 2, 7, 8, 9]]
    assert diagnostics["tail_quota"] == 2
    assert diagnostics["global_quota"] == 2
    assert diagnostics["original_mid_keep"] == 4
    assert diagnostics["eligible_mid_tokens"] == 8
    assert 0.0 < diagnostics["alpha"] < 1.0
    expected_pool = (
        diagnostics["alpha"] * _percentile_rank(tail_full[:, 1:9])
        + (1.0 - diagnostics["alpha"]) * _percentile_rank(global_scores)
    )
    torch.testing.assert_close(pool_scores, expected_pool)


def test_effective_support_method_configuration_is_training_free_and_shared():
    model = _fake_model()

    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model,
        method="effective_support_routed",
        target_cache_size=60,
        score_queries=512,
    )

    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction_mode == "committee"
        assert attn.latent_eviction_score_layers == [4, 6, 8, 12, 16]
        assert attn.latent_eviction_decision_layer == 16
        assert attn.latent_eviction_pool_ratio == 4
        assert attn.latent_eviction_rope_complete_score is True
        assert attn.latent_eviction_query_sampling == "stratified"
        assert attn.latent_eviction_committee_aggregation == "rank_coverage"
        assert attn.latent_eviction_effective_support_router is True
        assert attn.latent_eviction_tail_window == 512

    state = model.model.layers[0].self_attn._latent_experiment_state
    assert state["effective_support_router"] is True
    assert state["tail_fusion"] == "effective_support_quota"


def test_adapter_exposes_effective_support_router_metadata():
    from experiments.decision_grade.model_adapter import METHODS, configure_method

    model = SimpleNamespace(configure_eviction_experiment=lambda **kwargs: None)
    metadata = configure_method(
        model,
        "effective_support_routed",
        target_entries=60,
        score_queries=512,
    )

    assert "effective_support_routed" in METHODS
    assert metadata["uses_effective_support_router"] is True
    assert metadata["uses_rope_complete_committee"] is True
    assert metadata["tail_fusion"] == "effective_support_quota"
    assert metadata["shared_latent_mask"] is True


@pytest.mark.parametrize("method,aggregation", ROPE_COMMITTEE_METHODS.items())
def test_rope_committee_methods_enable_only_the_new_scoring_path(method, aggregation):
    model = _fake_model()
    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model, method=method, target_cache_size=60, score_queries=512
    )

    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction_mode == "committee"
        assert attn.latent_eviction_score_layers == [4, 6, 8, 12, 16]
        assert attn.latent_eviction_pool_ratio == 4
        assert attn.latent_eviction_tail_lambda == 0.0
        assert attn.latent_eviction_rope_complete_score is True
        assert attn.latent_eviction_query_sampling == "stratified"
        assert attn.latent_eviction_committee_aggregation == aggregation


@pytest.mark.parametrize("method,aggregation", ROPE_COMMITTEE_METHODS.items())
def test_adapter_exposes_rope_committee_metadata(method, aggregation):
    from experiments.decision_grade.model_adapter import METHODS, configure_method

    model = SimpleNamespace(configure_eviction_experiment=lambda **kwargs: None)
    metadata = configure_method(model, method, target_entries=60, score_queries=512)

    assert method in METHODS
    assert metadata["uses_rope_complete_committee"] is True
    assert metadata["query_sampling"] == "prompt_wide_stratified"
    assert metadata["committee_aggregation"] == aggregation
    assert metadata["uses_tail_residual"] is False


@pytest.mark.parametrize("method,weight", TAIL_METHODS.items())
def test_tail_methods_keep_carvekv_structure_and_set_only_tail_weight(method, weight):
    model = _fake_model()

    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model,
        method=method,
        target_cache_size=60,
        score_queries=512,
    )

    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction_mode == "committee"
        assert attn.latent_eviction_score_layers == [4, 6, 8, 12, 16]
        assert attn.latent_eviction_decision_layer == 16
        assert attn.latent_eviction_pool_ratio == 4
        assert attn.latent_eviction_tail_lambda == weight
        assert attn.latent_eviction_tail_window == 512
        assert attn.latent_eviction_score_queries == 512

    assert model.model.layers[0].self_attn._latent_experiment_state == {
        "per_layer": {},
        "method": method,
        "tail_lambda": weight,
        "tail_window_queries": 512,
        "tail_fusion": "percentile_rank",
    }


@pytest.mark.parametrize(
    "method",
    [
        "full_cache",
        "carvekv",
        "hard_eviction",
        "single_l6",
        "single_l12",
        "fixed_ratio",
        "snapkv_mla_adapted",
        "streamingllm",
    ],
)
def test_existing_methods_explicitly_disable_tail_fusion(method):
    model = _fake_model()

    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model,
        method=method,
        target_cache_size=60,
    )

    assert all(
        layer.self_attn.latent_eviction_tail_lambda == 0.0
        for layer in model.model.layers
    )
    assert model.model.layers[0].self_attn._latent_experiment_state["tail_lambda"] == 0.0


def test_tail_fusion_path_uses_configured_window_and_exact_mid_interval():
    calls = []
    tail_full = torch.tensor(
        [[100.0, 1.0, 3.0, 2.0, 200.0], [999.0, 999.0, 999.0, 999.0, 999.0]]
    )

    def compute_tail(q_abs, q_pe, cached_latent, cached_kpe, *, window_queries):
        calls.append(window_queries)
        return tail_full

    stub = SimpleNamespace(
        latent_eviction_tail_lambda=0.35,
        latent_eviction_tail_window=7,
        _compute_observation_window_importance=compute_tail,
    )
    committee = torch.tensor([[30.0, 10.0, 20.0]])
    q_abs = torch.empty(1, 1, 5, 1)
    q_pe = torch.empty(1, 1, 5, 1)
    cache = torch.empty(1, 1, 5, 1)

    actual = DeepseekV2Attention._fuse_committee_with_tail_scores(
        stub,
        committee,
        q_abs,
        q_pe,
        cache,
        cache,
        n_sink=1,
        n_recent=1,
    )

    expected = _rank_fuse_scores(committee, tail_full[:1, 1:4], 0.35)
    torch.testing.assert_close(actual, expected)
    assert calls == [7]


def test_tail_fusion_path_is_inert_when_disabled():
    def unexpected_call(*args, **kwargs):
        raise AssertionError("tail attention should not be computed when lambda is zero")

    stub = SimpleNamespace(
        latent_eviction_tail_lambda=0.0,
        latent_eviction_tail_window=512,
        _compute_observation_window_importance=unexpected_call,
    )
    committee = torch.tensor([[3.0, 1.0, 2.0]])
    tensor = torch.empty(1, 1, 5, 1)

    actual = DeepseekV2Attention._fuse_committee_with_tail_scores(
        stub,
        committee,
        tensor,
        tensor,
        tensor,
        tensor,
        n_sink=1,
        n_recent=1,
    )

    assert actual is committee


def test_tail_fusion_path_rejects_multi_example_batches():
    stub = SimpleNamespace(
        latent_eviction_tail_lambda=0.35,
        latent_eviction_tail_window=512,
        _compute_observation_window_importance=lambda *args, **kwargs: torch.ones(2, 5),
    )
    committee = torch.ones(2, 3)
    tensor = torch.empty(2, 1, 5, 1)

    with pytest.raises(
        ValueError,
        match="tail-hybrid smoke policies require batch size 1",
    ):
        DeepseekV2Attention._fuse_committee_with_tail_scores(
            stub,
            committee,
            tensor,
            tensor,
            tensor,
            tensor,
            n_sink=1,
            n_recent=1,
        )


@pytest.mark.parametrize("method,weight", TAIL_METHODS.items())
def test_adapter_exposes_tail_method_metadata(method, weight):
    from experiments.decision_grade.model_adapter import METHODS, configure_method

    calls = []
    model = SimpleNamespace(
        configure_eviction_experiment=lambda **kwargs: calls.append(kwargs)
    )

    metadata = configure_method(
        model,
        method=method,
        target_entries=60,
        score_queries=512,
    )

    assert method in METHODS
    assert calls == [{
        "enabled": True,
        "method": method,
        "target_cache_size": 60,
        "score_queries": 512,
    }]
    assert metadata["uses_tail_residual"] is True
    assert metadata["tail_lambda"] == weight
    assert metadata["tail_window_queries"] == 512
    assert metadata["tail_fusion"] == "percentile_rank"
    assert metadata["uses_decoupled_rope_logits"] is True
    assert metadata["persistent_expanded_kv"] is False


def test_eviction_stats_include_tail_configuration():
    stub = SimpleNamespace(
        layer_idx=16,
        latent_eviction_tail_lambda=0.35,
        latent_eviction_tail_window=512,
        _latent_experiment_state={"per_layer": {}},
        _latent_last_eviction_stats=None,
    )

    DeepseekV2Attention._record_eviction_stats(
        stub,
        method="tail_hybrid_035",
        final_cache_length=60,
    )

    assert stub._latent_last_eviction_stats["tail_lambda"] == 0.35
    assert stub._latent_last_eviction_stats["tail_window_queries"] == 512
    assert stub._latent_last_eviction_stats["tail_fusion"] == "percentile_rank"
