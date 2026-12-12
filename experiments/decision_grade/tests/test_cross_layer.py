import pytest
from experiments.decision_grade.cross_layer_persistence import (
    binned_spearman,
    build_pair_record,
    eligibility_counts,
    normalize_visibility_scores,
    spearman,
    topk_jaccard,
    summarize_records,
    uniform_causal_expected_mass,
    validate_cross_layer_grid,
    cross_sample_complete,
    write_report_files,
)
from experiments.decision_grade.datasets import deterministic_windows

def test_pair_metrics_known_vectors():
    assert spearman([1,2,3],[1,2,3]) == pytest.approx(1.0)
    value, overlap, union = topk_jaccard([4,3,2,1],[4,3,1,2],.5)
    assert (value, overlap, union) == (1.0,2,2)

def test_summary_groups_domains_and_pairs():
    records=[{"domain":"code","layer_a":0,"layer_b":1,"spearman":x,"jaccard":x} for x in (.4,.6)]
    result=summarize_records(records,seed=1)
    assert len(result)==2
    assert {r["metric"] for r in result}=={"spearman","jaccard"}


class _TokenizeChars:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))


def test_candidate_limit_stops_smoke_corpus_scan():
    seen = []
    def records():
        for i in range(100):
            seen.append(i)
            yield {"text": "x" * 20}
    windows = deterministic_windows(
        records(), _TokenizeChars(), text_field="text", domain="natural",
        window_size=10, min_tokens=10, count=2, seed=1,
        candidate_window_limit=4,
    )
    assert len(windows) == 2
    assert len(seen) < 100


def test_cross_layer_grid_requires_every_unique_pair():
    samples = [{"sample_id": "a"}, {"sample_id": "b"}]
    layers = [0, 1, 2]
    rows = [{"sample_id": sample["sample_id"], "layer_a": a, "layer_b": b}
            for sample in samples for a, b in ((0, 1), (0, 2), (1, 2))]
    assert validate_cross_layer_grid(rows, samples, layers) == 6
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_cross_layer_grid(rows[:-1], samples, layers)
    with pytest.raises(RuntimeError, match="duplicate"):
        validate_cross_layer_grid(rows + [rows[0]], samples, layers)


def test_completed_cross_sample_can_be_skipped_on_resume():
    layers=[0,1,2]
    rows=[{"sample_id":"a","layer_a":a,"layer_b":b} for a,b in ((0,1),(0,2),(1,2))]
    assert cross_sample_complete(rows,"a",layers)
    assert not cross_sample_complete(rows[:-1],"a",layers)


def test_cross_layer_latex_visibly_labels_sample_size(tmp_path):
    write_report_files(
        tmp_path, [], [0, 1],
        "Cross-layer persistence: 80 4096-token windows (40 per domain)",
    )
    latex = (tmp_path / "summary.tex").read_text(encoding="utf-8")
    assert "\\multicolumn" in latex
    assert "80 4096-token windows" in latex


def test_cross_layer_report_writes_paper_number_contract(tmp_path):
    summary = [{
        "domain": "code", "layer_a": 0, "layer_b": 1,
        "metric": "eligibility_normalized_spearman",
        "mean": 0.7, "std": 0.0, "median": 0.7,
        "ci95_low": 0.7, "ci95_high": 0.7, "n": 1,
    }]
    write_report_files(tmp_path, summary, [0, 1])
    payload = __import__("json").loads(
        (tmp_path / "paper_numbers.json").read_text(encoding="utf-8")
    )
    assert payload["cross_layer_control"][0]["mean"] == pytest.approx(0.7)


def test_eligibility_counts_follow_sampled_causal_rows():
    counts = eligibility_counts([0, 2, 4], n_tokens=6)
    assert counts.tolist() == [3, 2, 2, 1, 1, 0]


def test_visibility_normalization_uses_identical_nonzero_candidate_set():
    raw, normalized, eligible = normalize_visibility_scores(
        attention_mass=[6.0, 4.0, 2.0, 1.0, 1.0, 99.0],
        value_norm=[1.0] * 6,
        eligibility=[3, 2, 2, 1, 1, 0],
    )
    assert eligible.tolist() == [True, True, True, True, True, False]
    assert raw.tolist() == pytest.approx([6.0, 4.0, 2.0, 1.0, 1.0])
    assert normalized.tolist() == pytest.approx([2.0, 2.0, 1.0, 1.0, 1.0])


def test_uniform_causal_null_is_not_just_eligibility_count():
    expected = uniform_causal_expected_mass([0, 2, 4], n_tokens=6)
    assert expected.tolist() == pytest.approx([
        1.0 + 1.0 / 3.0 + 1.0 / 5.0,
        1.0 / 3.0 + 1.0 / 5.0,
        1.0 / 3.0 + 1.0 / 5.0,
        1.0 / 5.0,
        1.0 / 5.0,
        0.0,
    ])


def test_binned_spearman_controls_coarse_position_trend():
    value = binned_spearman(
        [1.0, 2.0, 10.0, 11.0],
        [2.0, 1.0, 11.0, 10.0],
        bins=2,
    )
    assert value == pytest.approx(-1.0)


def test_pair_record_reports_raw_normalized_and_position_controls():
    layer_a = {
        "attention_mass": [[9.0, 4.0, 1.0, 1.0]],
        "value_norm": [[1.0, 1.0, 1.0, 1.0]],
        "eligibility": [[3, 2, 1, 0]],
        "sample_positions": [0, 1, 2],
    }
    layer_b = {
        "attention_mass": [[6.0, 2.0, 0.5, 0.0]],
        "value_norm": [[1.0, 1.0, 1.0, 1.0]],
        "eligibility": [[3, 2, 1, 0]],
        "sample_positions": [0, 1, 2],
    }

    record = build_pair_record(layer_a, layer_b, topk_ratio=1 / 3, position_bins=2)

    assert record["eligible_tokens"] == 3
    assert record["zero_eligibility_tokens"] == 1
    assert record["raw_spearman"] == pytest.approx(1.0)
    assert record["eligibility_normalized_spearman"] == pytest.approx(1.0)
    assert record["raw_jaccard"] == pytest.approx(1.0)
    assert record["eligibility_normalized_jaccard"] == pytest.approx(1.0)
    assert "raw_position_binned_spearman" in record
    assert "uniform_raw_spearman_a" in record
