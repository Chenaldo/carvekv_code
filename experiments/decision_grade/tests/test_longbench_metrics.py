import pytest
import json
from pathlib import Path

from experiments.decision_grade.longbench_metrics import score_example

def test_qa_normalization_and_best_reference():
    assert score_example("qasper","The answer!",["wrong","answer"])==pytest.approx(100)

def test_retrieval_metrics():
    assert score_example("passage_count","There are 7.",["7"])==100
    assert score_example("passage_retrieval_en","Paragraph 3",["Paragraph 3"])==100

def test_code_similarity_exact():
    assert score_example("lcc","return value",["return value"])==100


def test_longbench_config_contains_all_expanded_tasks():
    config_path = Path(__file__).parents[1] / "configs" / "longbench_tasks.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert set(config) == {
        "qasper", "hotpotqa", "gov_report", "qmsum", "passage_count",
        "passage_retrieval_en", "lcc", "repobench-p",
    }
