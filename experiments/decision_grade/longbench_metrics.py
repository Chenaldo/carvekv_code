"""LongBench v1 metrics needed by the selected eight tasks."""

from __future__ import annotations

import difflib
import re
import string
from collections import Counter


def normalize_answer(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1(prediction, truth):
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    if not p or not t: return float(p == t)
    common = sum((Counter(p) & Counter(t)).values())
    if not common: return 0.0
    return 2 * common / (len(p) + len(t))


def rouge_l(prediction, truth):
    try:
        from rouge import Rouge
        return float(Rouge().get_scores([prediction], [truth], avg=True)["rouge-l"]["f"])
    except (ImportError, ValueError, IndexError):
        pass
    p, t = prediction.split(), truth.split()
    if not p or not t: return 0.0
    row = [0] * (len(t) + 1)
    for x in p:
        prev = 0
        for j, y in enumerate(t, 1):
            old = row[j]
            row[j] = prev + 1 if x == y else max(row[j], row[j - 1])
            prev = old
    lcs = row[-1]
    return 2 * lcs / (len(p) + len(t))


def number_score(prediction, truth, retrieval=False):
    if retrieval:
        found = re.findall(r"Paragraph (\d+)", str(truth))
        if not found: return 0.0
        target = found[0]
    else: target = str(truth)
    nums = re.findall(r"\d+", prediction)
    return 0.0 if not nums else sum(n == target for n in nums) / len(nums)


def code_sim(prediction, truth):
    candidate = ""
    for line in prediction.lstrip("\n").splitlines():
        if "`" not in line and "#" not in line and "//" not in line:
            candidate = line; break
    try:
        from fuzzywuzzy import fuzz
        return fuzz.ratio(candidate, truth) / 100.0
    except ImportError:
        return difflib.SequenceMatcher(None, candidate, truth).ratio()


def score_example(task, prediction, answers):
    metric = {"qasper": qa_f1, "hotpotqa": qa_f1,
              "gov_report": rouge_l, "qmsum": rouge_l,
              "passage_count": lambda p, t: number_score(p, t),
              "passage_retrieval_en": lambda p, t: number_score(p, t, True),
              "lcc": code_sim, "repobench-p": code_sim}[task]
    return 100.0 * max(metric(prediction, answer) for answer in answers)
