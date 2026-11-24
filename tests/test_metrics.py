import math

import numpy as np
import pytest

from jevidence.metrics import auroc, bootstrap_interval, hit_at, marked_units, ranking, recall_at, summarize


def test_ranking_breaks_ties_by_document_order():
    assert ranking(np.array([0.1, 0.5, 0.5, 0.2])).tolist() == [1, 2, 3, 0]


def test_hit_and_recall():
    s = np.array([0.9, 0.1, 0.8, 0.3, 0.7])                     # ranking: 0, 2, 4, 3, 1
    assert hit_at(s, [2], 1) == 0.0 and hit_at(s, [2], 2) == 1.0
    assert recall_at(s, [2, 1], 2) == 0.5 and recall_at(s, [2, 1], 5) == 1.0
    assert hit_at(np.array([0.5, 0.5]), [1], 1) == 0.0            # tie -> unit 0 is ranked first


def test_auroc_counts_ties_as_half():
    assert auroc(np.array([0.9, 0.1, 0.5]), [0]) == 1.0
    assert auroc(np.array([0.9, 0.1, 0.5]), [1]) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.1]), [0]) == 0.75           # (0.5 + 1) / 2
    assert math.isnan(auroc(np.array([0.2, 0.3]), [0, 1]))


def test_marked_units_need_half_of_the_shorter_span():
    units = [(0, 10), (10, 30), (30, 34)]
    assert marked_units(units, [(5, 12)]) == [0]                  # overlaps 5 and 2 chars; the shorter span has 7
    assert marked_units(units, [(25, 40)]) == [2]                 # overlaps 5 of a needed 7.5, and 4 of 2
    assert marked_units(units, [(31, 33)]) == [2]                 # a span inside a unit
    assert marked_units(units, [(10, 10)]) == []


def test_summarize_and_interval():
    records = [{"jevidence": s, "evidence": [0], "decision": d, "answer": "yes", "document_id": c}
               for s, d, c in [([0.9, 0.1], "yes", "a"), ([0.2, 0.8], "no", "b"), ([0.6, 0.4], "yes", "b")]]
    out = summarize(records, intervals=True)
    assert set(out) == {"jevidence", "decision_accuracy"}
    assert out["jevidence"]["hit@1"]["value"] == pytest.approx(100 * 2 / 3)
    assert out["decision_accuracy"]["accuracy"]["value"] == pytest.approx(100 * 2 / 3)
    lo, hi = out["jevidence"]["hit@1"]["ci95"]
    assert 0 <= lo <= out["jevidence"]["hit@1"]["value"] <= hi <= 100
    assert bootstrap_interval([1.0, 1.0], ["x", "y"]) == (1.0, 1.0)
