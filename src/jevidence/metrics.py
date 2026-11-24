"""Evaluation against human evidence (paper, Section 3 "Evaluation metrics").

A unit is marked if it overlaps an annotated span by at least half the length, in characters, of the
shorter of the two. Units are ranked by decreasing score; exact ties go to the lower unit index.
Per-question metrics are averaged with equal weight per question. Intervals resample contexts:
clusters of questions that share a context (the same "document_id").
"""
from __future__ import annotations

import numpy as np


def marked_units(unit_spans: list[tuple[int, int]],
                 evidence_spans: list[tuple[int, int]]) -> list[int]:
    """Return the indices of the units that overlap an annotated span enough to count as marked.

    Both arguments are character spans [start, end) into the context.
    """
    out = []
    for j, (a, b) in enumerate(unit_spans):
        for s, e in evidence_spans:
            overlap = min(b, e) - max(a, s)
            if overlap > 0 and overlap >= 0.5 * min(b - a, e - s):
                out.append(j)
                break
    return out


def ranking(scores: np.ndarray) -> np.ndarray:
    """Return the unit indices from the highest score down; ties keep context order."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def hit_at(scores: np.ndarray, marked: list[int], k: int = 1) -> float:
    """Return 1 if one of the k top-ranked units is marked, else 0."""
    return float(bool(set(ranking(scores)[:k].tolist()) & set(marked)))


def recall_at(scores: np.ndarray, marked: list[int], k: int) -> float:
    """Return the share of the marked units that are among the k top-ranked units."""
    return len(set(ranking(scores)[:k].tolist()) & set(marked)) / len(marked)


def auroc(scores: np.ndarray, marked: list[int]) -> float:
    """Return P(score of a marked unit > score of an unmarked unit), with ties counted 1/2.

    NaN if either group is empty.
    """
    s = np.asarray(scores, dtype=np.float64)
    is_marked = np.zeros(len(s), dtype=bool)
    is_marked[list(marked)] = True
    pos, neg = s[is_marked], s[~is_marked]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def question_metrics(scores: np.ndarray, marked: list[int]) -> dict[str, float]:
    """Return the metrics of the paper's tables for one question."""
    return {"hit@1": hit_at(scores, marked, 1), "recall@5": recall_at(scores, marked, 5),
            "auroc": auroc(scores, marked)}


def mean(values: list[float]) -> float:
    """Return the mean over the questions where the metric is defined (NaN if there are none)."""
    v = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def bootstrap_interval(values: list[float], clusters: list[str], n: int = 2000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float]:
    """Return the percentile interval of the mean, resampling clusters (contexts) with replacement.

    Undefined (NaN) values are left out of every resampled mean.
    """
    v = np.asarray(values, dtype=np.float64)
    ids, cluster_of = np.unique(np.asarray(clusters), return_inverse=True)
    # For each cluster: the sum of its defined values and their number.
    sums = np.bincount(cluster_of, weights=np.nan_to_num(v), minlength=len(ids))
    counts = np.bincount(cluster_of, weights=np.isfinite(v).astype(float), minlength=len(ids))
    # Each of the n draws picks as many clusters as there are, with replacement.
    draws = np.random.default_rng(seed).integers(0, len(ids), size=(n, len(ids)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


METHODS = ("jevidence", "training_free_sum", "leave_one_out")  # keys of the per-question records
METRICS = ("hit@1", "recall@5", "auroc")


def summarize(records: list[dict], intervals: bool = False) -> dict:
    """Average the per-question metrics of every method, in percent.

    Returns {method: {metric: {"value": percent}}} for every method present in all records, plus
    decision_accuracy. With `intervals`, every cell also has "ci95", a 95% bootstrap interval that
    resamples contexts. A record holds "evidence" (marked unit indices), "decision", "answer",
    "document_id" and one score list per method.
    """
    clusters = [r["document_id"] for r in records] if intervals else None

    def percent(values: list[float]) -> dict:
        out = {"value": 100 * mean(values)}
        if clusters is not None:
            out["ci95"] = [100 * v for v in bootstrap_interval(values, clusters)]
        return out

    table = {}
    for method in METHODS:
        if records and all(method in r for r in records):
            per_question = [question_metrics(np.asarray(r[method]), r["evidence"]) for r in records]
            table[method] = {m: percent([q[m] for q in per_question]) for m in METRICS}
    correct = [float(r["decision"] == r["answer"]) for r in records]
    table["decision_accuracy"] = {"accuracy": percent(correct)}
    return table
