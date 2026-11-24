"""Compare a model's evaluation results with the reference numbers behind the paper (expected/<model>.json), cell
by cell.

    python scripts/evaluate.py --model qwen3.5-4b          # first: all seven datasets, all questions
    python scripts/reproduce_table.py --model qwen3.5-4b

A cell passes when |ours - expected| <= the tolerance stored in expected/<model>.json (percentage points). Methods:
Jevidence and the training-free sum always; leave-one-out when evaluate.py ran with --loo; decision accuracy.
Prints the table, writes it to <results>/<model>/table.json, and exits with 1 if a cell fails or the results are
incomplete (a dataset missing, or fewer questions than released, e.g. after --limit).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jevidence import data, metrics

ROOT = Path(__file__).resolve().parents[1]


def compare(records: dict[str, list[dict]], expected: dict, tolerance: float) -> list[dict]:
    """One row per cell: {method, dataset, metric, ours, expected, diff, pass}; "all" pools the datasets given."""
    groups = {**records, "all": [r for rs in records.values() for r in rs]}
    rows = []
    for group, rs in groups.items():
        for method, cells in metrics.summarize(rs).items():
            for metric, cell in cells.items():
                want = expected["metrics"][method][group][metric]
                rows.append({"method": method, "dataset": group, "metric": metric, "ours": cell["value"],
                             "expected": want, "diff": cell["value"] - want,
                             "pass": abs(cell["value"] - want) <= tolerance})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="e.g. qwen3.5-4b (a file in expected/)")
    ap.add_argument("--results", default=str(ROOT / "results"), help="the --out folder of evaluate.py")
    a = ap.parse_args()
    expected = json.loads((ROOT / "expected" / f"{a.model}.json").read_text())
    folder = Path(a.results) / a.model
    records, problems = {}, []
    for name in data.DATASETS:
        path = folder / f"{name}.jsonl"
        records[name] = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        if len(records[name]) != data.QUESTIONS[name]:
            problems.append(f"{name}: {len(records[name])} of {data.QUESTIONS[name]} questions")
    if problems:
        print(f"incomplete results in {folder} ({'; '.join(problems)}); run scripts/evaluate.py --model {a.model} "
              "on all datasets without --limit", file=sys.stderr)
        return 1
    rows = compare(records, expected, expected["tolerance_pp"])
    print(f"{a.model}: ours vs expected, percent; a cell passes if |diff| <= {expected['tolerance_pp']} points")
    print(f"{'method':<19}{'dataset':<20}{'metric':<10}{'ours':>9}{'expected':>9}{'diff':>8}  result")
    for r in rows:
        print(f"{r['method']:<19}{r['dataset']:<20}{r['metric']:<10}{r['ours']:9.2f}{r['expected']:9.2f}"
              f"{r['diff']:+8.2f}  {'pass' if r['pass'] else 'FAIL'}")
    failed = sum(not r["pass"] for r in rows)
    (folder / "table.json").write_text(json.dumps({"model": a.model, "tolerance_pp": expected["tolerance_pp"],
                                                   "cells": rows, "failed": failed}, indent=1) + "\n")
    print(f"{len(rows) - failed}/{len(rows)} cells pass; table written to {folder / 'table.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
