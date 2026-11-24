"""Compare a model's evaluation results with the reference numbers behind the paper, cell by cell.

The reference numbers are in expected/<model>.json.

    python scripts/evaluate.py --model qwen3.5-4b      # first: all seven datasets, all questions
    python scripts/reproduce_table.py --model qwen3.5-4b

A cell passes when |ours - expected| <= the tolerance stored in expected/<model>.json (percentage
points). By default the cells are Jevidence (Hit@1, Recall@5, AUROC) and the model's decision
accuracy, per dataset and pooled. --baselines adds the training-free sum and, when evaluate.py
ran with --loo, leave-one-out. Prints the table, writes it to <results>/<model>/table.json, and
exits with 1 if a cell fails or the results are incomplete (a dataset missing, or fewer questions
than released, e.g. after --limit).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jevidence import data, metrics

ROOT = Path(__file__).resolve().parents[1]


# What is compared by default: the method itself and the model's decisions.
DEFAULT_METHODS = ("jevidence", "decision_accuracy")


def compare(records: dict[str, list[dict]], expected: dict, tolerance: float,
            methods: tuple[str, ...] | None = None) -> list[dict]:
    """Compare every cell with the expected value; "all" pools the datasets given.

    `methods` limits the comparison to those methods; None compares every method in the records.
    Returns one row per cell: {method, dataset, metric, ours, expected, diff, pass}.
    """
    groups = {**records, "all": [r for rs in records.values() for r in rs]}
    rows = []
    for group, rs in groups.items():
        for method, cells in metrics.summarize(rs).items():
            if methods is not None and method not in methods:
                continue
            for metric, cell in cells.items():
                ours = cell["value"]
                want = expected["metrics"][method][group][metric]
                rows.append({"method": method, "dataset": group, "metric": metric, "ours": ours,
                             "expected": want, "diff": ours - want,
                             "pass": abs(ours - want) <= tolerance})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="e.g. qwen3.5-4b (a file in expected/)")
    ap.add_argument("--results", default=str(ROOT / "results"),
                    help="the --out folder of evaluate.py")
    ap.add_argument("--baselines", action="store_true",
                    help="also compare the training-free sum and (if present) leave-one-out")
    args = ap.parse_args()
    expected = json.loads((ROOT / "expected" / f"{args.model}.json").read_text())
    folder = Path(args.results) / args.model

    records, problems = {}, []
    for name in data.DATASETS:
        path = folder / f"{name}.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        records[name] = [json.loads(line) for line in lines]
        if len(records[name]) != data.QUESTIONS[name]:
            problems.append(f"{name}: {len(records[name])} of {data.QUESTIONS[name]} questions")
    if problems:
        print(f"incomplete results in {folder} ({'; '.join(problems)}); run scripts/evaluate.py "
              f"--model {args.model} on all datasets without --limit", file=sys.stderr)
        return 1

    tolerance = expected["tolerance_pp"]
    methods = None if args.baselines else DEFAULT_METHODS
    rows = compare(records, expected, tolerance, methods)
    print(f"{args.model}: your run against the paper, in percent. "
          f"A row passes if the two values differ by at most {tolerance} points.\n")
    print(f"| {'method':<17} | {'dataset':<18} | {'metric':<8} "
          f"| {'yours':>6} | {'paper':>6} | {'diff':>6} | result |")
    print(f"|{'-' * 19}|{'-' * 20}|{'-' * 10}|{'-' * 8}|{'-' * 8}|{'-' * 8}|--------|")
    for r in rows:
        result = "pass" if r["pass"] else "FAIL"
        print(f"| {r['method']:<17} | {r['dataset']:<18} | {r['metric']:<8} "
              f"| {r['ours']:6.2f} | {r['expected']:6.2f} | {r['diff']:+6.2f} | {result:<6} |")

    failed = sum(not r["pass"] for r in rows)
    table = {"model": args.model, "tolerance_pp": tolerance, "cells": rows, "failed": failed}
    (folder / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    print(f"\n{len(rows) - failed} of {len(rows)} rows pass. "
          f"Table written to {folder / 'table.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
