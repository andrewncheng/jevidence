"""Run Jevidence on evaluation sets.

One decision pass per question gives the decision, the Jevidence unit scores and the training-free
sum; --loo adds leave-one-out (one more pass per unit).

    python scripts/evaluate.py --model qwen3.5-4b --dataset all --data-dir data --out results

Writes, per dataset, <out>/<model>/<dataset>.jsonl (one record per question: option probabilities,
decision, one score list per method) and <out>/<model>/<dataset>.metrics.json (Hit@1, Recall@5,
AUROC and decision accuracy in percent, with 95% bootstrap intervals that resample contexts), and
prints the same numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from jevidence import data, metrics
from jevidence.pipeline import Jevidence

ROOT = Path(__file__).resolve().parents[1]


def evaluate(jev: Jevidence, questions: list[data.Question], loo: bool) -> list[dict]:
    """Run every question and return one record per question."""
    records = []
    for i, q in enumerate(questions):
        start = time.perf_counter()
        result = jev(q.question, q.options, units=q.units)
        record = {"id": q.id, "document_id": q.document_id, "evidence": list(q.evidence),
                  "probs": result.probs.tolist(), "decision": result.decision, "answer": q.answer,
                  "jevidence": result.scores.tolist(),
                  "training_free_sum": result.training_free_scores().tolist()}
        if loo:
            drops = jev.decision_model.leave_one_out(q.question, q.options, q.units, result.probs)
            record["leave_one_out"] = drops.tolist()
        record["seconds"] = time.perf_counter() - start
        records.append(record)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(questions)}", flush=True)
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="a released probe, e.g. qwen3.5-4b, or a probe .json file")
    ap.add_argument("--dataset", default="all",
                    help=f"'all' or a comma-separated subset of {', '.join(data.DATASETS)}")
    ap.add_argument("--data-dir", default=str(ROOT / "data"),
                    help="folder with the evaluation .jsonl files")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder")
    ap.add_argument("--model-path", default=None,
                    help="local copy of the pinned model revision (default: download)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N questions of each dataset (a smoke test)")
    ap.add_argument("--loo", action="store_true",
                    help="also compute leave-one-out (m extra passes per question)")
    ap.add_argument("--device", default="cuda",
                    help="torch device for the model, e.g. cuda or cuda:1")
    args = ap.parse_args()
    names = list(data.DATASETS) if args.dataset == "all" else args.dataset.split(",")
    jev = Jevidence.load(args.model, args.device, args.model_path)
    out_dir = Path(args.out) / jev.probe.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        questions = data.load(name, args.data_dir)
        questions = questions[:args.limit] if args.limit else questions
        print(f"{jev.probe.name} {name}: {len(questions)} questions", flush=True)
        records = evaluate(jev, questions, args.loo)
        with open(out_dir / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)

        summary = metrics.summarize(records, intervals=True)
        seconds = sum(r["seconds"] for r in records)
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 2**30
        else:
            peak_memory = None
        result = {"model": jev.probe.name, "dataset": name, "questions": len(records),
                  "limit": args.limit, **summary, "seconds": seconds,
                  "peak_gpu_memory_gib": peak_memory}
        (out_dir / f"{name}.metrics.json").write_text(json.dumps(result, indent=1) + "\n")

        cells = []
        for method in (*metrics.METHODS, "decision_accuracy"):
            if method in result:
                for metric, cell in result[method].items():
                    cells.append(f"{method} {metric} {cell['value']:.1f}")
        print(f"{jev.probe.name} {name}: {'  '.join(cells)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
