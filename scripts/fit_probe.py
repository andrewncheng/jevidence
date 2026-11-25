r"""Fit a Jevidence probe (paper, Section 2 and Appendix A.1).

The released probes were fitted with the research code on 44,747 training and 2,320 development
questions. Those questions are in the Hugging Face dataset (python -m jevidence.data data --download
--training). A refit with this script comes close to a released probe but does not match it
exactly: jevidence.fit re-implements the research trainer, and for most of these questions the
package's prompt or units differ from the research pipeline's (data/training/README.md).
expected/ holds the numbers the released probes give.

Input: two JSONL files of questions in the format of the evaluation sets (id, question, options,
units; "dataset" names the data source, and the selection criterion averages over sources). No
answers or evidence marks are needed: the targets are the model's own leave-one-out drops. For every
question the script runs one decision pass (attention at T, ..., T-15) and one pass per unit
(leave-one-out), caches both in <out>.cache.npz, fits one probe per window K in
{1, 3, 5, 6, 7, 8, 9, 11, 13, 15} and keeps the K with the highest criterion on the development
questions. To try it quickly, add --limit N: it uses only the first N questions of train.jsonl and of
dev.jsonl (the --train and --dev files).

    python scripts/fit_probe.py --hf-id Qwen/Qwen3.5-4B \
        --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --name my-probe --train data/training/train.jsonl --dev data/training/dev.jsonl \
        --out my-probe.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from jevidence import data
from jevidence.fit import Questions, fit
from jevidence.model import DecisionModel
from jevidence.probe import Probe, features

WINDOWS = (1, 3, 5, 6, 7, 8, 9, 11, 13, 15)


def collect(model: DecisionModel, questions: list[data.Question]) -> dict[str, np.ndarray]:
    """Run the decision pass and leave-one-out on every question.

    Returns, over all units of all questions, the attention [units, 16, H] at T, ..., T-15 and the
    leave-one-out drops [units], plus the units per question ("sizes") and the data source of each
    question ("groups").
    """
    attention, drops = [], []
    # Seconds spent in the decision passes and in the leave-one-out passes.
    seconds = {"decision": 0.0, "leave-one-out": 0.0}
    for i, q in enumerate(questions):
        start = time.perf_counter()
        out = model.run(q.question, q.options, q.units, max(WINDOWS) + 1)
        # [positions, m, H] -> [m, positions, H], so that the units of all questions stack.
        attention.append(out.attention.permute(1, 0, 2).cpu().numpy())
        middle = time.perf_counter()
        drops.append(model.leave_one_out(q.question, q.options, q.units, out.probs))
        seconds["decision"] += middle - start
        seconds["leave-one-out"] += time.perf_counter() - middle
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(questions)}", flush=True)
    per_question = ", ".join(f"{k} {v / max(1, len(questions)):.3f} s" for k, v in seconds.items())
    print(f"  {len(questions)} questions; per question: {per_question}", flush=True)
    sources = sorted({q.dataset for q in questions})
    return {"attention": np.concatenate(attention), "drops": np.concatenate(drops),
            "sizes": np.asarray([len(q.units) for q in questions]),
            "groups": np.asarray([sources.index(q.dataset) for q in questions])}


def as_questions(arrays: dict[str, np.ndarray], window: int, device: str) -> Questions:
    """Build the input of the fit for one window K from the collected arrays."""
    # [units, 16, H] -> [16, units, H], the layout that `features` reads.
    attention = torch.as_tensor(arrays["attention"], device=device).permute(1, 0, 2)
    return Questions(features(attention, window), torch.as_tensor(arrays["drops"], device=device),
                     torch.as_tensor(arrays["sizes"], device=device),
                     torch.as_tensor(arrays["groups"], device=device))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-id", required=True, help="the decision model on the Hugging Face Hub")
    ap.add_argument("--revision", required=True, help="the model commit to pin")
    ap.add_argument("--name", required=True, help="a short name for the probe")
    ap.add_argument("--train", required=True, help="training questions (.jsonl)")
    ap.add_argument("--dev", required=True,
                    help="development questions (.jsonl), for choosing K and early stopping")
    ap.add_argument("--out", required=True, help="the probe file to write (.json)")
    ap.add_argument("--model-path", default=None, help="local copy of the pinned revision")
    ap.add_argument("--device", default="cuda", help="torch device, e.g. cuda")
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="to try it quickly: use only the first N questions of train.jsonl and of "
                         "dev.jsonl (the --train and --dev files)")
    args = ap.parse_args()

    # Run the model once and cache what the fits need: "train/attention", ..., "dev/groups".
    cache = Path(args.out).with_suffix(".cache.npz")
    if not cache.exists():
        model = DecisionModel.load(args.hf_id, args.revision, args.device, args.model_path)
        parts = {}
        for part, path in (("train", args.train), ("dev", args.dev)):
            print(f"{part}: {path}", flush=True)
            parts[part] = collect(model, data.read(path)[:args.limit])
        flat = {f"{part}/{k}": v for part, columns in parts.items() for k, v in columns.items()}
        np.savez(cache, layers=np.asarray(model.layers), heads=model.heads, **flat)
        del model
    else:
        print(f"using the passes cached in {cache} (delete it to run the model again)", flush=True)
    stored = np.load(cache)
    arrays = {}
    for part in ("train", "dev"):
        prefix = part + "/"
        arrays[part] = {k[len(prefix):]: stored[k] for k in stored.files if k.startswith(prefix)}

    results = {}
    for window in WINDOWS:
        train = as_questions(arrays["train"], window, args.device)
        dev = as_questions(arrays["dev"], window, args.device)
        results[window] = fit(train, dev)
        log = results[window][1]
        print(f"K = {window:2d}: criterion {log['criterion']:.4f} "
              f"(best step {log['best_step']})", flush=True)
    # The first maximum, so the smallest K on ties.
    best = max(WINDOWS, key=lambda k: results[k][1]["criterion"])
    layers, heads = tuple(int(i) for i in stored["layers"]), int(stored["heads"])
    theta = results[best][0]
    Probe(args.name, args.hf_id, args.revision, layers, heads, best, theta).save(args.out)
    summary = {"window": best, "criterion": {k: v[1]["criterion"] for k, v in results.items()}}
    Path(args.out).with_suffix(".fit.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"selected K = {best}; probe written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
