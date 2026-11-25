r"""Fit a Jevidence probe (paper, Section 2 and Appendix A.1).

The released probes were fitted with the research code on 44,747 training and 2,320 development
questions. Those questions are in the Hugging Face dataset (python -m jevidence.data data --download
--training). A refit with this script comes close to a released probe but does not match it
exactly: jevidence.fit re-implements the research trainer, and the units of the questions with a
JSON context differ from the research pipeline's (data/training/README.md). expected/ holds the
numbers the released probes give.

Input: two JSONL files of questions in the format of the evaluation sets (id, question, options,
units; "dataset" names the data source, and the selection criterion averages over sources). No
answers or evidence marks are needed: the targets are the model's own leave-one-out drops. For every
question the script runs one decision pass (attention at T, ..., T-15) and one pass per unit
(leave-one-out), caches both in <out>.cache.npz, fits one probe per window K in
{1, 3, 5, 6, 7, 8, 9, 11, 13, 15} and keeps the K with the highest criterion on the development
questions. To try it quickly, --train-limit N and --dev-limit N use only the first N questions of
the --train and the --dev file.

--stored-drops takes leave-one-out drops already computed for the same model
(data/training/loo/<model>.json, for gemma4-12b and gemma4-31b). A question found there, with the
same decision and number of units, skips its leave-one-out passes; the others are computed.

The cache holds the passes of exactly the questions it was built from (their ids, with the model
and revision). A run with other questions, for example another limit, stops instead of reusing it.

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


def collect(model: DecisionModel, questions: list[data.Question],
            stored: dict | None = None) -> dict[str, np.ndarray]:
    """Run the decision pass and leave-one-out on every question.

    `stored` maps question ids to {"answer", "drops"} computed before for this model; a question
    found there, with the same decision and as many drops as units, reuses them.

    Returns, over all units of all questions, the attention [units, 16, H] at T, ..., T-15 and the
    leave-one-out drops [units], plus the units per question ("sizes"), the data source of each
    question ("groups") and the question ids ("ids").
    """
    attention, drops, reused = [], [], 0
    # Seconds spent in the decision passes and in the leave-one-out passes.
    seconds = {"decision": 0.0, "leave-one-out": 0.0}
    for i, q in enumerate(questions):
        start = time.perf_counter()
        out = model.run(q.question, q.options, q.units, max(WINDOWS) + 1)
        # [positions, m, H] -> [m, positions, H], so that the units of all questions stack.
        attention.append(out.attention.permute(1, 0, 2).cpu().numpy())
        middle = time.perf_counter()
        known = (stored or {}).get(q.id)
        if (known is not None and known["answer"] == int(np.argmax(out.probs))
                and len(known["drops"]) == len(q.units)):
            drops.append(np.asarray(known["drops"], dtype=np.float64))
            reused += 1
        else:
            drops.append(model.leave_one_out(q.question, q.options, q.units, out.probs))
        seconds["decision"] += middle - start
        seconds["leave-one-out"] += time.perf_counter() - middle
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(questions)}", flush=True)
    per_question = ", ".join(f"{k} {v / max(1, len(questions)):.3f} s" for k, v in seconds.items())
    print(f"  {len(questions)} questions ({reused} with stored drops); per question: {per_question}",
          flush=True)
    sources = sorted({q.dataset for q in questions})
    return {"attention": np.concatenate(attention), "drops": np.concatenate(drops),
            "sizes": np.asarray([len(q.units) for q in questions]),
            "groups": np.asarray([sources.index(q.dataset) for q in questions]),
            "ids": np.asarray([q.id for q in questions])}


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
    ap.add_argument("--train-limit", type=int, default=None, metavar="N",
                    help="use only the first N questions of the --train file (default: all)")
    ap.add_argument("--dev-limit", type=int, default=None, metavar="N",
                    help="use only the first N questions of the --dev file (default: all)")
    ap.add_argument("--stored-drops", default=None, metavar="FILE",
                    help="leave-one-out drops stored for this model (data/training/loo/<model>.json)")
    args = ap.parse_args()

    stored = None
    if args.stored_drops:
        spec = json.loads(Path(args.stored_drops).read_text())
        if (spec["hf_id"], spec["revision"]) != (args.hf_id, args.revision):
            print(f"{args.stored_drops} holds drops of {spec['hf_id']}@{spec['revision']}, not of "
                  f"{args.hf_id}@{args.revision}", file=sys.stderr)
            return 1
        stored = spec["questions"]

    questions = {"train": data.read(args.train)[:args.train_limit],
                 "dev": data.read(args.dev)[:args.dev_limit]}
    model_id = f"{args.hf_id}@{args.revision}"
    # Run the model once and cache what the fits need: "train/attention", ..., "dev/ids".
    cache = Path(args.out).with_suffix(".cache.npz")
    if cache.exists():
        stored = np.load(cache)
        # Reuse the cache only for the same model and exactly the same questions.
        same = "model" in stored.files and str(stored["model"]) == model_id and all(
            f"{part}/ids" in stored.files and stored[f"{part}/ids"].tolist() == [q.id for q in qs]
            for part, qs in questions.items())
        if not same:
            print(f"{cache} holds the passes of another model or other questions (another file or "
                  "limit); delete it, or choose another --out", file=sys.stderr)
            return 1
        print(f"using the passes cached in {cache} (delete it to run the model again)", flush=True)
    else:
        model = DecisionModel.load(args.hf_id, args.revision, args.device, args.model_path)
        parts = {}
        for part, qs in questions.items():
            print(f"{part}: {len(qs)} questions", flush=True)
            parts[part] = collect(model, qs, stored)
        flat = {f"{part}/{k}": v for part, columns in parts.items() for k, v in columns.items()}
        np.savez(cache, layers=np.asarray(model.layers), heads=model.heads, model=model_id, **flat)
        del model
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
