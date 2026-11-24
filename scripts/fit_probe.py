r"""Fit a Jevidence probe for a decision model on your own questions (paper, Section 2 and Appendix A.1).

NOT REPRODUCIBLE END TO END FROM THIS REPOSITORY: the released probes were fitted on 44,747 training and 2,320
development questions that are not public, with the research code (jevidence.fit is a re-implementation of it). This
script is the recipe; the released probes are the reference, and expected/ holds the numbers they give.

Input: two JSONL files of questions in the format of the evaluation sets (id, question, options, units; "dataset"
names the data source, and the selection criterion averages over sources). No answers or evidence marks are needed:
the targets are the model's own leave-one-out drops. For every question the script runs one decision pass (attention
at T, ..., T-15) and one pass per unit (leave-one-out), caches both in <out>.cache.npz, fits one probe per window K
in {1, 3, 5, 6, 7, 8, 9, 11, 13, 15} and keeps the K with the highest criterion on the development questions.

    python scripts/fit_probe.py --hf-id Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --name my-probe --train train.jsonl --dev dev.jsonl --out my-probe.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from jevidence import data
from jevidence.fit import Questions, fit
from jevidence.model import DecisionModel
from jevidence.probe import Probe, features

WINDOWS = (1, 3, 5, 6, 7, 8, 9, 11, 13, 15)


def collect(model: DecisionModel, questions: list[data.Question]) -> dict[str, np.ndarray]:
    """Attention [units, 16, H] at T..T-15 and leave-one-out drops [units] for every unit of every question."""
    attention, drops = [], []
    for i, q in enumerate(questions):
        out = model.run(q.question, q.options, q.units, max(WINDOWS) + 1)
        attention.append(out.attention.permute(1, 0, 2).cpu().numpy())
        drops.append(model.leave_one_out(q.question, q.options, q.units, out.probs))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(questions)}", flush=True)
    sources = sorted({q.dataset for q in questions})
    return {"attention": np.concatenate(attention), "drops": np.concatenate(drops),
            "sizes": np.asarray([len(q.units) for q in questions]),
            "groups": np.asarray([sources.index(q.dataset) for q in questions])}


def as_questions(arrays: dict[str, np.ndarray], window: int, device: str) -> Questions:
    a = torch.as_tensor(arrays["attention"], device=device).permute(1, 0, 2)               # [16, units, H]
    return Questions(features(a, window), torch.as_tensor(arrays["drops"], device=device),
                     torch.as_tensor(arrays["sizes"], device=device), torch.as_tensor(arrays["groups"], device=device))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-id", required=True, help="the decision model on the Hugging Face Hub")
    ap.add_argument("--revision", required=True, help="the model commit to pin")
    ap.add_argument("--name", required=True, help="a short name for the probe")
    ap.add_argument("--train", required=True, help="training questions (.jsonl)")
    ap.add_argument("--dev", required=True, help="development questions (.jsonl), for choosing K and early stopping")
    ap.add_argument("--out", required=True, help="the probe file to write (.json)")
    ap.add_argument("--model-path", default=None, help="local copy of the pinned revision")
    ap.add_argument("--device", default="cuda", help="torch device, e.g. cuda")
    a = ap.parse_args()
    cache = Path(a.out).with_suffix(".cache.npz")
    if not cache.exists():
        model = DecisionModel.load(a.hf_id, a.revision, a.device, a.model_path)
        parts = {part: collect(model, data.read(path)) for part, path in (("train", a.train), ("dev", a.dev))}
        np.savez(cache, layers=np.asarray(model.layers), heads=model.heads,
                 **{f"{part}/{k}": v for part, d in parts.items() for k, v in d.items()})
        del model
    stored = np.load(cache)
    arrays = {part: {k[len(part) + 1:]: stored[k] for k in stored.files if k.startswith(part + "/")}
              for part in ("train", "dev")}
    results = {}
    for window in WINDOWS:
        results[window] = fit(as_questions(arrays["train"], window, a.device),
                              as_questions(arrays["dev"], window, a.device))
        print(f"K = {window:2d}: criterion {results[window][1]['criterion']:.4f} "
              f"(best step {results[window][1]['best_step']})", flush=True)
    best = max(WINDOWS, key=lambda k: results[k][1]["criterion"])               # first maximum = smallest K on ties
    layers, heads = tuple(int(i) for i in stored["layers"]), int(stored["heads"])
    Probe(a.name, a.hf_id, a.revision, layers, heads, best, results[best][0]).save(a.out)
    summary = {"window": best, "criterion": {k: v[1]["criterion"] for k, v in results.items()}}
    Path(a.out).with_suffix(".fit.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"selected K = {best}; probe written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
