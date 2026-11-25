import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from jevidence import data
from jevidence.probe import Probe

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fit_probe.py"


def fit_probe():
    spec = importlib.util.spec_from_file_location("fit_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_questions(path: Path, prefix: str, n: int) -> list[dict]:
    options = [{"key": "x", "text": "X."}, {"key": "y", "text": "Y."}]
    rows = [{"id": f"{prefix}-{i}", "dataset": "ab"[i % 2], "question": "Q?", "options": options,
             "units": [f"Unit {j}. " for j in range(3 + i % 3)]} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def cached_passes(rows: list[dict], part: str, rng) -> dict:
    """What collect() stores for these questions, with random attention and drops it explains."""
    sizes = np.asarray([len(r["units"]) for r in rows])
    attention = rng.random((sizes.sum(), 16, 2)).astype(np.float32)
    drops = attention[:, 0, 0] + 0.01 * rng.standard_normal(sizes.sum())
    return {f"{part}/attention": attention, f"{part}/drops": drops, f"{part}/sizes": sizes,
            f"{part}/groups": np.asarray(["ab".index(r["dataset"]) for r in rows]),
            f"{part}/ids": np.asarray([r["id"] for r in rows])}


def test_the_cache_is_reused_only_for_the_same_model_and_questions(tmp_path, monkeypatch, capsys):
    script = fit_probe()
    rng = np.random.default_rng(0)
    train = write_questions(tmp_path / "train.jsonl", "t", 30)
    dev = write_questions(tmp_path / "dev.jsonl", "d", 10)
    out = tmp_path / "probe.json"
    # The passes of the first 20 training and all 10 development questions.
    arrays = {**cached_passes(train[:20], "train", rng), **cached_passes(dev, "dev", rng)}
    np.savez(out.with_suffix(".cache.npz"), layers=np.asarray([3]), heads=2, model="org/m@abc",
             **arrays)
    args = ["fit_probe.py", "--hf-id", "org/m", "--revision", "abc", "--name", "p", "--train",
            str(tmp_path / "train.jsonl"), "--dev", str(tmp_path / "dev.jsonl"), "--out", str(out),
            "--device", "cpu"]
    # Another limit, or no limit: the cache holds other questions, so the script stops.
    for extra in ([], ["--train-limit", "10"], ["--train-limit", "20", "--dev-limit", "5"]):
        monkeypatch.setattr("sys.argv", args + extra)
        assert script.main() == 1 and "other questions" in capsys.readouterr().err
    # Another model: also stops.
    monkeypatch.setattr("sys.argv", args + ["--train-limit", "20", "--revision", "def"])
    assert script.main() == 1
    assert not out.exists()
    # The same questions: the cached passes are fitted, without loading a model.
    monkeypatch.setattr("sys.argv", args + ["--train-limit", "20"])
    assert script.main() == 0
    probe = Probe.load(out)
    assert probe.heads == 2 and probe.layers == (3,) and probe.window in script.WINDOWS


class StubModel:
    """Stands in for DecisionModel: fixed probabilities, counts the leave-one-out calls."""

    def __init__(self):
        self.leave_one_out_calls = []

    def run(self, question, options, units, positions):
        return SimpleNamespace(probs=np.asarray([0.7, 0.3]),
                               attention=torch.ones(positions, len(units), 2))

    def leave_one_out(self, question, options, units, probs):
        self.leave_one_out_calls.append(len(units))
        return np.zeros(len(units))


def test_stored_drops_replace_only_the_matching_questions(tmp_path):
    script = fit_probe()
    write_questions(tmp_path / "q.jsonl", "q", 4)
    questions = data.read(tmp_path / "q.jsonl")
    sizes = [len(q.units) for q in questions]
    stored = {"q-0": {"answer": 0, "drops": [0.5] * sizes[0]},
              # Another decision, or another number of units: computed again.
              "q-1": {"answer": 1, "drops": [0.5] * sizes[1]},
              "q-2": {"answer": 0, "drops": [0.5] * (sizes[2] + 1)}}
    model = StubModel()
    arrays = script.collect(model, questions, stored)
    assert model.leave_one_out_calls == sizes[1:]
    assert arrays["drops"][:sizes[0]].tolist() == [0.5] * sizes[0]
    assert not arrays["drops"][sizes[0]:].any()
