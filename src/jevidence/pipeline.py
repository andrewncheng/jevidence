"""One question from text to a decision and one score per unit, in one pass (paper, Section 2).

    jev = Jevidence.load("qwen3.5-4b")
    result = jev(question, options, context)
    result.decision, result.top(3)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .metrics import ranking
from .model import DecisionModel
from .probe import Probe, linear_scores, training_free_theta
from .prompt import Option, as_option
from .segment import segment

TRAINING_FREE_WINDOW = 3  # Appendix A.2: the training-free sum averages T, T-1, T-2, T-3


@dataclass
class Result:
    options: list[Option]
    probs: np.ndarray         # p(option | x) in option order
    units: list[str]
    scores: np.ndarray        # Jevidence score of each unit, in context order (unnormalized)
    attention: torch.Tensor   # A [positions, m, H] (position 0 = T), the probe's input

    @property
    def decision(self) -> str:
        """Return the key of the option with the highest probability (the first one on ties)."""
        return self.options[int(np.argmax(self.probs))].key

    def top(self, k: int = 3) -> list[int]:
        """Return the indices of the k highest-scoring units (ties: the earlier unit first)."""
        return ranking(self.scores)[:k].tolist()

    def training_free_scores(self) -> np.ndarray:
        """Return the training-free sum of Appendix A.2 for every unit."""
        heads = self.attention.shape[2]
        theta = training_free_theta(heads, TRAINING_FREE_WINDOW)
        return linear_scores(self.attention, TRAINING_FREE_WINDOW, theta)


class Jevidence:
    """A decision model and its probe."""

    def __init__(self, probe: Probe, decision_model: DecisionModel):
        if tuple(decision_model.layers) != probe.layers or decision_model.heads != probe.heads:
            raise ValueError(f"the probe reads layers {probe.layers} ({probe.heads} heads); the "
                             f"model has {decision_model.layers} ({decision_model.heads} heads)")
        if probe.decision_head and not decision_model.has_decision_head:
            raise RuntimeError(f"{probe.hf_id} decides with its own decision head, but its head "
                               "files were not found (they are downloaded with the model; check "
                               "the network or the local copy)")
        self.probe, self.decision_model = probe, decision_model

    @classmethod
    def load(cls, probe: str, device: str = "cuda", model_path: str | None = None) -> "Jevidence":
        """Load a probe (by model name or file) and its decision model at the pinned revision.

        `model_path` is a local copy of that revision. Probes marked not runnable are refused:
        their models need a loader, attention mask or decision readout that this release does not
        have.
        """
        loaded = Probe.load(probe)
        if not loaded.runnable:
            raise NotImplementedError(f"the probe weights for {loaded.hf_id} are included, but "
                                      "this release cannot load that model yet; see the Models "
                                      "section of the README")
        decision_model = DecisionModel.load(loaded.hf_id, loaded.revision, device, model_path)
        return cls(loaded, decision_model)

    def __call__(self, question: str, options: list, context: str | None = None,
                 units: list[str] | None = None) -> Result:
        """Decide the question and score every unit of the context.

        Options are Option(key, text), (key, text) pairs or {"key", "text"} dicts. Give either the
        context (it is cut into units by `segment`) or its units (used as given, in context order).
        """
        units = list(units) if units is not None else segment(context)
        options = [as_option(o) for o in options]
        # The probe and the training-free sum read A at T and at the positions before it.
        positions = max(self.probe.window, TRAINING_FREE_WINDOW) + 1
        out = self.decision_model.run(question, options, units, positions)
        return Result(options, out.probs, units, self.probe.scores(out.attention), out.attention)
