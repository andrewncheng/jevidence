"""One question, from text to a decision and one score per unit, in a single forward pass (paper, Section 2).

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

TRAINING_FREE_WINDOW = 3          # Appendix A.2: the training-free sum averages T, T-1, T-2, T-3


@dataclass
class Result:
    options: list[Option]
    probs: np.ndarray             # p(option | x) in option order
    units: list[str]
    scores: np.ndarray            # Jevidence score of each unit, in document order (unnormalized)
    attention: torch.Tensor       # A [positions, m, H] (position 0 = T), the probe's input

    @property
    def decision(self) -> str:
        return self.options[int(np.argmax(self.probs))].key

    def top(self, k: int = 3) -> list[int]:
        """Indices of the k highest-scoring units (ties: document order)."""
        return ranking(self.scores)[:k].tolist()

    def training_free_scores(self) -> np.ndarray:
        heads = self.attention.shape[2]
        return linear_scores(self.attention, TRAINING_FREE_WINDOW, training_free_theta(heads, TRAINING_FREE_WINDOW))


class Jevidence:
    """A decision model and its probe."""

    def __init__(self, probe: Probe, decision_model: DecisionModel):
        if tuple(decision_model.layers) != probe.layers or decision_model.heads != probe.heads:
            raise ValueError(f"the probe reads layers {probe.layers} ({probe.heads} heads); the model has "
                             f"{decision_model.layers} ({decision_model.heads} heads)")
        self.probe, self.decision_model = probe, decision_model

    @classmethod
    def load(cls, probe: str, device: str = "cuda", model_path: str | None = None) -> "Jevidence":
        """A released probe by model name (or a probe file) and its decision model at the pinned revision
        (`model_path`: a local copy of that revision). Probes marked not runnable (the System One models) are refused:
        their models need a loader, attention mask or decision readout that this release does not have."""
        p = Probe.load(probe)
        if not p.runnable:
            raise NotImplementedError(f"the probe weights for {p.hf_id} are included, but this release cannot load that "
                                      "model yet; see the Models section of the README")
        return cls(p, DecisionModel.load(p.hf_id, p.revision, device, model_path))

    def __call__(self, question: str, options: list, context: str | None = None,
                 units: list[str] | None = None) -> Result:
        """Decide and score the units. Options are Option(key, text), (key, text) pairs or {"key", "text"} dicts.
        Give the context, i.e. the document text (it is segmented), or its units (used as given)."""
        units = list(units) if units is not None else segment(context)
        options = [as_option(o) for o in options]
        out = self.decision_model.run(question, options, units, max(self.probe.window, TRAINING_FREE_WINDOW) + 1)
        return Result(options, out.probs, units, self.probe.scores(out.attention), out.attention)
