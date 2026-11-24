"""The Jevidence probe (paper, Eq. 3 and Appendix A.1): a linear score per unit,

    b_j(x) = [ A_T(x)[j, :] | (1/K) sum_{k=1..K} A_{T-k}(x)[j, :] ]  in R^{2H}   (row j of B(x))
    s_j(x) = theta^T b_j(x)                               (one weight per feature, no bias)

and the training-free sum of Appendix A.2, which is the same score with fixed weights. Scores are
not normalized; only their order within one question means something.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# The released probes, one JSON file per model.
PROBES = Path(__file__).resolve().parent / "probes"


@dataclass(frozen=True)
class Probe:
    name: str                # short model name, e.g. "qwen3.5-4b"
    hf_id: str               # decision model on the Hugging Face Hub
    revision: str            # pinned commit of that model
    layers: tuple[int, ...]  # the global-attention layers whose heads are read
    heads: int               # H: total number of heads in those layers
    window: int              # K: positions before T whose attention is averaged
    theta: np.ndarray        # 2H weights, float32: H for A_T, then H for the mean over T-1..T-K
    # False if this release cannot load the probe's model (the System One models). Jevidence.load
    # then refuses the probe; the file has "runnable": false.
    runnable: bool = True
    # True if the model decides with its own decision head (the Jeff 1.1 models, jeff.py); the
    # file then has "decision_head": true. Jevidence refuses to run such a model without its head.
    decision_head: bool = False

    @classmethod
    def load(cls, name_or_path: str | Path) -> "Probe":
        """Load a released probe by model name ("qwen3.5-4b") or any probe file by path.

        The weights must match their sha256 in the file.
        """
        if str(name_or_path).endswith(".json"):
            path = Path(name_or_path)
        else:
            path = PROBES / f"{name_or_path}.json"
        spec = json.loads(path.read_text())
        theta = np.asarray(spec["theta"], dtype=np.float32)
        if weights_sha256(theta) != spec["theta_sha256"]:
            raise ValueError(f"{path}: probe weights do not match their checksum")
        runnable = spec.get("runnable", True)
        if not isinstance(runnable, bool):
            raise ValueError(f"{path}: \"runnable\" must be true or false, found {runnable!r}")
        probe = cls(name=spec["name"], hf_id=spec["hf_id"], revision=spec["revision"],
                    layers=tuple(spec["layers"]), heads=spec["heads"], window=spec["window"],
                    theta=theta, runnable=runnable,
                    decision_head=bool(spec.get("decision_head", False)))
        if theta.shape != (2 * probe.heads,):
            raise ValueError(f"{path}: expected {2 * probe.heads} weights, found {theta.shape}")
        return probe

    def save(self, path: str | Path) -> None:
        """Write the probe file: one key per line, in the order of the released files."""
        spec = {"name": self.name, "hf_id": self.hf_id, "revision": self.revision,
                "layers": list(self.layers), "heads": self.heads, "window": self.window}
        # Each flag is written only when it differs from its default, so that other files keep
        # their format.
        if not self.runnable:
            spec["runnable"] = False
        if self.decision_head:
            spec["decision_head"] = True
        spec["theta"] = [float(v) for v in self.theta]
        spec["theta_sha256"] = weights_sha256(self.theta)
        lines = [f" {json.dumps(key)}: {json.dumps(value)}" for key, value in spec.items()]
        Path(path).write_text("{\n" + ",\n".join(lines) + "\n}\n")

    def scores(self, attention: torch.Tensor) -> np.ndarray:
        """Score every unit from A [>= K+1 positions, m, H] (position 0 = T); higher = evidence."""
        return linear_scores(attention, self.window, self.theta)


def features(attention: torch.Tensor, window: int) -> torch.Tensor:
    """Build B(x) [m, 2H] from A [positions, m, H], where A[0] = A_T and A[k] = A_{T-k}."""
    if attention.shape[0] <= window:
        raise ValueError(f"need attention at T and {window} positions before it, "
                         f"got {attention.shape[0]} positions")
    readout = attention[0]
    window_mean = attention[1:window + 1].mean(0)
    return torch.cat([readout, window_mean], dim=1)


def linear_scores(attention: torch.Tensor, window: int, theta: np.ndarray) -> np.ndarray:
    """Return B(x) @ theta, computed in float64: one score per unit."""
    b = features(attention, window).double()
    weights = torch.as_tensor(theta, dtype=torch.float64, device=b.device)
    return (b @ weights).cpu().numpy()


def training_free_theta(heads: int, window: int = 3) -> np.ndarray:
    """Return the weights of the training-free sum (Appendix A.2; the paper uses K = 3).

    s_j = (1/(K+1)) sum_{k=0..K} sum_h A_{T-k}[j, h] equals theta^T b_j with
    theta = (1/(K+1)) (1, ..., 1, K, ..., K).
    """
    return np.concatenate([np.full(heads, 1.0), np.full(heads, float(window))]) / (window + 1)


def weights_sha256(theta: np.ndarray) -> str:
    """Return the sha256 of the weights as little-endian float32 bytes."""
    return hashlib.sha256(np.asarray(theta, dtype="<f4").tobytes()).hexdigest()
