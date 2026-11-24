"""The Jevidence probe (paper, Eq. 3 and Appendix A.1): a linear score per unit,

    b_j(x) = [ A_T(x)[j, :] | (1/K) sum_{k=1..K} A_{T-k}(x)[j, :] ]  in R^{2H}      (row j of B(x), Eq. 3)
    s_j(x) = theta^T b_j(x)                                                          (one weight per feature, no bias)

and the training-free sum of Appendix A.2, which is the same score with fixed weights. Scores are not normalized;
only their order within one question means something.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROBES = Path(__file__).resolve().parent / "probes"          # the released probes, one JSON file per model


@dataclass(frozen=True)
class Probe:
    name: str                    # short model name, e.g. "qwen3.5-4b"
    hf_id: str                   # decision model on the Hugging Face Hub
    revision: str                # pinned commit of that model
    layers: tuple[int, ...]      # the global-attention layers whose heads are read
    heads: int                   # H: total number of heads in those layers
    window: int                  # K: positions before T whose attention is averaged
    theta: np.ndarray            # 2H weights, float32: H for A_T, then H for the mean over T-1..T-K
    runnable: bool = True        # False: this release cannot load the probe's model (the System One models), so
                                 # Jevidence.load refuses the probe; the file then has "runnable": false

    @classmethod
    def load(cls, name_or_path: str | Path) -> "Probe":
        """A released probe by model name ("qwen3.5-4b") or any probe file by path; the weights' sha256 is checked."""
        path = Path(name_or_path) if str(name_or_path).endswith(".json") else PROBES / f"{name_or_path}.json"
        spec = json.loads(path.read_text())
        theta = np.asarray(spec["theta"], dtype=np.float32)
        if weights_sha256(theta) != spec["theta_sha256"]:
            raise ValueError(f"{path}: probe weights do not match their checksum")
        runnable = spec.get("runnable", True)
        if not isinstance(runnable, bool):
            raise ValueError(f"{path}: \"runnable\" must be true or false, found {runnable!r}")
        probe = cls(spec["name"], spec["hf_id"], spec["revision"], tuple(spec["layers"]), spec["heads"],
                    spec["window"], theta, runnable)
        if theta.shape != (2 * probe.heads,):
            raise ValueError(f"{path}: expected {2 * probe.heads} weights, found {theta.shape}")
        return probe

    def save(self, path: str | Path) -> None:
        spec = {"name": self.name, "hf_id": self.hf_id, "revision": self.revision, "layers": list(self.layers),
                "heads": self.heads, "window": self.window}
        if not self.runnable:
            spec["runnable"] = False                          # written only when false: runnable files keep the format
        spec |= {"theta": [float(v) for v in self.theta], "theta_sha256": weights_sha256(self.theta)}
        Path(path).write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in spec.items()) + "\n}\n")

    def scores(self, attention: torch.Tensor) -> np.ndarray:
        """Unit scores from A [>= K+1 positions, m, H] (position 0 = T); higher = more likely evidence."""
        return linear_scores(attention, self.window, self.theta)


def features(attention: torch.Tensor, window: int) -> torch.Tensor:
    """B(x) [m, 2H] from A [positions, m, H] with A[0] = A_T and A[k] = A_{T-k}."""
    if attention.shape[0] <= window:
        raise ValueError(f"need attention at T and {window} positions before it, got {attention.shape[0]} positions")
    return torch.cat([attention[0], attention[1:window + 1].mean(0)], dim=1)


def linear_scores(attention: torch.Tensor, window: int, theta: np.ndarray) -> np.ndarray:
    b = features(attention, window).double()
    return (b @ torch.as_tensor(theta, dtype=torch.float64, device=b.device)).cpu().numpy()


def training_free_theta(heads: int, window: int = 3) -> np.ndarray:
    """Appendix A.2: s_j = (1/(K+1)) sum_{k=0..K} sum_h A_{T-k}[j, h] is theta^T b_j with
    theta = (1/(K+1)) (1, ..., 1, K, ..., K). The paper uses K = 3."""
    return np.concatenate([np.full(heads, 1.0), np.full(heads, float(window))]) / (window + 1)


def weights_sha256(theta: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(theta, dtype="<f4").tobytes()).hexdigest()
