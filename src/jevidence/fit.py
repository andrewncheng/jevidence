"""Fitting a probe (paper, Section 2 step 3 and Appendix A.1 "Target and fit", "Window selection").

This is a re-implementation of the recipe for fitting your own probes; it is not the code that produced the released
probes (that code and its 44,747 training questions are not public).

theta minimizes L = -mean over training questions of Corr(s(x), d(x)), the Pearson correlation across a question's
units between the scores s_j = theta^T b_j and the leave-one-out drops d_j (questions with constant drops are left
out). With r = the root mean square of each feature over the training units and F = 2H features, the fit works on the
scaled features b_j / r and the weights

    theta~ = theta~_0 + delta / sqrt(F),   theta~_0 = (r / F) / ||r / F||   (equal weights on the raw features, i.e.
                                                                             their plain sum, at unit length)

starting from delta = 0; the probe's weights on the raw features are theta = theta~ / r. Full-batch Adam on delta,
with a linear learning-rate warm-up and gradient clipping; every EVAL_EVERY steps the selection criterion Q is
computed on the development questions, the best step is kept, and the fit stops after PATIENCE steps without
improvement. The fit is deterministic for a given device and code path, but the optimization amplifies rounding
differences: implementations that agree to the last bit at step 0 and to about 1e-8 in the first gradients can stop at
different probes (on the paper's Gemma-4-31B-it training features, development criterion 0.833 here, 0.846 for the
original research trainer, 0.844 for the released probe). Treat a refitted probe as equivalent, not identical, to a
released one.

Q (the window-selection criterion): for each development question whose largest drop is at least INFORMATIVE_DROP,
q = max(0, d[top-ranked unit]) / max_j d_j; Q is the mean of q within each group of questions (the paper's two data
sources), averaged over the groups.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

LEARNING_RATE = 0.03
WARMUP_STEPS = 20
CLIP_NORM = 1.0
MAX_STEPS = 3000
PATIENCE = 400
EVAL_EVERY = 20
INFORMATIVE_DROP = 0.05            # a development question counts for Q if removing some unit drops p(answer) this much
EPS = 1e-12


@dataclass
class Questions:
    """Questions in flat form: features b_j [units, F], drops d_j [units], units per question, group per question.
    Whether a question's drops are constant is decided in the precision given (pass the float64 drops); the fit
    itself runs in float32."""
    features: torch.Tensor
    drops: torch.Tensor
    sizes: torch.Tensor
    groups: torch.Tensor

    def __post_init__(self):
        n, width = len(self.sizes), int(self.sizes.max())
        self.question = torch.repeat_interleave(torch.arange(n, device=self.sizes.device), self.sizes)
        starts = torch.cumsum(self.sizes, 0) - self.sizes
        self.position = torch.arange(len(self.drops), device=self.sizes.device) - starts[self.question]
        self.shape = (n, width)
        centered = self.drops - (self.per_question_sum(self.drops) / self.sizes)[self.question]
        self.varying = self.per_question_sum(centered * centered) > 0
        self.features, self.drops = self.features.float(), self.drops.float()

    def padded(self, v: torch.Tensor, fill: float) -> torch.Tensor:
        out = torch.full(self.shape, fill, dtype=v.dtype, device=v.device)
        out[self.question, self.position] = v
        return out

    def per_question_sum(self, v: torch.Tensor) -> torch.Tensor:
        return self.padded(v, 0.0).sum(1)                       # deterministic, unlike scatter-add on a GPU


def pearson(data: Questions, scores: torch.Tensor) -> torch.Tensor:
    """Corr(s(x), d(x)) per question; 0 for a question whose scores are all equal."""
    n = data.sizes.to(scores.dtype)
    s = scores - (data.per_question_sum(scores) / n)[data.question]
    d = data.drops - (data.per_question_sum(data.drops) / n)[data.question]
    var_s = data.per_question_sum(s * s)
    ok = var_s > 0
    den = torch.where(ok, var_s, torch.ones_like(var_s)).sqrt() * data.per_question_sum(d * d).sqrt() + EPS
    return torch.where(ok, data.per_question_sum(s * d) / den, torch.zeros_like(var_s))


@torch.no_grad()
def selection_criterion(data: Questions, scores: torch.Tensor) -> float:
    """Q: share of the largest leave-one-out drop recovered by the top-ranked unit, macro-averaged over groups."""
    drops = data.padded(data.drops, -float("inf"))
    best = drops.max(1).values
    picked = drops.gather(1, data.padded(scores, -float("inf")).argmax(1, keepdim=True))[:, 0]
    q = picked.clamp(min=0) / best.clamp(min=EPS)
    informative = best >= INFORMATIVE_DROP
    means = [float(q[informative & (data.groups == g)].mean()) for g in data.groups.unique().tolist()
             if (informative & (data.groups == g)).any()]
    return float(np.mean(means))


def fit(train: Questions, dev: Questions, max_steps: int = MAX_STEPS) -> tuple[np.ndarray, dict]:
    """theta on the raw features (score = features @ theta) and a log (best step and its criterion)."""
    r = train.features.pow(2).mean(0).sqrt().clamp(min=1e-8)     # root mean square of each feature
    x_train, x_dev = train.features / r, dev.features / r
    theta0 = r * (1.0 / len(r))                                   # theta~_0: equal weights on the raw features ...
    theta0 = theta0 / theta0.norm().clamp(min=EPS)                # ... at unit length
    step_size = 1.0 / math.sqrt(len(r))
    delta = torch.zeros_like(theta0, requires_grad=True)
    has_signal = train.varying.float()                           # questions with constant drops are left out
    optimizer = torch.optim.Adam([delta], lr=LEARNING_RATE)

    def theta() -> torch.Tensor:                                  # theta~ = theta~_0 + delta / sqrt(F)
        return theta0 + delta * step_size

    def criterion() -> float:
        return selection_criterion(dev, x_dev @ theta().detach())

    best = {"criterion": criterion(), "step": 0, "delta": delta.detach().clone()}
    since = 0
    for step in range(1, max_steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, step / WARMUP_STEPS)
        loss = -(pearson(train, x_train @ theta()) * has_signal).sum() / has_signal.sum().clamp(min=EPS)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_([delta], CLIP_NORM)):
            optimizer.step()
        if step % EVAL_EVERY == 0 or step == max_steps:
            value = criterion()
            if value > best["criterion"] + 1e-9:
                best, since = {"criterion": value, "step": step, "delta": delta.detach().clone()}, 0
            else:
                since += EVAL_EVERY
            if since >= PATIENCE:
                break
    final = (theta0 + best["delta"] * step_size) / r                # theta = theta~ / r
    return final.cpu().numpy().astype(np.float32), {"best_step": best["step"], "criterion": best["criterion"]}
