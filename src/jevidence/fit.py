"""Fitting a probe (paper, Section 2 step 3 and Appendix A.1 "Target and fit", "Window selection").

This is a re-implementation of the recipe, for fitting your own probes. It is not the code that
produced the released probes (that code and its 44,747 training questions are not public).

theta minimizes L = -mean over training questions of Corr(s(x), d(x)): the Pearson correlation,
across a question's units, between the scores s_j = theta^T b_j and the leave-one-out drops d_j
(questions with constant drops are left out). Let r be the root mean square of each feature over
the training units, and F = 2H the number of features. The fit works on the scaled features b_j / r
and the weights

    theta~ = theta~_0 + delta / sqrt(F),   theta~_0 = (r / F) / ||r / F||,

starting from delta = 0. theta~_0 puts equal weights on the raw features (their plain sum), at
unit length. The probe's weights on the raw features are theta = theta~ / r.

The fit runs full-batch Adam on delta, with a linear learning-rate warm-up and gradient clipping.
Every EVAL_EVERY steps it computes the selection criterion Q on the development questions and keeps
the best step; it stops after PATIENCE steps without improvement.

The fit is deterministic for a given device and code path, but the optimization amplifies rounding
differences. Implementations that agree to the last bit at step 0 and to about 1e-8 in the first
gradients can stop at different probes (on the paper's Gemma-4-31B-it training features:
development criterion 0.833 here, 0.846 for the original research trainer, 0.844 for the released
probe). Treat a refitted probe as equivalent, not identical, to a released one.

Q (the window-selection criterion): for each development question whose largest drop is at least
INFORMATIVE_DROP, q = max(0, d[top-ranked unit]) / max_j d_j. Q is the mean of q within each group
of questions (the paper's two data sources), averaged over the groups.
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
# A development question counts for Q if removing some unit drops p(answer) at least this much.
INFORMATIVE_DROP = 0.05
EPS = 1e-12


@dataclass
class Questions:
    """Questions in flat form: the units of all questions, one after another.

    features: b_j [units, F]; drops: d_j [units]; sizes: the number of units of each question;
    groups: the group (data source) of each question. Whether a question's drops are constant is
    decided in the precision given (pass the float64 drops); the fit itself runs in float32.
    """
    features: torch.Tensor
    drops: torch.Tensor
    sizes: torch.Tensor
    groups: torch.Tensor

    def __post_init__(self):
        n, width = len(self.sizes), int(self.sizes.max())
        device = self.sizes.device
        # For every unit: the question it belongs to, and its index within that question.
        self.question = torch.repeat_interleave(torch.arange(n, device=device), self.sizes)
        starts = torch.cumsum(self.sizes, 0) - self.sizes
        self.position = torch.arange(len(self.drops), device=device) - starts[self.question]
        # The padded layout: one row per question, one column per unit.
        self.shape = (n, width)
        centered = self.drops - (self.per_question_sum(self.drops) / self.sizes)[self.question]
        self.varying = self.per_question_sum(centered * centered) > 0
        self.features, self.drops = self.features.float(), self.drops.float()

    def padded(self, v: torch.Tensor, fill: float) -> torch.Tensor:
        """Lay out per-unit values as [questions, most units], with `fill` after each question."""
        out = torch.full(self.shape, fill, dtype=v.dtype, device=v.device)
        out[self.question, self.position] = v
        return out

    def per_question_sum(self, v: torch.Tensor) -> torch.Tensor:
        """Sum per-unit values over each question (deterministic, unlike scatter-add on a GPU)."""
        return self.padded(v, 0.0).sum(1)


def pearson(data: Questions, scores: torch.Tensor) -> torch.Tensor:
    """Return Corr(s(x), d(x)) for each question; 0 for a question whose scores are all equal."""
    n = data.sizes.to(scores.dtype)
    # Scores and drops minus their mean within the question.
    s = scores - (data.per_question_sum(scores) / n)[data.question]
    d = data.drops - (data.per_question_sum(data.drops) / n)[data.question]
    var_s = data.per_question_sum(s * s)
    ok = var_s > 0
    # Where the scores are all equal, divide by 1 instead of 0; the result is replaced by 0 below.
    den = torch.where(ok, var_s, torch.ones_like(var_s)).sqrt()
    den = den * data.per_question_sum(d * d).sqrt() + EPS
    return torch.where(ok, data.per_question_sum(s * d) / den, torch.zeros_like(var_s))


@torch.no_grad()
def selection_criterion(data: Questions, scores: torch.Tensor) -> float:
    """Return Q, the window-selection criterion defined at the top of this file."""
    drops = data.padded(data.drops, -float("inf"))
    best = drops.max(1).values
    top_ranked = data.padded(scores, -float("inf")).argmax(1, keepdim=True)
    picked = drops.gather(1, top_ranked)[:, 0]
    q = picked.clamp(min=0) / best.clamp(min=EPS)
    informative = best >= INFORMATIVE_DROP
    means = []
    for g in data.groups.unique().tolist():
        counted = informative & (data.groups == g)
        if counted.any():
            means.append(float(q[counted].mean()))
    return float(np.mean(means))


def fit(train: Questions, dev: Questions, max_steps: int = MAX_STEPS) -> tuple[np.ndarray, dict]:
    """Fit theta on the training questions, keeping the step with the best Q on `dev`.

    Returns theta on the raw features (score = features @ theta), float32, and a log with the best
    step and its criterion.
    """
    # r: the root mean square of each feature.
    r = train.features.pow(2).mean(0).sqrt().clamp(min=1e-8)
    x_train, x_dev = train.features / r, dev.features / r
    # theta~_0: equal weights on the raw features, at unit length.
    theta0 = r * (1.0 / len(r))
    theta0 = theta0 / theta0.norm().clamp(min=EPS)
    step_size = 1.0 / math.sqrt(len(r))
    delta = torch.zeros_like(theta0, requires_grad=True)
    # Questions with constant drops are left out of the loss.
    has_signal = train.varying.float()
    optimizer = torch.optim.Adam([delta], lr=LEARNING_RATE)

    def theta() -> torch.Tensor:
        # theta~ = theta~_0 + delta / sqrt(F)
        return theta0 + delta * step_size

    def criterion() -> float:
        return selection_criterion(dev, x_dev @ theta().detach())

    best = {"criterion": criterion(), "step": 0, "delta": delta.detach().clone()}
    since = 0
    for step in range(1, max_steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, step / WARMUP_STEPS)
        correlations = pearson(train, x_train @ theta())
        loss = -(correlations * has_signal).sum() / has_signal.sum().clamp(min=EPS)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Clip the gradient; skip the step if its norm is not finite.
        grad_norm = torch.nn.utils.clip_grad_norm_([delta], CLIP_NORM)
        if torch.isfinite(grad_norm):
            optimizer.step()
        if step % EVAL_EVERY == 0 or step == max_steps:
            value = criterion()
            if value > best["criterion"] + 1e-9:
                best = {"criterion": value, "step": step, "delta": delta.detach().clone()}
                since = 0
            else:
                since += EVAL_EVERY
            if since >= PATIENCE:
                break
    # theta = theta~ / r
    final = (theta0 + best["delta"] * step_size) / r
    log = {"best_step": best["step"], "criterion": best["criterion"]}
    return final.cpu().numpy().astype(np.float32), log
