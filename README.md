<h1 align="center">Jevidence</h1>

<p align="center">
  Enabling evidence for fast decisions at scale.
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="PyTorch 2.13" src="https://img.shields.io/badge/pytorch-2.13-orange">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b>
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="#models-and-data">Models and data</a> ·
  <a href="#citation">Citation</a>
</b></p>

<p align="center">
  <img src="assets/teaser.svg" width="92%" alt="A question, the model's decision, and the context with its two top-ranked sentences highlighted">
</p>

A language model is given a context, a question and answer options, and picks one option. Jevidence ranks the
sentences of the context by how much that decision rests on them. It reads the attention the model computed while
deciding, so the decision and the ranking come from one forward pass.

Code for the paper *Jevidence: Evidence for System One Model Decisions*.

## Installation

Requirements: Linux, Python 3.12, and one NVIDIA GPU with a driver that supports CUDA 13. The GPU memory needed
depends on the model: 16 to 80 GB (see [Models](#quick-start)).

```bash
git clone <this repository> jevidence && cd jevidence
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[test]"
python -m pytest     # checks the install: under a minute, no GPU, no downloads
```

The last command should end with `38 passed, 7 skipped`. The 7 skipped tests need the evaluation data
([Reproduce the paper](#reproduce-the-paper), step 1).

## Quick start

```python
from jevidence import Jevidence

jev = Jevidence.load("qwen3.5-4b")    # downloads the model (9 GB) on first use

question = "Claim: the drug lowered blood pressure. Does the document support the claim?"
options = [("true", "The document supports the claim."), ("false", "The document does not support the claim.")]
context = ("The trial enrolled 120 adults with hypertension. After eight weeks, systolic blood pressure fell by "
           "12 mmHg in the drug group.\nThe placebo group showed no change. Side effects were mild.")

result = jev(question, options, context)

print("decision:", result.decision, result.probs.round(3))
for j in result.top(2):
    print(f"{result.scores[j]:9.3f}  {result.units[j]!r}")
```

```text
decision: true [0.999 0.001]
    3.969  'After eight weeks, systolic blood pressure fell by 12 mmHg in the drug group.\n'
    1.482  'The placebo group showed no change. '
```

**Inputs**

| Argument | Type | Meaning |
|---|---|---|
| `question` | `str` | the question to decide |
| `options` | list of 2 to 16 `(key, text)` pairs | the answer options; `key` is a short name such as `"true"`, `text` says what the option means |
| `context` | `str` | the text to decide from |

**Outputs**

| Field | Meaning |
|---|---|
| `result.decision` | the `key` of the option the model picked |
| `result.probs` | the probability of each option, in the order given |
| `result.units` | the context split into units (sentences, lines or table rows) |
| `result.scores` | one evidence score per unit; higher means more likely evidence |
| `result.top(k)` | the indices of the `k` highest-scoring units |

Scores are comparable within one question only. To supply your own units, pass them as a list of strings in
context order: `jev(question, options, units=[...])`.

**Models**

| Name | Hugging Face model | Minimum GPU memory |
|---|---|---:|
| `qwen3.5-4b` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 16 GB |
| `gemma4-12b` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | 32 GB |
| `qwen3.6-27b` | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | 80 GB |
| `gemma4-31b` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 80 GB |

Tested on an NVIDIA H200 (all four models) and an A100 (the first two).

<details>
<summary><b>The prompt the model reads</b></summary>
<br>

Jevidence automatically builds the prompt from your three inputs. These models take their input as a list of
messages, each with a role, as in a chat. Jevidence sends two messages:

1. A **system** message: a fixed instruction, the same for every question.
2. A **user** message: one JSON object holding your inputs. The context goes under `"evidence"`, the question under
   `"criterion"`, and the options are lettered A, B, ... in the order given.

The model's reply would be the third message. Jevidence reads the model's answer and its attention at the point
where that reply starts. For the example above, the two messages are:

```text
system:
Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning.

user:
{
  "evidence": "The trial enrolled 120 adults with hypertension. After eight weeks, systolic blood pressure fell by 12 mmHg in the drug group.\nThe placebo group showed no change. Side effects were mild.",
  "criterion": "Claim: the drug lowered blood pressure. Does the document support the claim?",
  "options": [
    {"letter": "A", "description": "true: The document supports the claim."},
    {"letter": "B", "description": "false: The document does not support the claim."}
  ]
}
```

The JSON is sent on a single line; it is indented here for reading. The probes were fitted with this exact layout
([`prompt.py`](src/jevidence/prompt.py)).

</details>

## How it works

Each call `jev(question, options, context)` does three things, in this order:

1. The context is cut into units (sentences, lines or table rows) by the paper's rule-based segmentation,
   [`segment.py`](src/jevidence/segment.py). If there are more than 64 units, the shortest neighbouring units are
   merged until 64 remain.
2. The model runs once. Jevidence records how much attention each unit receives from the last positions of the
   prompt, where the model forms its answer.
3. Each unit's score is a weighted sum of the attention it received. The weights are the probe: 256 to 768 numbers
   per model, stored in [`src/jevidence/probes/`](src/jevidence/probes).

The probe is fitted to reproduce leave-one-out scores: the change in the model's answer when one unit is deleted.
Fitting uses no human-marked evidence.

<details>
<summary><b>The math, next to the code</b></summary>
<br>

$A_t[j, h]$ is the attention from prompt position $t$ to the tokens of unit $j$, in head $h$. $T$ is the last prompt
position. $H$ is the number of heads read. $K$ is the number of positions before $T$ that are read (3 to 15,
depending on the model).

Features of unit $j$: its attention at $T$, then its mean attention over the $K$ positions before $T$.

$$b_j = \left[\ A_T[j, :] \ \middle|\ \frac{1}{K} \sum_{k=1}^{K} A_{T-k}[j, :] \ \right] \in \mathbb{R}^{2H}$$

Score of unit $j$: a weighted sum of its features, with no bias term. The weights $\theta$ are the probe.

$$s_j = \theta^\top b_j$$

Both formulas are in [`probe.py`](src/jevidence/probe.py). `attention` has shape `[positions, units, heads]`;
`attention[0]` is $A_T$, `attention[k]` is $A_{T-k}$, and `window` is $K$.

```python
def features(attention, window):                      # b_j for every unit: shape [units, 2H]
    return torch.cat([attention[0],                       # A_T
                      attention[1:window + 1].mean(0)],   # mean of A_{T-1} ... A_{T-K}
                     dim=1)

def linear_scores(attention, window, theta):          # s_j for every unit: shape [units]
    b = features(attention, window).double()
    return (b @ torch.as_tensor(theta, dtype=torch.float64, device=b.device)).cpu().numpy()
```

After a call: `result.attention` is $A$, `jev.probe.window` is $K$, `jev.probe.theta` is $\theta$, and
`result.scores` is $s$.

</details>

## Reproduce the paper

```bash
python -m jevidence.data data --download                # 1. download the seven evaluation datasets into data/
python scripts/evaluate.py --model qwen3.5-4b           # 2. score all 3,279 questions
python scripts/reproduce_table.py --model qwen3.5-4b    # 3. compare your numbers with the paper's
```

Step 1 needs the evaluation-data link under [Models and data](#models-and-data); until that link is set, it exits
with an error.

Step 3 prints a table with one row per number: one method on one dataset under one metric. Each row shows your
value, the paper's value and their difference, and passes if the difference is at most 1.0 percentage point.

```text
qwen3.5-4b: your run against the paper, in percent. A row passes if the two values differ by at most 1.0 points.

| method            | dataset            | metric   |  yours |  paper |   diff | result |
|-------------------|--------------------|----------|--------|--------|--------|--------|
| jevidence         | multirc            | hit@1    |  63.38 |  63.38 |  +0.00 | pass   |
| jevidence         | multirc            | recall@5 |  76.59 |  76.59 |  +0.00 | pass   |
| jevidence         | multirc            | auroc    |  80.07 |  80.07 |  -0.00 | pass   |
...

56 of 56 rows pass. Table written to results/qwen3.5-4b/table.json
```

`56 of 56 rows pass` means the paper's numbers for that model are reproduced. The main ones (paper, Figure 3 and
Appendix B.2):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results.svg" width="92%" alt="Hit@1 of Jevidence and leave-one-out on the four models, with the time to run all 3,279 questions; the same numbers are in a table below">
  </picture>
</p>

Hit@1 is the percentage of questions whose top-ranked unit was marked as evidence by human annotators. The times
are for step 2 as a whole: all 3,279 questions on one NVIDIA H200, without model loading. That is 0.1 to 0.3 seconds
per question, nearly all of it the model's own forward pass.

Step 2 also reports Recall@5, AUROC, the model's accuracy, and a baseline without fitted weights (the training-free
sum; paper, Appendix A.2), for each dataset and for all questions together. Two options:

- `--loo` also runs leave-one-out, at about 37 extra forward passes per question.
- `--dataset scifact` runs one dataset only.

<details>
<summary><b>The numbers in the chart, as a table</b></summary>
<br>

| Model | Jevidence Hit@1 | Leave-one-out Hit@1 | Time for all 3,279 questions | Same, with `--loo` |
|---|---:|---:|---:|---:|
| `qwen3.5-4b` | **73.8** | 66.3 | 7 min | 4.6 h |
| `gemma4-12b` | **89.0** | 63.9 | 6 min | 5.0 h |
| `qwen3.6-27b` | **77.9** | 73.2 | 16 min | 9 to 10 h |
| `gemma4-31b` | **88.9** | 62.9 | 14 min | 9 to 10 h |

</details>

<details>
<summary><b>Results by GPU</b></summary>
<br>

On an NVIDIA H200 the numbers match the paper exactly. On other GPUs they can differ by about one point.

| GPU | Model | Rows that pass | Decisions that differ from the paper |
|---|---|---:|---:|
| H200 | `qwen3.5-4b` | 56 of 56 | 0 of 3,279 |
| H200 | `gemma4-12b` | 56 of 56 | 0 of 3,279 |
| A100 | `qwen3.5-4b` | 56 of 56 | 16 of 3,279 |
| A100 | `gemma4-12b` | 54 of 56 | 27 of 3,279 |

The two A100 failures are the training-free sum on MultiRC and ConditionalQA, 1.0 and 1.1 points from the paper.
Every Jevidence row passed.

</details>

## Models and data

<!-- TODO(link): replace each red LINK MISSING badge below with the Hugging Face link. Search this file for "TODO(link)". -->

| On Hugging Face | Contents | Link |
|---|---|---|
| **Evaluation data** | the seven evaluation datasets: 3,279 questions with human-marked evidence | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): evaluation data --> |
| **Training data** | 44,747 training and 2,320 development questions with each model's leave-one-out scores, used to fit the probes | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): training data --> |
| **Decision-tuned models** | the paper's models that are tuned to answer decision questions | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): decision-tuned models --> |

The format of the evaluation files is described in [`data/README.md`](data/README.md).

This repository does not include probes for the decision-tuned models, the paper's other attribution baselines, or
its figures and latency study. [`scripts/fit_probe.py`](scripts/fit_probe.py) fits a probe on your own questions.

## Repository

```text
src/jevidence/          the package, one file per step
src/jevidence/probes/   the four fitted probes (JSON)
scripts/                evaluate.py, reproduce_table.py, fit_probe.py
expected/               the paper's numbers, read by reproduce_table.py
data/                   the evaluation data goes here; README.md gives its format
tests/                  CPU tests
AGENTS.md               for coding agents: exact settings, costs, and what must not change
```

## Citation

```bibtex
@article{anonymous2026jevidence,
  title  = {Jevidence: Evidence for System One Model Decisions},
  author = {Anonymous},
  year   = {2026}
}
```

## License

Code: [MIT](LICENSE). Probe weights: license to be added before release.
