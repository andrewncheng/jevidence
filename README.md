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
  <a href="#models">Models</a> ·
  <a href="#data">Data</a> ·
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
depends on the model: 16 to 80 GB (see [Models](#models)).

```bash
git clone https://github.com/andrewncheng/jevidence.git && cd jevidence
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130   # PyTorch for CUDA 13
pip install -e ".[test]"                                                       # Jevidence and its tests
python -m pytest                                                               # checks the install: under a minute, no GPU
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

A question can have 2 to 16 options, shown to the model as letters A to P; more than 16 raises an error. This is a
default, not a limit of the method. It is inherited from the Jeff 1.1 System One models (Jeff-1.1-Large,
Jeff-1.1-Medium, Jeff-1.1-Qwen-27B and Jeff-1.1-Qwen-4B), each of which has a decision head with 16 outputs, and the
prompt format keeps it. The base LLMs have no decision head: their
decision is read from the probabilities of the letter tokens, so the cap could be raised for them.

Scores are comparable within one question only. To supply your own units, pass them as a list of strings in
context order: `jev(question, options, units=[...])`.

This example uses `qwen3.5-4b`. Every model that has a probe is listed under [Models](#models).

<details>
<summary><b>The prompt the model reads</b></summary>
<br>

Jevidence automatically builds the prompt from your three inputs. It is a chat with two messages. (1) The system
message is fixed. (2) The user message is one JSON object: the context under `"evidence"`, the question under
`"criterion"`, and the options lettered A, B, ... in the order given. For the example above:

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
   [`segment.py`](src/jevidence/segment.py). By default, if there are more than 64 units, the shortest neighbouring units are
   merged until 64 remain. 
2. The model runs once. Jevidence records how much attention each unit receives from the final tokens of the
   prompt, just before the model answers.
3. A linear probe turns that attention into one score per unit: a weighted sum, with one weight per attention
   feature. Each model has its own probe (256 to 768 weights), stored in
   [`src/jevidence/probes/`](src/jevidence/probes).


Fitting the probe uses no human-annotated evidence in our experimental set-up.

<details>
<summary><b>The math</b></summary>
<br>

$A_t[j, h]$ is the attention from prompt position $t$ to the tokens of unit $j$, in head $h$. $T$ is the last prompt
position, $H$ the number of heads read, and $K$ the number of positions before $T$ that are read (3 to 15, depending
on the model). Unit $j$ has features $b_j$ and score $s_j$; the weights $\theta$ are the probe.

$$b_j = \left[\ A_T[j, :] \ \middle|\ \frac{1}{K} \sum_{k=1}^{K} A_{T-k}[j, :] \ \right] \in \mathbb{R}^{2H}
\qquad\qquad s_j = \theta^\top b_j$$

In the code ([`probe.py`](src/jevidence/probe.py)): `result.attention` is $A$, `jev.probe.window` is $K$,
`jev.probe.theta` is $\theta$, and `result.scores` is $s$.

</details>

## Reproduce the paper

Three steps, run in order from the repository root. The examples use `qwen3.5-4b`; any model marked as running
under [Models](#models) works.

**Step 1. Download the evaluation data.**

```bash
python -m jevidence.data data --download
```

This puts the seven evaluation datasets (3,279 questions) into `data/` and checks every file. It needs the
evaluation-data link under [Data](#data); until that link is set, it exits with an error.

**Step 2. Score every question.**

```bash
python scripts/evaluate.py --model qwen3.5-4b
```

This runs the model on all 3,279 questions and writes the results to `results/qwen3.5-4b/`. Two options:

- `--loo` also runs leave-one-out, at about 37 extra forward passes per question.
- `--dataset scifact` runs one dataset only.

| Model | Time for step 2 | Time with `--loo` |
|---|---:|---:|
| `qwen3.5-4b` | 7 min | 4.6 h |
| `gemma4-12b` | 6 min | 5.0 h |
| `qwen3.6-27b` | 16 min | 9 to 10 h |
| `gemma4-31b` | 14 min | 9 to 10 h |

Times are on one NVIDIA H200, without model loading: 0.1 to 0.3 seconds per question, nearly all of it the model's
own forward pass.

**Step 3. Compare with the paper.**

```bash
python scripts/reproduce_table.py --model qwen3.5-4b
```

This prints a table with one row per number: one method on one dataset under one metric. Each row shows your value,
the paper's value and their difference, and passes if the difference is at most 1.0 percentage point.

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

`56 of 56 rows pass` means the paper's numbers for that model are reproduced. The main ones, over all 3,279
questions (paper, Figure 3 and Appendix B.2):

| Model | Jevidence Hit@1 | Leave-one-out Hit@1 |
|---|---:|---:|
| `qwen3.5-4b` | **73.8** | 66.3 |
| `gemma4-12b` | **89.0** | 63.9 |
| `qwen3.6-27b` | **77.9** | 73.2 |
| `gemma4-31b` | **88.9** | 62.9 |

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

## Models

The paper evaluates Jevidence on two groups of models:

- **System One models**: language models tuned to answer decision questions in a single forward pass.
- **Base LLMs**: ordinary open models, prompted to answer the same questions.

Each model has its own probe. The probe name is the argument to `Jevidence.load(...)`.

| Model | Probe name | Runs with this release | Minimum GPU memory | Hugging Face |
|---|---|---|---:|---|
| **System One models** | | | | |
| Jeff-1.1-Large | not yet included <!-- TODO(probe) --> | no | | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Medium | not yet included <!-- TODO(probe) --> | no | | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Qwen-27B | not yet included <!-- TODO(probe) --> | no | | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Qwen-4B | not yet included <!-- TODO(probe) --> | no | | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Decider v1.3 (27B) | not yet included <!-- TODO(probe) --> | no | | [Decider v1.3](https://huggingface.co/collections/perplexity-ai/decider-v13) |
| Decider Flash v1.3 (4B) | not yet included <!-- TODO(probe) --> | no | | [Decider v1.3](https://huggingface.co/collections/perplexity-ai/decider-v13) |
| d3 | not yet included <!-- TODO(probe) --> | no | | [vllm-sr/d3](https://huggingface.co/vllm-sr/d3) |
| basal-omni-1.0-ultra | not yet included <!-- TODO(probe) --> | no | | [Remek/basal-omni-1.0-ultra](https://huggingface.co/Remek/basal-omni-1.0-ultra) |
| StartLux-Decision-v1.1-27B-Instant | not yet included <!-- TODO(probe) --> | no | | [startlux-models/StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) |
| **Base LLMs** | | | | |
| Qwen3.5-4B | `qwen3.5-4b` | yes | 16 GB | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Gemma-4-12B | `gemma4-12b` | yes | 32 GB | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) |
| Qwen3.6-27B | `qwen3.6-27b` | yes | 80 GB | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) |
| Gemma-4-31B | `gemma4-31b` | yes | 80 GB | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) |

Base LLMs were tested on an NVIDIA H200 (all four) and an A100 (Qwen3.5-4B and Gemma-4-12B).

**Limits inherited from Jeff 1.1.** The released code keeps the Jeff 1.1 input format so that prompts match what the
probes were fitted with. Three things follow:

- at most 16 answer options per question (the Jeff 1.1 decision head has 16 outputs);
- the fixed system instruction and JSON layout shown under [Quick start](#quick-start);
- every question must be a choice among listed options; open-ended questions are not supported.

The probes were evaluated on questions with 2 to 4 options, so their accuracy with many options is untested.

## Data

<!-- TODO(link): replace each red LINK MISSING badge below with the Hugging Face link. Search this file for "TODO(link)". -->

| Dataset | Contents | Hugging Face |
|---|---|---|
| **Evaluation data** | the seven evaluation datasets: 3,279 questions with human-marked evidence | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): evaluation data --> |
| **Training data** | 44,747 training and 2,320 development questions with each model's leave-one-out scores, used to fit the probes | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): training data --> |

The format of the evaluation files is described in [`data/README.md`](data/README.md).

This repository does not include the paper's other attribution baselines, its figures or its latency study.
[`scripts/fit_probe.py`](scripts/fit_probe.py) fits a probe on your own questions.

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
