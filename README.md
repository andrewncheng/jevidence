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
  <a href="tutorial.ipynb">Tutorial</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="#fit-your-own-probe">Fit your own probe</a> ·
  <a href="#models">Models</a> ·
  <a href="#data">Data</a> ·
  <a href="#citation">Citation</a>
</b></p>

<p align="center">
  <img src=".github/teaser.svg" width="92%" alt="At the top is a claim that a drug lowered blood pressure. The model decides it is true, with probability 0.9995. Below is a 13-sentence trial summary. The two sentences that Jevidence ranks first and second, the blood pressure results, are highlighted with their scores.">
</p>



A System One model requires three inputs: context (e.g., textual documents), a multiple-choice question, and a set of options. In a single pass, it produces a probability distribution over the set of options. Jevidence augments this output with the relevant context to answer the question while maintaining the efficiencies of System One models. To this end, Jevidence applies a simple linear probe applied to attention features during the same forward pass, assigning a relevance score to each context unit (e.g., sentences, headers, etc.) and returns the highest-scoring units.


Code for the paper [*Jevidence: Evidence for System One Model Decisions*](https://arxiv.org/abs/2611.36493).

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

The last command should end with `68 passed, 8 skipped`. The skipped tests need the evaluation data
([Reproduce the paper](#reproduce-the-paper), step 1) or the training data
([Fit your own probe](#fit-your-own-probe)).

The first GPU run compiles a small helper for PyTorch. This needs a C compiler and the Python development headers
(`python3-dev` on Debian and Ubuntu, `python3-devel` on Red Hat).

## Quick start

The trial summary in this example is made up. The notebook [`tutorial.ipynb`](tutorial.ipynb) walks through it step
by step.

```python
from jevidence import Jevidence

jev = Jevidence.load("qwen3.5-4b")    # downloads the model (9 GB) on first use

question = "Claim: the drug lowered blood pressure. Does the document support the claim?"
options = [("true", "The document supports the claim."), ("false", "The document does not support the claim.")]
context = (
    "Background: Many adults with high blood pressure do not reach their target on current medicines.\n"
    "Methods: We randomly assigned 312 adults aged 50 to 80 to the drug or to a placebo for six months. "
    "The drug was given as one 20 mg tablet a day. "
    "The main outcome was the change in systolic blood pressure measured in the clinic.\n"
    "Results: Mean systolic blood pressure at entry was 149 mmHg in both groups. "
    "After six months it had fallen by 11 mmHg with the drug and by 2 mmHg with placebo. "
    "Diastolic pressure fell by 5 mmHg more with the drug than with placebo. "
    "Body weight and heart rate did not change. "
    "Ankle swelling was more common with the drug (14% against 5%). "
    "Nine participants on the drug and four on placebo stopped treatment early.\n"
    "Limitations: The trial was too short to count strokes or heart attacks. "
    "Most participants came from two cities.\n"
    "Funding: A public research grant."
)

result = jev(question, options, context)

print(f"decision: {result.decision} (p = {result.probs.max():.4f})")
for j in result.top(3):
    print(f"[{j}] {result.scores[j]:.2f}  {result.units[j].strip()}")
```

```text
decision: true (p = 0.9995)
[5] 2.71  After six months it had fallen by 11 mmHg with the drug and by 2 mmHg with placebo.
[6] 0.91  Diastolic pressure fell by 5 mmHg more with the drug than with placebo.
[4] 0.47  Results: Mean systolic blood pressure at entry was 149 mmHg in both groups.
```

The context is cut into 13 units; `[5]` is the index of a unit in `result.units`. This output is from an NVIDIA H200;
on other GPUs the scores can differ slightly.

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

This example uses `qwen3.5-4b`, the smallest model. The others are listed under [Models](#models).

<details>
<summary><b>Prompt building (automated)</b></summary>
<br>

Jevidence automatically builds the prompt from your three inputs. The prompt contains the system's
message which is fixed and the user's message (the context under `"evidence"`, the question under
`"criterion"`, and the options lettered A, B, ... in the order given). We give an example based off the figure above:

```text
system:
Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning.

user:
{
  "evidence": "Background: Many adults with high blood pressure do not reach their target on current medicines.\nMethods: ...\nFunding: A public research grant.",
  "criterion": "Claim: the drug lowered blood pressure. Does the document support the claim?",
  "options": [
    {"letter": "A", "description": "true: The document supports the claim."},
    {"letter": "B", "description": "false: The document does not support the claim."}
  ]
}
```

The JSON is sent on a single line, with the whole context under `"evidence"`. Here it is indented for readability,
and `...` stands for the middle of the context. The probes were fitted with this exact layout
([`prompt.py`](src/jevidence/prompt.py)).

</details>

## How it works

`jev(question, options, context)` does the following in sequential order:

1. The context is cut into units (sentences, lines or table rows) by the paper's rule-based segmentation,
   [`segment.py`](src/jevidence/segment.py). By default, if there are more than 64 units, the shortest neighbouring units are
   merged until 64 remain. 
2. The model runs once. Jevidence records how much attention each unit receives from the final tokens of the
   prompt, just before the model answers.
3. A linear probe turns that attention into one score per unit: a weighted sum, with one weight per attention
   feature. Each model has its own probe (256 to 768 weights), stored in
   [`src/jevidence/probes/`](src/jevidence/probes) and mirrored on Hugging Face as
   [jevidence-lab/jevidence-probes](https://huggingface.co/jevidence-lab/jevidence-probes).

<details>
<summary><b>The math</b></summary>
<br>

$A_t[j, h]$ is the attention from prompt position $t$ to the tokens of unit $j$, in head $h$. $T$ is the last prompt
position, $H$ the number of heads read, and $K$ the number of positions before $T$ that are read (1 to 15, depending
on the model). Unit $j$ has features $b_j$ and score $s_j$; the weights $\theta$ are the probe.

$$b_j = \left[\ A_T[j, :] \ \middle|\ \frac{1}{K} \sum_{k=1}^{K} A_{T-k}[j, :] \ \right] \in \mathbb{R}^{2H}
\qquad\qquad s_j = \theta^\top b_j$$

In the code ([`probe.py`](src/jevidence/probe.py)): `result.attention` is $A$, `jev.probe.window` is $K$,
`jev.probe.theta` is $\theta$, and `result.scores` is $s$.

</details>

## Reproduce the paper

To reproduce our paper's results, follow the three steps below. They work with any of the eight ready-to-use
[models](#models). The examples here use `qwen3.5-4b`.

**Step 1. Download the evaluation data.**

```bash
python -m jevidence.data data --download
```

This downloads the seven evaluation datasets (3,279 questions) into `data/` and checks every file.

**Step 2. Score every question.**

```bash
python scripts/evaluate.py --model qwen3.5-4b
```

This runs the model on all 3,279 questions and writes the results to `results/qwen3.5-4b/`. We provide two flags:

- `--loo` also runs leave-one-out, at about 37 extra forward passes per question (this will add substantial run-time)
- `--dataset scifact` runs one dataset only.

| Model | Time for step 2 | Time with `--loo` |
|---|---:|---:|
| `qwen3.5-4b` | 7 min | 4.6 h |
| `gemma4-12b` | 6 min | 5.0 h |
| `qwen3.6-27b` | 16 min | 9 to 10 h |
| `gemma4-31b` | 14 min | 9 to 10 h |

Times are on one NVIDIA H200, without model loading: 0.1 to 0.3 seconds per question almost all due to the model's forward pass.

**Step 3. Compare with the paper.**

```bash
python scripts/reproduce_table.py --model qwen3.5-4b
```

This prints a table of 32 rows to compare your outputs against the paper's outputs.

```text
qwen3.5-4b: your run against the paper, in percent. A row passes if the two values differ by at most 1.0 points.

| method            | dataset            | metric   |  yours |  paper |   diff | result |
|-------------------|--------------------|----------|--------|--------|--------|--------|
| jevidence         | multirc            | hit@1    |  63.38 |  63.38 |  +0.00 | pass   |
| jevidence         | multirc            | recall@5 |  76.59 |  76.59 |  +0.00 | pass   |
| jevidence         | multirc            | auroc    |  80.07 |  80.07 |  -0.00 | pass   |
| decision_accuracy | multirc            | accuracy |  88.13 |  88.13 |  -0.00 | pass   |
...

32 of 32 rows pass. Table written to results/qwen3.5-4b/table.json
```

`32 of 32 rows pass` means the paper's numbers for that model are reproduced. The main numbers, over all
3,279 questions, are below (paper, Figure 3 and Appendix B.2):

| Model | Jevidence Hit@1 | Leave-one-out Hit@1 |
|---|---:|---:|
| `qwen3.5-4b` | **73.8** | 66.3 |
| `gemma4-12b` | **89.0** | 63.9 |
| `qwen3.6-27b` | **77.9** | 73.2 |
| `gemma4-31b` | **88.9** | 62.9 |

<details>
<summary><b>Results by GPU</b></summary>
<br>

On an NVIDIA H200 the numbers match the paper exactly. On other GPUs they can differ slightly: on an A100 every row
still passed, with the largest difference just under one point (0.97). A row fails when it is more than 1.0
percentage point from the paper's value.

| GPU | Model | Rows that pass | Decisions that differ from the paper |
|---|---|---:|---:|
| H200 | `qwen3.5-4b` | 32 of 32 | 0 of 3,279 |
| H200 | `gemma4-12b` | 32 of 32 | 0 of 3,279 |
| A100 | `qwen3.5-4b` | 32 of 32 | 16 of 3,279 |
| A100 | `gemma4-12b` | 32 of 32 | 27 of 3,279 |

</details>

## Fit your own probe

The probes were fitted on 44,747 training and 2,320 development questions, which are in the same Hugging Face
dataset. The first command below downloads them into two files: `data/training/train.jsonl` holds the 44,747
training questions, and `data/training/dev.jsonl` the 2,320 development questions used to choose the window K. The
second command fits a probe for a model:

```bash
python -m jevidence.data data --download --training
python scripts/fit_probe.py --hf-id Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --name my-probe --train data/training/train.jsonl --dev data/training/dev.jsonl --out my-probe.json
```

A full fit costs about nine forward passes per question. On one H200 it took 7 hours for `qwen3.5-4b`; we estimate
6 for `gemma4-12b`, 12 for `gemma4-31b` and 16 for `qwen3.6-27b`. To try it quickly, add
`--train-limit 1000 --dev-limit 200`, which uses only the first 1,000 training and 200 development questions.

We stored the leave-one-out drops of `gemma4-12b` and `gemma4-31b` for 40,830 of the questions; the other models have
none. For these two models, add `--stored-drops data/training/loo/gemma4-12b.json` (or `gemma4-31b.json`) to skip
those passes: a full fit then takes an estimated 1.3 and 2.4 hours.

A refit does not match a released probe exactly, because the released probes were fitted with the research code. Two
refits do not match each other either, because the fit has many near-equivalent solutions. We refitted the probes of four models 20 times each, with
rounding-level noise added to the training features, and scored every refit on the seven evaluation datasets:

| Model | Released probe, Hit@1 | Refits, Hit@1 (mean ± SD) |
|---|---|---|
| `gemma4-12b` | 89.0 | 88.8 ± 0.9 |
| `jeff-1.1-qwen-4b` | 88.8 | 88.6 ± 0.7 |
| `qwen3.6-27b` | 77.9 | 80.3 ± 0.6 |
| `qwen3.5-4b` | 73.8 | 71.0 ± 1.6 |

Recall@5 and AUROC of the refits are within about one point of the released probe on all four models. The released
`qwen3.5-4b` probe scores above the range of its refits, and we have not found the cause.

## Models

The paper studies two kinds of model:

- A *base LLM* is an open language model used as released, prompted to answer with one of the options.
- A *System One model* is a base LLM fine-tuned to make that decision in a single forward pass.

[Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) is a family of four open System One models, each fine-tuned from one of the base
LLMs below. Jevidence needs one probe per model.

### Ready to use

Load any of these eight by name, as in the [Quick start](#quick-start):

```python
jev = Jevidence.load("jeff-1.1-large")
```

| Model | Name | Kind | Fine-tuned from | Minimum GPU memory | Hugging Face |
|---|---|---|---|---:|---|
| Jeff-1.1-Large | `jeff-1.1-large` | System One model | Gemma-4-31B | 80 GB | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Medium | `jeff-1.1-medium` | System One model | Gemma-4-12B | 32 GB | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Qwen-27B | `jeff-1.1-qwen-27b` | System One model | Qwen3.6-27B | 80 GB | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Jeff-1.1-Qwen-4B | `jeff-1.1-qwen-4b` | System One model | Qwen3.5-4B | 16 GB | [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11) |
| Gemma-4-31B | `gemma4-31b` | base LLM | | 80 GB | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) |
| Gemma-4-12B | `gemma4-12b` | base LLM | | 32 GB | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) |
| Qwen3.6-27B | `qwen3.6-27b` | base LLM | | 80 GB | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) |
| Qwen3.5-4B | `qwen3.5-4b` | base LLM | | 16 GB | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |

All eight were checked against the paper's numbers on an NVIDIA H200. The Jeff 1.1 weights are licensed
CC BY-NC 4.0 (non-commercial). Their decision head runs in [`jeff.py`](src/jevidence/jeff.py), adapted from the
[Jeff serving code](https://github.com/j-geuter/Jeff) (Apache 2.0).

### Probe weights only

The paper also evaluates four System One models from other groups. Their probes are included, but this release
cannot run those models. Each needs its own loading code and prompt format, so `Jevidence.load` raises an error.
To use one of these probes, run the model with its own code and capture the attention yourself.

```python
from jevidence.probe import Probe

probe = Probe.load("d3")    # probe.theta holds the weights, probe.window is K
```

| Model | Probe name | Hugging Face |
|---|---|---|
| Decider Flash v1.3 (4B) | `decider-flash-v1.3-4b` | [Decider v1.3](https://huggingface.co/collections/perplexity-ai/decider-v13) |
| Decider v1.3 (27B) | not yet included <!-- TODO(probe): choose the window, K = 6 or K = 8 --> | [Decider v1.3](https://huggingface.co/collections/perplexity-ai/decider-v13) |
| d3 | `d3` | [vllm-sr/d3](https://huggingface.co/vllm-sr/d3) |
| basal-omni-1.0-ultra | `basal-omni-1.0-ultra` | [Remek/basal-omni-1.0-ultra](https://huggingface.co/Remek/basal-omni-1.0-ultra) |
| StartLux-Decision-v1.1-27B-Instant | `startlux-decision-v1.1-27b` | [startlux-models/StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) |

### Limits

- Every question must be multiple choice, with 2 to 16 options. Open-ended questions are not supported.
- The prompt format is fixed: the one shown under [Quick start](#quick-start).
- The probes were evaluated on questions with 2 to 4 options. Their accuracy with more options is untested.

The prompt format and the cap of 16 options come from the Jeff 1.1 models, whose decision head has 16 outputs.

## Data

All data is in one Hugging Face dataset,
[jevidence-lab/jevidence-data](https://huggingface.co/datasets/jevidence-lab/jevidence-data).

The paper's results are browsable on Hugging Face: a
[leaderboard](https://huggingface.co/spaces/jevidence-lab/jevidence-leaderboard) of every method and model, an
[examples viewer](https://huggingface.co/spaces/jevidence-lab/jevidence-viewer) for all 3,279 questions, and the
[per-question results](https://huggingface.co/datasets/jevidence-lab/jevidence-results) behind both.

| Folder | Contents | Used to |
|---|---|---|
| `eval/` | 3,279 questions from seven datasets, with human-marked evidence | [reproduce the paper](#reproduce-the-paper) |
| `training/` | 44,747 training and 2,320 development questions | [fit a probe](#fit-your-own-probe) |

Both folders use the file format described in [`data/README.md`](data/README.md). The training files have no
evidence fields.

This repository does not include the paper's other baselines, its figures or its latency study.

## Repository

```text
src/jevidence/          the package, one file per step
src/jevidence/probes/   one fitted probe per model (JSON)
scripts/                evaluate.py, reproduce_table.py, fit_probe.py
expected/               the paper's numbers, read by reproduce_table.py
data/                   the evaluation data goes here; README.md gives its format
tests/                  CPU tests
tutorial.ipynb          one example from start to end
AGENTS.md               for coding agents: exact settings, costs, and what must not change
```

## Citation

```bibtex
@article{cheng2026jevidence,
  title = {Jevidence: Evidence for System One Model Decisions},
  author = {Cheng, Andrew and Geuter, Jonathan and Alvarez-Melis, David and Radhakrishnan, Adityanarayanan},
  journal = {arXiv preprint arXiv:2611.36493},
  year = {2026}
}
```

## License

Code and probe weights: [MIT](LICENSE).
