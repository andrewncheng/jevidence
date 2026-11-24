<h1 align="center">Jevidence</h1>

<p align="center">
  Find the sentences a language model based its decision on,<br>
  in the same forward pass that made the decision.
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="PyTorch 2.13" src="https://img.shields.io/badge/pytorch-2.13-orange">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b>
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#models-and-data">Models and data</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="#citation">Citation</a>
</b></p>

<p align="center">
  <img src="assets/teaser.svg" width="92%" alt="A question, the model's decision, and the context with its two top-ranked sentences highlighted">
</p>

A language model is given a context (a passage of text), a question and a few answer options, and picks one.
Jevidence shows which sentences of the context that choice rests on. It reads the attention the model already computed while deciding, so
it needs no second model call.

This is the code for the paper *Jevidence: Evidence for System One Model Decisions*.

## Installation

You need Linux, Python 3.12, and one NVIDIA GPU with a driver that supports CUDA 13. How much GPU memory depends on
the model. For e.g.,

| Model | GPU memory needed | Example GPUs |
|---|---:|---|
| `qwen3.5-4b` | 16 GB | RTX 4080, A4000, T4, or larger |
| `gemma4-12b` | 32 GB | V100 32 GB, A100 40 GB, or larger |
| `qwen3.6-27b`, `gemma4-31b` | 80 GB | A100 80 GB, H100, H200 |



```bash
git clone <this repository> jevidence && cd jevidence
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[test]"
```

To check that the install works, run the tests. They take under a minute, need no GPU and download nothing.

```bash
python -m pytest
```

You should see a line like `38 passed, 7 skipped`. The skipped tests need the evaluation data. The evaluation data is required if you want to  [reproduce the paper](#reproduce-the-paper). In order to download
you can run: 

```bash
python -m jevidence.data data --download     # the seven evaluation datasets, unpacked into data/ and checked
```

The quick start below runs without the evaluation data.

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

A higher score means the sentence is more likely to be evidence. Scores can be compared within one question, not
across questions. To use your own sentences instead of the built-in splitting, pass `units=[...]` in place of the
context.

<details>
<summary><b>What do I pass in, and what does the model actually read?</b></summary>
<br>

You pass three things. Jevidence builds the full prompt from them, with the same fixed instruction and layout that
the probes were fitted with, so you never write the prompt yourself.

| Argument | What it is | Example |
|---|---|---|
| `question` | the question to decide, as plain text | `"Does the document support the claim?"` |
| `options` | 2 to 16 answer options, each a `(key, text)` pair: a short name and what it means | `[("true", "The document supports the claim."), ("false", "...")]` |
| `context` | the text to decide from, as one string | `"The trial enrolled 120 adults ..."` |

`result.decision` is the `key` of the option the model picked. Options are shown to the model in the order you give
them, labelled A, B, C and so on.

For the example above, this is what the model reads. The first message is always the same; the second holds your
three inputs.

```text
system:
Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning.

user:
{
  "evidence": "The trial enrolled 120 adults with hypertension. After eight weeks, systolic blood pressure fell by 12 mmHg in the drug group.\nThe placebo group showed no change. Side effects were mild.",
  "criterion": "Claim: the drug lowered blood pressure. Does the document support the claim?",
  "options": [
    {
      "letter": "A",
      "description": "true: The document supports the claim."
    },
    {
      "letter": "B",
      "description": "false: The document does not support the claim."
    }
  ]
}
```

Yes, the model receives your inputs as JSON text. The prompt is a chat with two messages: the fixed instruction
(system) and one user message whose entire content is the JSON object shown above. In the real prompt that object is
written compactly on a single line; it is spread over several lines here only so it is easy to read.

The names inside the JSON are fixed: your context goes under `"evidence"`, your question under `"criterion"`, and
each option becomes a lettered entry under `"options"`. The models were tuned and the probes fitted with exactly this
layout, which is why Jevidence builds it for you. The code is [`prompt.py`](src/jevidence/prompt.py).

</details>

Four models are supported:

| Name | Model | GPU memory |
|---|---|---:|
| `qwen3.5-4b` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 10 GB |
| `gemma4-12b` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | 24 GB |
| `qwen3.6-27b` | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | 53 GB |
| `gemma4-31b` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 60 GB |

## Models and data

Everything the paper uses is hosted on Hugging Face.

<!-- TODO(link): replace each red LINK MISSING badge below with the Hugging Face link. Search this file for "TODO(link)". -->

| What | Contents | Link |
|---|---|---|
| **Training data** | 44,747 training and 2,320 development questions, with each model's leave-one-out scores; used to fit the probes | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): training data --> |
| **Evaluation data** | the seven evaluation datasets, 3,279 questions with human-marked evidence | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): evaluation data --> |
| **Decision-tuned models** | the models of the paper that are tuned to answer decision questions | <img alt="LINK MISSING" src="https://img.shields.io/badge/LINK%20MISSING-add%20before%20release-red"> <!-- TODO(link): decision-tuned models --> |

The four open models in the table above are downloaded from their own Hugging Face pages on first use.

## How it works

One call, `jev(question, options, context)`, does three things in order. They are steps inside that call, not
commands you run.

1. It cuts the context into units (sentences, lines or table rows) with the paper's rule-based segmentation,
   [`segment.py`](src/jevidence/segment.py). By default, a context with more than 64 units has its shortest neighbours merged.
2. It runs the model once. While the model works out its answer, it pays attention to some parts of the context
   more than others. Jevidence records how much attention each unit receives at the end of the prompt.
3. It gives each unit a score, which is a weighted sum of the attention that unit received. The weights are the
   probe: 256 to 768 numbers per model, stored as a JSON file in [`src/jevidence/probes/`](src/jevidence/probes).

The weights are fitted so that the scores imitate leave-one-out, which deletes one unit at a time and measures how
much the model's answer changes. No human-marked evidence is used for fitting.

<details>
<summary><b>The math, next to the code</b></summary>
<br>

**What is measured.** $A_t[j, h]$ is the attention that head $h$ pays, from prompt position $t$, to the tokens of
unit $j$ (summed over the unit's tokens). $T$ is the last position of the prompt, where the model gives its answer.
$H$ is the number of heads that are read, and $K$ is how many positions before $T$ are also read (3 to 15, depending
on the model).

**Features.** Each unit gets $2H$ numbers: its attention at $T$, followed by its average attention over the $K$
positions before $T$.

$$b_j = \left[\ A_T[j, :] \ \middle|\ \frac{1}{K} \sum_{k=1}^{K} A_{T-k}[j, :] \ \right] \in \mathbb{R}^{2H}$$

**Score.** The score of a unit is a weighted sum of its features. The weights $\theta$ are the probe; there is no
bias term.

$$s_j = \theta^\top b_j$$

**In the code.** Both formulas are these two functions in [`probe.py`](src/jevidence/probe.py). The tensor
`attention` holds $A$ with shape `[positions, units, heads]`, where `attention[0]` is $A_T$ and `attention[k]` is
$A_{T-k}$; `window` is $K$.

```python
def features(attention, window):                      # b_j for every unit: shape [units, 2H]
    return torch.cat([attention[0],                       # A_T
                      attention[1:window + 1].mean(0)],   # mean of A_{T-1} ... A_{T-K}
                     dim=1)

def linear_scores(attention, window, theta):          # s_j for every unit: shape [units]
    b = features(attention, window).double()
    return (b @ torch.as_tensor(theta, dtype=torch.float64, device=b.device)).cpu().numpy()
```

After a call, the same pieces are on the result and the probe: `result.attention` is $A$, `jev.probe.window` is
$K$, `jev.probe.theta` is $\theta$, and `result.scores` is $s$.

</details>

## Reproduce the paper

```bash
python -m jevidence.data data --download                # 1. get the seven evaluation datasets
python scripts/evaluate.py --model qwen3.5-4b           # 2. score all 3,279 questions
python scripts/reproduce_table.py --model qwen3.5-4b    # 3. compare with the paper's numbers
```

Step 3 compares your run with the paper. For every number, it prints the value you got (`ours`), the paper's value
(`expected`) and the difference. A line is marked `pass` when the two are within 1.0 percentage point:

```text
qwen3.5-4b: ours vs expected, percent; a cell passes if |diff| <= 1.0 points
method             dataset             metric         ours expected    diff  result
jevidence          multirc             hit@1         63.38    63.38   +0.00  pass
jevidence          multirc             recall@5      76.59    76.59   +0.00  pass
jevidence          multirc             auroc         80.07    80.07   -0.00  pass
...
56/56 cells pass; table written to results/qwen3.5-4b/table.json
```

If the last line says that all cells pass, you have reproduced the paper's numbers for that model. The headline
numbers are:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results.svg" width="92%" alt="Hit@1 of Jevidence and leave-one-out on the four models, with run times; the same numbers are in the table below">
  </picture>
</p>

| Model | Jevidence Hit@1 | Leave-one-out Hit@1 | Run time | Run time with `--loo` |
|---|---:|---:|---:|---:|
| `qwen3.5-4b` | **73.8** | 66.3 | 7 min | 4.6 h |
| `gemma4-12b` | **89.0** | 63.9 | 6 min | 5.0 h |
| `qwen3.6-27b` | **77.9** | 73.2 | 16 min | 9 to 10 h |
| `gemma4-31b` | **88.9** | 62.9 | 14 min | 9 to 10 h |

Hit@1 is how often, in percent, the top-ranked unit is one that human annotators marked as evidence. Run times are
for all questions on one NVIDIA H200. Adding `--loo` to step 2 also runs leave-one-out, which is what takes hours.
In the paper, these numbers are in Figure 3 and Appendix B.2.

> **Data.** Step 1 downloads the evaluation data listed under [Models and data](#models-and-data). Until that link
> is in place, it stops with a message. The format of the files is described in [`data/README.md`](data/README.md).

<details>
<summary><b>Will I get exactly the same numbers?</b></summary>
<br>

On an NVIDIA H200, yes. On other GPUs, expect differences of up to about one point.

| GPU | Model | Numbers within 1 point | Decisions that changed |
|---|---|---:|---:|
| H200 | `qwen3.5-4b` | 56 of 56 | 0 of 3,279 |
| H200 | `gemma4-12b` | 56 of 56 | 0 of 3,279 |
| A100 | `qwen3.5-4b` | 56 of 56 | 16 of 3,279 |
| A100 | `gemma4-12b` | 54 of 56 | 27 of 3,279 |

On the A100, every Jevidence number was within one point. The two misses belong to a baseline, the training-free sum,
and were off by 1.0 and 1.1 points.

</details>

<details>
<summary><b>What else do the scripts report?</b></summary>
<br>

For each of the seven datasets and for all questions together:

- Hit@1, Recall@5 and AUROC for Jevidence.
- The same for the **training-free sum**: attention added up over the same heads, with no fitted weights (paper,
  Appendix A.2).
- The same for **leave-one-out**, with `--loo`.
- The model's accuracy on the questions.

`python scripts/evaluate.py --model qwen3.5-4b --dataset scifact` runs a single dataset.

</details>

<details>
<summary><b>What is not in this repository?</b></summary>
<br>

- **Probes for the decision-tuned models.** The models themselves are on Hugging Face (see
  [Models and data](#models-and-data)); this repository ships probes for the four open models only.
- **A one-command refit of the released probes.** [`scripts/fit_probe.py`](scripts/fit_probe.py) fits a probe on
  your own questions with the same recipe; fitting from the published training data is not wired in yet.
- **The other attribution baselines, the figures and the latency study.**

</details>

## Repository

```text
src/jevidence/          the package, one file per step
src/jevidence/probes/   the four fitted probes
scripts/                evaluate.py, reproduce_table.py, fit_probe.py
expected/               the paper's numbers, used by reproduce_table.py
data/                   where the evaluation data goes, and its format
tests/                  CPU tests
AGENTS.md               technical notes: exact settings, costs, and what must not change
```

## Citation

```bibtex
@article{anonymous2026jevidence,
  title  = {Fast Evidence Localization for System One Models},
  author = {Anonymous},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The license for the probe weights will be added before
release.
