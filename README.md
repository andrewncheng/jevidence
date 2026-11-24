<h1 align="center">Jevidence</h1>

<p align="center"><em>Which sentences did the model rely on? A linear probe on attention ranks the evidence for a
model's decision, from the same forward pass that produced the decision.</em></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/pytorch-2.13-orange">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b>
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="#repository">Repository</a> ·
  <a href="#citation">Citation</a>
</b></p>

---

Code, fitted probes and reference numbers for the paper **"Fast evidence localization for System One models"**
([PLACEHOLDER: link to the paper]).

A System One model reads a question, its answer options and a document, and gives its decision in one forward pass,
at the last prompt position `T`. **Jevidence** ranks the document's units (sentences, lines, table rows) by how likely
each is to be the evidence for that decision. It reads the attention that the model has already computed: for each unit
`j`, the attention paid to it at `T` and at the `K` positions before `T`, by each of the `H` heads of the model's
global-attention layers. A linear probe, one weight per feature and no bias, turns these into a score:

```text
b_j = [ A_T[j, :] | mean_{k=1..K} A_{T-k}[j, :] ]     2H attention features of unit j
s_j = theta^T b_j                                      its evidence score
```

One forward pass gives the decision and the scores: no extra model call, no perturbed inputs, no generated text. The
probe is fitted to the model's own leave-one-out drops, so training uses no human evidence labels. Scores are not
normalized; only their order within one question means something.

## Installation

Linux with Python 3.12 and an NVIDIA GPU whose driver supports CUDA 13.

```bash
git clone <this repository> jevidence && cd jevidence
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[test]"   # the tested versions
python -m pytest                                                                    # CPU tests, under a minute
```

The tests need no GPU and download nothing. Versions are pinned to those that produced the reference numbers
(PyTorch 2.13.0, transformers 5.17.0).

## Quick Start

```python
from jevidence import Jevidence

jev = Jevidence.load("qwen3.5-4b")   # the released probe; downloads Qwen/Qwen3.5-4B at its pinned revision (9 GB)

document = ("The trial enrolled 120 adults with hypertension. After eight weeks, systolic blood pressure fell by "
            "12 mmHg in the drug group.\nThe placebo group showed no change. Side effects were mild.")
options = [("true", "The document supports the claim."), ("false", "The document does not support the claim.")]
result = jev("Claim: the drug lowered blood pressure. Does the document support the claim?", options, document)

print("decision:", result.decision, result.probs.round(3))
for j in result.top(2):
    print(f"{result.scores[j]:9.3f}  {result.units[j]!r}")
```

```text
decision: true [0.999 0.001]
    3.969  'After eight weeks, systolic blood pressure fell by 12 mmHg in the drug group.\n'
    1.482  'The placebo group showed no change. '
```

`result.units` is the document cut into units ([`segment.py`](src/jevidence/segment.py)); pass `units=[...]` instead of
a document to use your own. The whole method is [`pipeline.py`](src/jevidence/pipeline.py),
[`attention.py`](src/jevidence/attention.py) and [`probe.py`](src/jevidence/probe.py).

Probes are released for four open models:

| `Jevidence.load(...)` | Hugging Face model | Global-attention layers | Heads `H` | Window `K` | GPU memory |
|---|---|---|---:|---:|---:|
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` | 8 of 32 | 128 | 11 | 10 GiB |
| `gemma4-12b` | `google/gemma-4-12B-it` | 8 of 48 | 128 | 15 | 24 GiB |
| `qwen3.6-27b` | `Qwen/Qwen3.6-27B` | 16 of 64 | 384 | 9 | 53 GiB |
| `gemma4-31b` | `google/gemma-4-31B-it` | 10 of 60 | 320 | 3 | 60 GiB |

Each probe is a small JSON file in [`src/jevidence/probes/`](src/jevidence/probes) with the model revision, the layers
and the weights; the sha256 of the weights is checked on load.

<details>
<summary><b>Leave-one-out, and two harmless messages</b></summary>

- `jev.decision_model.leave_one_out(question, options, result.units, result.probs)` gives the leave-one-out drops, at
  one extra forward pass per unit.
- "You are sending unauthenticated requests to the HF Hub" is harmless.
- For the Qwen models, "`causal_conv1d_fn` / `chunk_gated_delta_rule` is falling back to its reference PyTorch
  implementation" is harmless and expected: the reference numbers were produced with that fallback. Installing
  `flash-linear-attention` or `causal-conv1d` is faster but changes the numbers slightly.

</details>

## Reproduce the paper

Three commands per model: get the evaluation data, score all 3,279 questions, and compare with the reference numbers.

```bash
python -m jevidence.data data --download                  # the seven evaluation datasets, verified by checksum
python scripts/evaluate.py --model qwen3.5-4b             # -> results/qwen3.5-4b/
python scripts/reproduce_table.py --model qwen3.5-4b      # compares with expected/qwen3.5-4b.json, cell by cell
```

`reproduce_table.py` prints every cell with pass or fail, and exits with 1 if a cell fails or a result is missing.
The download is refused until the data address is set ([PLACEHOLDER: `DATA_URL` in `src/jevidence/data.py`]); the
manual steps are in [`data/README.md`](data/README.md).

| Command | What it reproduces | In the paper |
|---|---|---|
| `evaluate.py` | Jevidence: Hit@1, Recall@5, AUROC per dataset and pooled | Figure 3 (base LLMs), Appendix B.2 |
| `evaluate.py` | the training-free sum: attention summed over the same heads, no fitted weights | Appendix A.2, Appendix B.2 |
| `evaluate.py` | the model's decision accuracy | Appendix B.2 |
| `evaluate.py --loo` | leave-one-out, about 37 extra forward passes per question | Figure 3, Appendix B.2 |

Pooled Hit@1 of Jevidence over the 3,279 questions, as stored in [`expected/`](expected):

| Model | Jevidence Hit@1 | `evaluate.py` on one H200 | with `--loo` |
|---|---:|---:|---:|
| `qwen3.5-4b` | 73.8 | 7 min | 4.6 h |
| `gemma4-12b` | 89.0 | 6 min | 5.0 h |
| `qwen3.6-27b` | 77.9 | 16 min | about 9-10 h |
| `gemma4-31b` | 88.9 | 14 min | about 9-10 h |

`evaluate.py --dataset <name>` runs one dataset, so a model can be split into seven jobs.

<details>
<summary><b>Hardware and numerical tolerance</b></summary>

The reference numbers were produced on one NVIDIA H200 with bfloat16 weights, SDPA attention (cuDNN attention off),
attention features recomputed in float32, and batch size 1. Times above exclude model loading. The 4B model fits on a
16 GB GPU, the 12B model needs about 32 GB, and the two large models need an 80 GB GPU.

Every cell in `expected/` has a tolerance of **1.0 percentage point**, fixed before any comparison was run.

| GPU | Model | Cells passing | Decisions changed (of 3,279) |
|---|---|---:|---:|
| H200 | `qwen3.5-4b` | 56 of 56 | 0 |
| H200 | `gemma4-12b` | 56 of 56 | 0 |
| A100 | `qwen3.5-4b` | 56 of 56 | 16 |
| A100 | `gemma4-12b` | 54 of 56 | 27 |

- **On an H200** the package reproduces the stored numbers exactly: the same decision and the same top-ranked unit on
  every question.
- **On other GPUs** expect small differences, not identical output. On an A100, Jevidence passed every cell for both
  models. The two failing cells are the training-free sum on MultiRC and ConditionalQA for `gemma4-12b`, 1.0 and 1.1
  points from the stored value.
- One question moves Hit@1 by 100/n points on a dataset of n questions: 0.49 points on ContractNLI (206 questions).
- Gemma-4-12B-it is loaded with its text-only attention masks ([`model.py`](src/jevidence/model.py)), which avoids a
  wrong result of PyTorch's memory-efficient attention kernel for that model.
- Leave-one-out on the two large models was checked on 10 questions per dataset only; their stored leave-one-out
  numbers come from the reference runs.

</details>

<details>
<summary><b>What this repository does not reproduce</b></summary>

- **Fitting the released probes.** They were fitted on 44,747 training and 2,320 development questions that are not
  public. [`scripts/fit_probe.py`](scripts/fit_probe.py) runs the same recipe (leave-one-out targets, per-question
  Pearson loss, window selection; paper, Appendix A.1) on your own questions. A refitted probe is equivalent to a
  released one, not identical. The fit is deterministic: the paper's three training seeds gave bit-identical probes,
  so one probe per model is released.
- **The paper's decision-tuned models.** Only the four open base models are covered.
- **The other attribution baselines, the figures and the latency study.**

</details>

## Repository

| Path | Content |
|---|---|
| [`src/jevidence/`](src/jevidence) | the package, one file per step: `prompt`, `segment`, `model`, `attention`, `probe`, `pipeline`, `metrics`, `data`, `fit` |
| [`src/jevidence/probes/`](src/jevidence/probes) | one fitted probe per model (JSON) |
| [`scripts/`](scripts) | `evaluate.py`, `reproduce_table.py`, `fit_probe.py` |
| [`expected/`](expected) | the reference numbers per model, dataset and metric, with the tolerance |
| [`data/`](data) | how to get the evaluation data, which is distributed separately |
| [`tests/`](tests) | CPU tests with a tiny random model and stored per-question records |
| [`AGENTS.md`](AGENTS.md) | the same map for coding agents: commands, costs, and the rules that keep the numbers stable |

## Citation

```bibtex
@article{anonymous2026jevidence,
  title  = {Fast Evidence Localization for System One Models},
  author = {Anonymous},
  year   = {2026}
}
```

## Questions

Open an issue. The code is under the MIT License ([`LICENSE`](LICENSE)). [PLACEHOLDER: licence of the probe weights.]
