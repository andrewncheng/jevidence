# Jevidence

Code, trained probes and reference numbers for the paper **"Fast evidence localization for System One models"**
([PLACEHOLDER: link to the paper]).

A System One model reads a question, its answer options and a document, and gives its decision in one forward pass,
at the last prompt position T. Jevidence ranks the document's units (sentences, lines, table rows) by how likely they
are to be the evidence for that decision, **from the same forward pass**. Its input is a set of attention features:
for each unit and each attention head of the model's global-attention layers, the attention that a prompt position
pays to the unit, summed over the unit's tokens. Jevidence takes these features at T and averaged over the K positions
before T, and scores each unit with a linear probe, one weight per feature and no bias (paper, Eq. 3):

```
b_j = [ A_T[j, :] | mean_{k=1..K} A_{T-k}[j, :] ]  (2H features: H heads of the global-attention layers)
s_j = theta^T b_j
```

Scores are not normalized: only their order within one question means something. The probe is fitted to the model's
own leave-one-out drops; no human evidence labels are used for training. The training-free sum (paper, Appendix A.2)
is the same score with fixed weights: each unit's attention summed over all those heads and averaged over T, T-1, T-2
and T-3.

## Install

Python 3.12, a CUDA GPU, and an NVIDIA driver that supports CUDA 13.0 (the pinned torch is the CUDA 13.0 build; the
reference runs used driver 610.57). The versions are pinned to those that produced the reference numbers.

```bash
git clone <this repository> jevidence && cd jevidence
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[test]"
python -m pytest            # CPU only, under a minute, no download
```

## Ten lines

```python
from jevidence import Jevidence

jev = Jevidence.load("qwen3.5-4b")        # the released probe; downloads Qwen/Qwen3.5-4B at the pinned revision (9 GB)
document = ("The trial enrolled 120 adults with hypertension. After eight weeks, systolic blood pressure fell by "
            "12 mmHg in the drug group.\nThe placebo group showed no change. Side effects were mild.")
options = [("true", "The document supports the claim."), ("false", "The document does not support the claim.")]
result = jev("Claim: the drug lowered blood pressure. Does the document support the claim?", options, document)
print("decision:", result.decision, result.probs.round(3))
for j in result.top(2):
    print(f"{result.scores[j]:9.3f}  {result.units[j]!r}")
```

This runs from any folder once the package is installed. `result.units` is the document cut into units
(`jevidence.segment`); pass `units=[...]` instead of a document to use your own units.
`jev.decision_model.leave_one_out(question, options, result.units, result.probs)` gives the leave-one-out drops (one
extra pass per unit). Messages such as "You are sending unauthenticated requests to the HF Hub" and, for the Qwen
models, "`causal_conv1d_fn` / `chunk_gated_delta_rule` is falling back to its reference PyTorch implementation" are
harmless: the reference numbers were produced with that fallback.

## Reproduce the paper's numbers

Get the evaluation data into `data/` (see `data/README.md`). From the repository root,
`python -m jevidence.data data --download` fetches and verifies it; it is refused until the data address
(`DATA_URL` in `src/jevidence/data.py`) is set. The same by hand, with that address:

```bash
curl -L -o data/jevidence-data-v1.tar.gz <DATA_URL> && tar -xzf data/jevidence-data-v1.tar.gz -C data
python -m jevidence.data data                                 # verifies every file
```

Then, per model:

```bash
python scripts/evaluate.py --model qwen3.5-4b               # all seven datasets -> results/qwen3.5-4b/
python scripts/reproduce_table.py --model qwen3.5-4b         # compares with expected/qwen3.5-4b.json, cell by cell
```

`expected/` holds the reference numbers behind the paper: Hit@1, Recall@5 and AUROC of Jevidence, the training-free
sum and leave-one-out, and decision accuracy, per dataset and for all 3,279 questions, from the reference runs that
produced the paper's tables (the paper prints a rounded subset of them). `reproduce_table.py` prints every cell with
pass or fail and exits with 1 if a cell fails or the results are incomplete. Add `--loo` to `evaluate.py` to also run
leave-one-out (about 37 extra forward passes per question); `reproduce_table.py` then checks it too.

| model (`--model`) | Hugging Face id | revision | global layers | H | K | Jevidence Hit@1 |
|---|---|---|---|---:|---:|---:|
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` | `851bf6e8` | 8 of 32 | 128 | 11 | 73.8 |
| `gemma4-12b` | `google/gemma-4-12B-it` | `707f0a3b` | 8 of 48 | 128 | 15 | 89.0 |
| `qwen3.6-27b` | `Qwen/Qwen3.6-27B` | `6a9e13bd` | 16 of 64 | 384 | 9 | 77.9 |
| `gemma4-31b` | `google/gemma-4-31B-it` | `842da379` | 10 of 60 | 320 | 3 | 88.9 |

The full revisions, layers and weights are in `src/jevidence/probes/<model>.json`; each file carries the sha256 of
its weights, checked when it is loaded. The paper's tables say that Jevidence scores average three training seeds:
the fit is deterministic, the three seeds gave bit-identical probes, and the release ships that one probe per model.
The paper's decision-tuned models are not part of this release. [PLACEHOLDER: licence of the probe weights.]

## Hardware and run time

The reference numbers were produced on one NVIDIA H200 with bfloat16 weights, SDPA attention (cuDNN attention off),
attention features recomputed in float32, batch size 1, torch 2.13.0 (CUDA 13.0) and transformers 5.17.0. Times are
for all 3,279 questions on one H200, model loading not included.

| model | weights | GPU memory (peak) | `evaluate.py` | with `--loo` |
|---|---:|---:|---:|---:|
| `qwen3.5-4b` | 9 GB | 10 GiB | 7 min | 4.55 h |
| `gemma4-12b` | 24 GB | 24 GiB | 6 min | 4.97 h |
| `qwen3.6-27b` | 54 GB | 53 GiB | 16 min | about 9-10 h |
| `gemma4-31b` | 62 GB | 60 GiB | 14 min | about 9-10 h |

So the 4B model runs on any recent GPU with 16 GB, the 12B needs about 32 GB, and the two large models an 80 GB GPU.
Leave-one-out on the two large models was checked here on 10 questions per dataset only; their expected
leave-one-out numbers come from the reference runs. `evaluate.py --dataset` splits a run into one job per dataset.

Two model-specific details, both as in the reference runs: the Qwen 3.5 / 3.6 linear-attention layers run with the
reference PyTorch implementation of `transformers` (installing `flash-linear-attention` or `causal-conv1d` makes them
faster but changes the numbers slightly), and Gemma-4-12B-it is loaded with its text-only attention masks
(`jevidence/model.py`; this avoids a wrong result of PyTorch's memory-efficient attention kernel for that model).

## Numerical tolerance

On the reference setup the package reproduces the per-unit scores behind the paper's tables to float32 precision
(largest difference 5e-5 on scores of order 1-10) with the same top-ranked unit on every question, and the decisions
and leave-one-out drops to 1e-15. `expected/` states a tolerance of **1.0 percentage point** per cell, fixed before
any parity run. It is generous on the reference setup (every cell within 0.0001 points) and tight for the smallest
datasets on other hardware, where one question moves Hit@1 by 100/n points (0.49 for ContractNLI's 206 questions).

**Other hardware.** On an NVIDIA A100 (same versions and precision) `qwen3.5-4b` passed 56 of 56 cells: 16 of 3,279
decisions and 95 top-ranked units changed, and the largest per-dataset Hit@1 shift was 0.97 points (ContractNLI, where
one question is 0.49 points). Expect differences of that size, not bit-identical output, elsewhere.

## What is and is not reproducible

- **Reproducible**: every number in `expected/`, from the released probes, the pinned public models and the evaluation
  files: Jevidence, the training-free sum, leave-one-out, decision accuracy.
- **Not reproducible from this repository**: fitting the probes. They were fitted on 44,747 training and 2,320
  development questions that are not public. `scripts/fit_probe.py` runs the recipe (leave-one-out targets,
  per-question Pearson loss, window selection; Appendix A.1) on your own questions with `jevidence/fit.py`, a
  re-implementation of the research code; a refitted probe is equivalent to, not identical with, a released one.
- **Not included**: the other attribution baselines of the paper, the figures and the latency study.

## Layout

```
src/jevidence/          the package (one file per step; see AGENTS.md for the map)
src/jevidence/probes/   one fitted probe per model (JSON)
expected/               the reference numbers per model, dataset and metric, with the tolerance
scripts/                evaluate.py, reproduce_table.py, fit_probe.py
data/                   README for the evaluation data (distributed separately) and fetch_multirc.py
tests/                  CPU tests with a tiny random model and stored per-question records
```

## Citation

See `CITATION.cff`. Code under the MIT licence (`LICENSE`).
