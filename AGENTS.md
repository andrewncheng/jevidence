# Notes for AI agents

Read `README.md` first. This file is the map, the commands, the costs and the rules that keep the numbers in
`expected/` reproducible. Run everything from the repository root after `pip install -e ".[test]"`.

## Code map (one question, top to bottom)

| step | file (under `src/jevidence/`) | what it does | paper |
|---|---|---|---|
| 1 | `segment.py` | context -> units (sentence/line rules, at most 64 units by merging the shortest neighbours) | App. A.6 |
| 2 | `prompt.py` | the two chat messages, the rendered prompt, and the unit of every prompt token | App. A.5, Eq. 2 |
| 3 | `attention.py` | the global-attention layers and heads; A_t[j, h] captured during the forward pass | Eq. 2 |
| 4 | `model.py` | `DecisionModel`: loads the pinned model; one pass gives the decision and A_t; leave-one-out | Sec. 2, Eq. 1 |
| - | `jeff.py` | the Jeff 1.1 models: decision head and bidirectional attention (see "Jeff 1.1 models") | |
| 5 | `probe.py` | B(x) = [A_T, mean of A_{T-1..T-K}], score = theta^T b_j; the training-free sum; probe files | Eq. 3, A.1-A.2 |
| 6 | `pipeline.py` | `Jevidence`: steps 1-5 for one question (`DecisionModel` + `Probe`) | Sec. 2 |
| - | `metrics.py` | marked units, Hit@k, Recall@k, AUROC, bootstrap intervals over contexts, per-record summaries | Sec. 3 |
| - | `data.py` | the evaluation data: download, checksums, loading, assembling the fallback form | Sec. 3, A.4 |
| - | `fit.py` | fitting theta (a re-implementation): per-question Pearson loss, selection criterion Q | App. A.1 |
| - | `probes/<model>.json` | one released probe per model (K, H and weights); files with `"runnable": false` are weights only | App. A.1 |
| - | `scripts/evaluate.py` | runs a model on datasets, writes per-question records and metrics | |
| - | `scripts/reproduce_table.py` | compares records with `expected/<model>.json`, pass/fail per cell | |
| - | `scripts/fit_probe.py` | the fitting recipe, on the released training questions or your own (needs a GPU) | App. A.1 |
| - | `data/fetch_multirc.py` | rebuilds the MultiRC text from the original release for the fallback form | |

## Commands

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[test]"
python -m pytest                                          # CPU, under a minute; data/tokenizer tests skip if absent
JEVIDENCE_DATA=data JEVIDENCE_DOWNLOAD=1 python -m pytest # also: released units, overlap rule, reference token ids
python -m jevidence.data data --download                  # get and verify the data bundle from Hugging Face; the
                                                          # dataset is private for now (needs `hf auth login`)
python -m jevidence.data data                             # verify the evaluation files (exit 1 on mismatch)
python -m jevidence.data data --download --training       # the 44,747 + 2,320 training questions, data/training/
python data/fetch_multirc.py data                         # only if MultiRC came in the fallback form (data/README.md)
python scripts/evaluate.py --model qwen3.5-4b --dataset multirc --limit 5      # GPU smoke test, ~1 min
python scripts/evaluate.py --model qwen3.5-4b                                  # all datasets
python scripts/reproduce_table.py --model qwen3.5-4b                           # Jevidence + accuracy; exit 1 if a cell fails
python scripts/reproduce_table.py --model qwen3.5-4b --baselines               # also the training-free sum and leave-one-out
```

Every script has `--help` and exits non-zero on failure; `evaluate.py` and `reproduce_table.py` write JSON next to
what they print (`results/<model>/<dataset>.metrics.json`, `results/<model>/table.json`). `reproduce_table.py`
refuses results with fewer questions than released (e.g. after `--limit`). `--model-path DIR` uses a local copy of
the pinned revision instead of downloading. `tests/test_reproduce.py` checks the metric path against `expected/` on
stored per-question records (no GPU).

## Cost per model (one H200, batch size 1, all 3,279 questions)

| model | download | GPU memory (peak) | `evaluate.py` | `evaluate.py --loo` |
|---|---:|---:|---:|---:|
| `qwen3.5-4b` | 9 GB | 10 GiB | 7 min | 4.55 h |
| `gemma4-12b` | 24 GB | 24 GiB | 6 min | 4.97 h |
| `qwen3.6-27b` | 54 GB | 53 GiB | 16 min | about 9-10 h (not run in full here) |
| `gemma4-31b` | 62 GB | 60 GiB | 14 min | about 9-10 h (not run in full here) |

Times exclude model loading (1-3 minutes from a local disk). Split long runs by `--dataset`; one job per dataset is
the simplest way to parallelize leave-one-out. Run models only on a GPU machine or job, never on a shared login node.

`scripts/fit_probe.py` on all 47,067 training questions, on one H200: 6.9 h for `qwen3.5-4b` (one full run, split
over nine jobs; estimate 6.6 h); estimated from 400 timed questions, 6.1 h (`gemma4-12b`), 12.3 h (`gemma4-31b`) and
16.5 h (`qwen3.6-27b`). The ten fits after the passes take under a minute.
`--train-limit N` and `--dev-limit N` use only the first N questions of the `--train` and `--dev` files (both files
are in random order). The cache `<out>.cache.npz` is reused only for the same model and the same questions.
`--stored-drops data/training/loo/<model>.json` (`gemma4-12b`, `gemma4-31b` only) reuses our stored leave-one-out drops
for the 40,830 questions whose prompt and units equal the research input: an estimated 1.3 h and 2.4 h for a full fit.

## Invariants (changing any of these changes the numbers)

- **Global-attention layers only.** Attention is read from the layers whose `layer_types` entry is
  `"full_attention"`; sliding-window (Gemma) and linear-attention (Qwen) layers are never read. Heads are ordered layer
  by layer, then by head index; the probe's weights follow that order (probe file: `layers`, `heads`).
- **Positions.** T is the last token of the rendered prompt (generation prompt included, thinking disabled). Feature
  block 1 is A_T; block 2 is the mean over T-1, ..., T-K, with K = `window` from the probe file. The training-free
  sum is the mean over T, T-1, T-2, T-3 of the head sums (K = 3 always).
- **Attention weights** are the float32 softmax recomputed from the SDPA call's query and key, with the layer's own
  scaling and mask; grouped key/value heads are repeated as the layer does. The model runs in bfloat16 with
  `attn_implementation="sdpa"` and cuDNN attention off, batch size 1, no KV cache. The capture swaps the process-wide
  SDPA function, so it is not thread-safe; the transformers internals it relies on are listed in `attention.py` and
  `model.py`.
- **Exact prompt.** System message and JSON payload as in `prompt.py` (`json.dumps(..., ensure_ascii=False)`, keys in
  the order evidence, criterion, options; option descriptions `"<key>: <text>"`, or an option's own `description`,
  which only the training files use; letters A, B, ...), rendered by the model's own chat template with
  `add_generation_prompt=True, enable_thinking=False`, tokenized without added special tokens. Yes/no questions list
  `true` before `false`.
- **Unit order is context order**, and the units tile the context (`"".join(units) == context`).
- **Tokens of a unit** (`prompt.deletion_spans`): the characters that deleting the unit removes from the prompt, placed
  after the longest common prefix of the full and the shortened prompt. For about a quarter of the units this is the
  unit's own span shifted right by the few leading characters it shares with the next unit (e.g. `"The "`), so a
  boundary token can go to the previous unit; a unit whose whole text begins the unit before it gets no tokens and
  scores 0 (25 of 120,730 evaluation units; pinned by a test). The released probes were fitted with this map; do not
  "fix" it.
- **Gemma-4-12B-it** is loaded with `use_bidirectional_attention` switched off for text-only input (`model.py`,
  `_text_only_masks`). Without it, PyTorch 2.13's memory-efficient SDPA kernel returns a wrong readout row for prompt
  lengths of 1 mod 32 (observed without it: 61 of 3,279 decisions and 163 top-ranked units differ from the
  reference runs).
- **Decision**: float32 logits of the single-token letter forms `"L"` and `" L"` from the final hidden state (with
  the model's final logit soft-capping), a float64 softmax over the forms of the question's letters, summed per
  letter. The decision is the first maximum.
- **Leave-one-out** re-renders and re-tokenizes the prompt without the unit (an empty context becomes
  `"(no evidence)"`); the decision of the full input is held fixed.
- **Ties** in a ranking go to the lower unit index (stable sort); AUROC counts ties as one half.
- **Metrics** are averaged with equal weight per question over the 3,279 marked questions.

## What not to change

- `src/jevidence/probes/*.json` and `expected/*.json`: they are the released artefacts. A probe file that fails its
  sha256 check refuses to load. If a number does not reproduce, report it; never edit `expected/` to make a check pass.
- The pinned versions in `pyproject.toml` and the model revisions in the probe files. Newer versions may work but are
  not what the expected numbers were produced with.
- Do not add `flash-linear-attention` or `causal-conv1d` when checking parity (they change the Qwen numbers slightly).
- Do not tune or select anything on the evaluation sets; they are for measuring only.

## Parity record

On one H200 with the pinned versions, against the reference runs behind the paper's tables (all 3,279 questions,
each of the four base LLMs):

- prompt token ids and token-to-unit maps: identical for every question (CPU check with each model's tokenizer);
- Jevidence scores: largest absolute difference 5e-5 (scores are of order 1 to 10), the same top-ranked unit on every
  question; training-free sum: largest difference 4e-6, same top-ranked unit everywhere;
- decisions: option probabilities equal to 1e-15, no decision changed;
- leave-one-out drops: equal to 1e-15 (all questions for `qwen3.5-4b`, the first 10 per dataset for the others);
- `reproduce_table.py --baselines`: every cell passes, largest difference below 0.0001 points.

On an A100, `qwen3.5-4b` passed every cell and `gemma4-12b` passed every Jevidence and accuracy cell. With
`--baselines`, `gemma4-12b` missed two training-free-sum cells by 1.0 and 1.1 points (README, "Results by GPU").

## Jeff 1.1 models

`jeff.py` holds everything specific to the four Jeff 1.1 models. A model whose repository (or `--model-path`) has
`jeff_config.json` is a Jeff model: `DecisionModel.load` then reads `head_config.json` and `head.safetensors`, and
`model.py` calls `jeff.setup` instead of building the letter readout. The prompt and the token-to-unit map are the
base LLMs' (identical token ids on all 3,279 questions).

- **Decision**: the decision head of the Jeff serving code (`jeff/head.py`, github.com/j-geuter/Jeff v1.3.0), in
  float32 on the final hidden state (bfloat16, then float32): `c tanh(W0 h / c) + A (h - mu) / sigma + b`; option i
  reads slot i; the abstain unit and the unused slots are ignored; p is a float64 softmax over the question's slots.
- **Bidirectional attention** (`"bidirectional": "full"`: Medium, Qwen-27B, Qwen-4B; Large is causal): as
  `jeff/bidir.py`, the full-attention layers get `is_causal = False` and no mask, every pass gets one mask per layer
  type, and `attention.py` then recomputes their softmax rows over all keys (no causal mask).
- Do not change: the head arithmetic and its order, the bfloat16 rounding of h, the masks, or the `is_causal`
  handling in `attention.py`. The base LLMs never enter `jeff.py`: their probes, readout and capture are unchanged.
- The four Jeff probe files have `"decision_head": true`. `Jevidence` refuses such a probe on a model loaded without
  its head (for example offline, when the head files were never downloaded). GPU parity on an H200 against the
  benchmark's stored results, all 3,279 questions per model: no decision changed, option probabilities identical,
  the same top-ranked unit everywhere, Jevidence scores within 6e-5.

## Adding a model

A probe file names the model (`hf_id`, `revision`), its global-attention `layers`, `heads` (H), `window` (K) and 2H
weights `theta`. `Jevidence` refuses a probe whose layers or head count do not match the model. New probes come from
`scripts/fit_probe.py`, on the released training questions (`data/training/`) or your own. A refit is close to, not
identical with, a released probe; `training/README.md` in the dataset says why.
