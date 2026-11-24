"""The Jeff 1.1 System One models: their decision head and their bidirectional attention.

A Jeff 1.1 repository holds the merged weights of a plain transformers causal LM, loaded like a base
LLM (model.py), and three files read here: jeff_config.json (its presence marks a Jeff model),
head_config.json and head.safetensors. The prompt is the base LLMs' prompt (prompt.py; Jeff's format
"direct-options-v1"). This module re-implements the two parts of the Jeff serving code that the
decision pass needs: jeff/head.py and jeff/bidir.py of github.com/j-geuter/Jeff, tag v1.3.0
(Apache-2.0), which serves the released models.

transformers internals relied on: `cached_file` with `_raise_exceptions_for_missing_entries`; the
mask builders of `masking_utils`; `model.model.layers[i].self_attn.is_causal`, which SDPA reads when
a layer gets no mask.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import masking_utils
from transformers.utils import cached_file

from .prompt import LETTERS

FILES = ("jeff_config.json", "head_config.json", "head.safetensors")
PROMPT_VERSION = "direct-options-v1"


def folder(hf_id: str, revision: str, path: str | None = None) -> Path | None:
    """Return the folder with a Jeff model's FILES, or None for any other model.

    The files come from the local copy `path`, or from the Hugging Face Hub at `revision`.
    """
    name, revision = (path, None) if path else (hf_id, revision)
    config = cached_file(name, FILES[0], revision=revision,
                         _raise_exceptions_for_missing_entries=False)
    if config is None:
        return None
    for file in FILES[1:]:
        cached_file(name, file, revision=revision)
    return Path(config).parent


def setup(model, jeff_folder: Path):
    """Return a loaded Jeff model's decision head and its mask builder (None if it is causal)."""
    config = json.loads((Path(jeff_folder) / FILES[0]).read_text())
    if config.get("prompt_version", PROMPT_VERSION) != PROMPT_VERSION:
        raise ValueError(f"{jeff_folder}: prompt format {config['prompt_version']!r} is not "
                         f"supported (only {PROMPT_VERSION!r})")
    head = DecisionHead.load(jeff_folder, model.device)
    return head, bidirectional(model, config.get("bidirectional"))


class DecisionHead:
    """p(option) from the final hidden state h at T (mirrors jeff/head.py, the "residual" head).

    In float32, one logit per slot: z = c tanh(W0 h / c) + A (h - mu) / sigma + b. The rows of W0
    (`rows`) are the LM head's rows of the letters A-P, c is the final-logit soft-capping (Gemma 4:
    30; none for Qwen), and A, b, mu, sigma were learned. Option i reads slot i. The unused slots
    and the abstain unit of head.safetensors (used only in training) never enter p(option), which
    is a float64 softmax over the question's slots.
    """

    def __init__(self, tensors: dict[str, torch.Tensor], softcap: float | None = None):
        self.rows, self.mu, self.sigma = tensors["base_rows"], tensors["mu"], tensors["sigma"]
        self.weight, self.bias = tensors["delta.weight"], tensors["delta.bias"]
        self.softcap = float(softcap) if softcap else None

    @classmethod
    def load(cls, jeff_folder: Path, device) -> "DecisionHead":
        """Load head_config.json and head.safetensors (fp32) onto `device`."""
        config = json.loads((Path(jeff_folder) / FILES[1]).read_text())
        extras = config.get("extra_dim") or config.get("extra_layers") or config.get("logit_stats")
        if config.get("kind") != "residual" or extras or config.get("k_slots") != len(LETTERS):
            raise ValueError(f"{jeff_folder}: unsupported decision head {config}")
        tensors = load_file(str(Path(jeff_folder) / FILES[2]), device=str(device))
        return cls({k: v.float() for k, v in tensors.items()}, config.get("softcap"))

    def __call__(self, hidden: torch.Tensor, n_options: int) -> np.ndarray:
        """Return p(option) for the first `n_options` slots, float64, in option order."""
        # h as the serving code reads it: bfloat16, then float32, with a batch axis.
        h = hidden.to(torch.bfloat16).float()[None]
        z = h @ self.rows.T
        if self.softcap is not None:
            z = self.softcap * torch.tanh(z / self.softcap)
        z = z + torch.nn.functional.linear((h - self.mu) / self.sigma, self.weight, self.bias)
        z = z[0, :n_options].cpu().numpy().astype(np.float64)
        p = np.exp(z - z.max())
        return p / p.sum()


# The mask of each layer type (jeff/bidir.py, attention_arg).
MASKS = {"full_attention": masking_utils.create_bidirectional_mask,
         "sliding_attention": masking_utils.create_sliding_window_causal_mask,
         "linear_attention": masking_utils.create_recurrent_attention_mask}


def bidirectional(model, mode: str | None):
    """Let the full-attention layers read the prompt in both directions (mirrors jeff/bidir.py).

    Mode "full" (Jeff-1.1-Medium, -Qwen-27B, -Qwen-4B; Jeff-1.1-Large has None, then nothing
    changes and None is returned) marks the full-attention layers non-causal and returns
    `masks(input_ids)`, the attention_mask argument for batch size 1 without padding: one mask per
    layer type. The full-attention layers then get no mask, so SDPA lets every token attend to every
    token; the sliding-window (Gemma) and linear-attention (Qwen) layers keep their causal masks.
    """
    if mode is None:
        return None
    if mode != "full":
        raise ValueError(f"bidirectional mode {mode!r} is not supported (only 'full')")
    stack = model.model
    for layer, kind in zip(stack.layers, stack.config.layer_types):
        if kind == "full_attention":
            layer.self_attn.is_causal = False

    def masks(input_ids: torch.Tensor) -> dict:
        # The stub gives the builders the shape, dtype and device of the input embeddings.
        stub = torch.empty((*input_ids.shape, 1), dtype=stack.dtype, device=input_ids.device)
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        return {kind: MASKS[kind](config=stack.config, inputs_embeds=stub, past_key_values=None,
                                  attention_mask=torch.ones_like(input_ids),
                                  position_ids=position_ids)
                for kind in set(stack.config.layer_types)}

    return masks
