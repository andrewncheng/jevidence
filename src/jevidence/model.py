"""The frozen decision model (paper, Section 2, Eq. 1 and Appendix A.5).

This file loads the model at a pinned revision, reads the decision at the readout position T, runs
the decision pass that also records unit attention, and computes leave-one-out.

The decision is read from the next-token distribution at T, restricted to the option letters. Each
letter L has up to two single-token forms, "L" and " L". Their logits are computed in float32 from
the final hidden state (with the model's final logit soft-capping, if any). A softmax runs over the
forms of the question's letters, and p(option) is the summed probability of its letter's forms. No
token is generated. A Jeff 1.1 model decides with its own decision head instead (jeff.py).

transformers internals relied on, besides those listed in attention.py: `model.model(...)` returning
the final, normalized hidden states as `last_hidden_state`; `get_output_embeddings()`;
`final_logit_softcapping` and, for Gemma-4-12B-it, `use_bidirectional_attention` in the text config.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import transformers

from . import jeff
from .attention import UnitAttention, global_heads
from .prompt import LETTERS, Option, context_without, encode, render


def load(hf_id: str, revision: str, device: str = "cuda", path: str | None = None):
    """Load the model and its tokenizer; returns (model, tokenizer).

    The model is in bfloat16 with SDPA attention, in eval mode and without gradients. `path` is a
    local copy of the same revision; without it the files are downloaded from the Hugging Face Hub
    at `revision`.
    """
    name, revision = (path, None) if path else (hf_id, revision)
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device}, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"{name}: checkpoint did not load completely: {info}")
    model.eval().requires_grad_(False)
    _text_only_masks(model)
    # The reference runs did not use cuDNN attention.
    torch.backends.cuda.enable_cudnn_sdp(False)
    return model, tokenizer


def _text_only_masks(model) -> None:
    """Switch off Gemma-4-12B-it's "vision" attention mode for text-only input.

    A workaround, as in the reference runs. With use_bidirectional_attention == "vision", its
    unified class gives every layer an explicit attention mask. With that mask, torch 2.13's
    memory-efficient SDPA kernel returns a wrong last query row (the readout T) in the global layers
    (one key/value head, repeated with stride 0) whenever the prompt length is 1 mod 32. Text-only
    input needs no such mask: with the flag off, the global layers take SDPA's causal path, as in
    the other Gemma 4 models. The mask values do not change.
    """
    text = model.config.get_text_config()
    is_unified_gemma = type(model).__name__ == "Gemma4UnifiedForConditionalGeneration"
    if is_unified_gemma and getattr(text, "use_bidirectional_attention", None) == "vision":
        text.use_bidirectional_attention = None


class OptionReadout:
    """Option probabilities from the final hidden state at T."""

    def __init__(self, model, tokenizer):
        # The letter forms that are one token and decode back to themselves, and the letter of each.
        forms, letters = [], []
        for j, letter in enumerate(LETTERS):
            for form in (letter, " " + letter):
                ids = tokenizer.encode(form, add_special_tokens=False)
                if len(ids) == 1 and tokenizer.decode(ids) == form:
                    forms.append(ids[0])
                    letters.append(j)
        weight = model.get_output_embeddings().weight
        self.rows = weight[torch.tensor(forms, device=weight.device)].float()  # [forms, d]
        self.letter = np.asarray(letters)
        text_config = model.config.get_text_config()
        self.softcap = getattr(text_config, "final_logit_softcapping", None)

    def __call__(self, hidden: torch.Tensor, n_options: int) -> np.ndarray:
        """Return p(option) for the first `n_options` letters, float64, in option order."""
        logits = self.rows @ hidden.float()
        if self.softcap:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        # Softmax in float64 over the forms of this question's letters, then a sum per letter.
        mine = self.letter < n_options
        z = logits.cpu().numpy()[mine].astype(np.float64)
        p = np.exp(z - z.max())
        return np.bincount(self.letter[mine], weights=p / p.sum(), minlength=n_options)


@dataclass
class Pass:
    probs: np.ndarray        # p(option | x), float64, in option order
    attention: torch.Tensor  # [positions, m, H]: A_{T-d}[j, h] for d = 0, 1, ... (d = 0 is T)


class DecisionModel:
    """A frozen decision model with its tokenizer; nothing here changes its weights.

    `jeff_folder` holds a Jeff 1.1 model's own files (jeff.py): its decision head then replaces the
    letter readout, and a bidirectional model gets its attention masks in every pass.
    """

    def __init__(self, model, tokenizer, jeff_folder=None):
        self.model, self.tokenizer = model, tokenizer
        self.layers, self.heads = global_heads(model.config)
        self.has_decision_head = jeff_folder is not None
        if jeff_folder is None:
            self.readout, self.masks = OptionReadout(model, tokenizer), None
        else:
            self.readout, self.masks = jeff.setup(model, jeff_folder)

    @classmethod
    def load(cls, hf_id: str, revision: str, device: str = "cuda",
             path: str | None = None) -> "DecisionModel":
        """Load the model and tokenizer at `revision` (see the function `load`).

        A model whose repository has jeff_config.json is a Jeff 1.1 model (jeff.py).
        """
        return cls(*load(hf_id, revision, device, path), jeff.folder(hf_id, revision, path))

    @torch.inference_mode()
    def run(self, question: str, options: list[Option], units: list[str], positions: int) -> Pass:
        """Run one batch-1 forward pass: the decision and A_t for t = T, ..., T-(positions-1)."""
        enc = encode(self.tokenizer, question, options, units)
        device = self.readout.rows.device
        last = len(enc.ids) - 1
        token_unit = torch.as_tensor(enc.token_unit, device=device, dtype=torch.long)
        query_positions = [last - d for d in range(positions)]
        with UnitAttention(self.layers, query_positions, token_unit, enc.n_units) as capture:
            hidden = self._final_hidden(enc.ids)
        return Pass(self.readout(hidden, len(options)), capture.result())

    @torch.inference_mode()
    def leave_one_out(self, question: str, options: list[Option], units: list[str],
                      probs: np.ndarray) -> np.ndarray:
        """Return the drop d_j = p(a | x) - p(a | x without unit j) of every unit j (Eq. 1).

        a is the decision on the full input; `probs` is p(. | x).
        """
        answer = int(np.argmax(probs))
        drops = []
        for j in range(len(units)):
            prompt = render(self.tokenizer, question, options, context_without(units, j))
            hidden = self._final_hidden(self.tokenizer.encode(prompt, add_special_tokens=False))
            drops.append(probs[answer] - self.readout(hidden, len(options))[answer])
        return np.asarray(drops)

    def _final_hidden(self, ids: list[int]) -> torch.Tensor:
        """Run the model without its output layer and return the final hidden state at T."""
        input_ids = torch.tensor([ids], device=self.readout.rows.device)
        # A bidirectional Jeff model gets its masks (jeff.py); other models build their own.
        masks = None if self.masks is None else self.masks(input_ids)
        out = self.model.model(input_ids=input_ids, attention_mask=masks, use_cache=False,
                               return_dict=True)
        return out.last_hidden_state[0, -1]
