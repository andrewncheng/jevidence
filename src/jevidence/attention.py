"""Unit-level attention from the decision pass (paper, Eq. 2):

    A_t(x)[j, h] = sum over the tokens s of unit j of alpha_h(t, s),

for the query positions t = T, T-1, ..., T-K and every head h of the global-attention layers. Each
such number is an attention feature: how much attention head h, at position t, pays to unit j.

How the attention is captured. The decision pass runs with PyTorch's SDPA kernel, which computes a
layer's output without returning the attention weights. On every layer call, transformers looks up
this kernel by name ("sdpa") in a process-wide table. While `UnitAttention` is active, that table
entry is a wrapper. The wrapper first calls the original function, so every layer's output, and with
it the decision, is exactly that of a plain pass. Then, in the global-attention layers only, it
takes the query and key that the layer passed in and recomputes, in float32, the softmax rows of the
few query positions we need, with the layer's own mask and scaling. It sums each row over the tokens
of each unit. On exit the original function goes back into the table.

transformers internals relied on (checked with transformers 5.17): the function registered as "sdpa"
in `AttentionInterface` and its call signature (module, query [1, H, T, d], key [1, H_kv, T, d],
value, attention_mask, scaling=...); `module.layer_idx`, `module.scaling` and `module.is_causal`;
masks that are None (causal, or no mask at all in a layer whose is_causal is False: the
bidirectional layers of jeff.py) or [1, 1, T, T] (boolean or additive); `config.get_text_config()`
with `layer_types` and `num_attention_heads`. Swapping the registered function is process-wide, so
`UnitAttention` is not thread-safe: one capture at a time per process.
"""
from __future__ import annotations

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface


def global_heads(config) -> tuple[list[int], int]:
    """Return the global-attention layers and H, the number of heads in them.

    In these layers a token attends to every earlier token (Gemma 4 and Qwen 3.5/3.6:
    "full_attention"). Sliding-window and linear-attention layers are never read.
    """
    text = config.get_text_config()
    layer_types = getattr(text, "layer_types", None) or ["full_attention"] * text.num_hidden_layers
    layers = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    return layers, len(layers) * text.num_attention_heads


class UnitAttention:
    """Record A_t during one batch-1 forward pass (a context manager).

    `positions` are the absolute query positions, in the order given, and `token_unit` the unit of
    every token (-1 for none). After the pass, `result()` is a float32 tensor [len(positions), m, H]
    with the heads ordered layer by layer (layer-major, as the probe expects).
    """

    def __init__(self, layers: list[int], positions: list[int], token_unit: torch.Tensor,
                 n_units: int):
        self.layers, self.positions = list(layers), positions
        # onehot[s, j] = 1 if token s belongs to unit j: [tokens, m].
        inside = token_unit >= 0
        self.onehot = torch.zeros(len(token_unit), n_units, dtype=torch.float32,
                                  device=token_unit.device)
        self.onehot[inside.nonzero()[:, 0], token_unit[inside]] = 1.0
        self.blocks: dict[int, torch.Tensor] = {}

    def __enter__(self) -> "UnitAttention":
        # Swap the registered SDPA function for a wrapper (see the module docstring). The wrapper
        # calls the original, which __exit__ puts back.
        self.sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def sdpa_with_capture(module, query, key, value, attention_mask, *args, **kwargs):
            # The layer's output is the original function's, untouched.
            out = self.sdpa(module, query, key, value, attention_mask, *args, **kwargs)
            if module.layer_idx in self.layers:
                scaling = kwargs.get("scaling")
                scaling = module.scaling if scaling is None else scaling
                # As in SDPA: the call's is_causal, else the layer's.
                causal = kwargs.get("is_causal")
                causal = getattr(module, "is_causal", True) if causal is None else causal
                unit_attention = self._unit_attention(query, key, attention_mask, scaling, causal)
                self.blocks[module.layer_idx] = unit_attention
            return out

        AttentionInterface.register("sdpa", sdpa_with_capture)
        return self

    def __exit__(self, *exc) -> None:
        AttentionInterface.register("sdpa", self.sdpa)

    @torch.no_grad()
    def _unit_attention(self, query, key, attention_mask, scaling: float,
                        causal: bool = True) -> torch.Tensor:
        """Recompute the captured softmax rows in float32 and sum them over each unit: [H, P, m]."""
        assert query.shape[0] == 1, "batch size 1 only"
        rows = torch.tensor(self.positions, device=query.device)
        q = query[0][:, rows].float()  # [H, P, d]
        # Grouped key/value heads: each key head serves several query heads, as in the layer.
        group_size = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(group_size, dim=1)[0].float()  # [H, T, d]
        logits = torch.einsum("hpd,htd->hpt", q, k) * scaling
        # Without a mask, a non-causal layer (jeff.py) lets every query see every key.
        if attention_mask is None and causal:
            # SDPA's causal path: a query sees the keys up to its own position.
            later = torch.arange(k.shape[1], device=q.device)[None, :] > rows[:, None]
            logits = logits.masked_fill(later[None], float("-inf"))
        elif attention_mask is not None:
            assert attention_mask.dim() == 4, tuple(attention_mask.shape)
            assert attention_mask.shape[:2] == (1, 1), tuple(attention_mask.shape)
            mask = attention_mask[0, 0, rows]  # [P, T]
            # A boolean mask is True where a query may attend; any other mask is added.
            if mask.dtype == torch.bool:
                logits = logits.masked_fill(~mask[None], float("-inf"))
            else:
                logits = logits + mask[None].float()
        return logits.softmax(-1) @ self.onehot

    def result(self) -> torch.Tensor:
        """Return A for the captured positions: float32 [P, m, H]."""
        missing = [i for i in self.layers if i not in self.blocks]
        if missing:
            raise RuntimeError(f"no SDPA call seen for layers {missing}; load the model with "
                               "attn_implementation='sdpa'")
        per_layer = torch.cat([self.blocks[i] for i in self.layers])  # [H, P, m]
        return per_layer.permute(1, 2, 0).contiguous()  # [P, m, H]
