"""A tiny random decision model and a character-level tokenizer with a chat template.

Both are built offline on the CPU. The model is a 4-layer Qwen 3.5 text model with two
linear-attention and two full-attention layers (the layout of the covered Qwen models, scaled
down), in float32 so that its eager attention weights are an exact reference.
"""
from __future__ import annotations

import string

import torch
import transformers
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")
SPECIAL = ["<unk>", "<|system|>", "<|user|>", "<|assistant|>"]


def tokenizer() -> transformers.PreTrainedTokenizerFast:
    vocab = {t: i for i, t in enumerate(SPECIAL + sorted(set(string.printable)))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    # One token per character.
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("[\\s\\S]"), behavior="isolated")
    out = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                               chat_template=TEMPLATE)
    out.add_special_tokens({"additional_special_tokens": SPECIAL[1:]})
    return out


def model(attn_implementation: str = "sdpa", seed: int = 0):
    config = transformers.Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_value_heads=4,
        linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"] * 2)
    torch.manual_seed(seed)
    return transformers.Qwen3_5ForCausalLM._from_config(
        config, attn_implementation=attn_implementation).eval()


def eager_attention(tiny_model, ids: list[int]) -> dict[int, torch.Tensor]:
    """Reference attention weights [heads, T, T] of every full-attention layer, run eagerly."""
    reference = model("eager")
    reference.load_state_dict(tiny_model.state_dict())
    with torch.no_grad():
        out = reference(torch.tensor([ids]), output_attentions=True)
    full = [i for i, kind in enumerate(reference.config.layer_types) if kind == "full_attention"]
    return {layer: a[0] for layer, a in zip(full, out.attentions)}
