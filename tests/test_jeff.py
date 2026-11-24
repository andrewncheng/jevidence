"""The Jeff 1.1 path (jeff.py) on hand-made heads and the tiny random model; no download.

The decision head is checked against a hand-computed case, the bidirectional attention against the
eager attention weights of the same model without masks, and the base-LLM path against what it was.
"""
import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import tiny
from jevidence import jeff
from jevidence.attention import UnitAttention
from jevidence.model import DecisionModel, OptionReadout
from jevidence.pipeline import Jevidence
from jevidence.probe import Probe, linear_scores
from jevidence.prompt import Option, encode

QUESTION = "Is the sky blue?"
OPTIONS = [Option("true", "Yes."), Option("false", "No.")]
UNITS = ["The sky is blue. ", "Grass is green.\n", "Water is wet."]


def head_tensors(d: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random tensors in the layout of head.safetensors (16 slots and the abstain unit)."""
    g = torch.Generator().manual_seed(seed)
    return {"base_rows": torch.randn(16, d, generator=g), "mu": torch.randn(d, generator=g),
            "sigma": torch.rand(d, generator=g) + 0.5,
            "delta.weight": torch.randn(16, d, generator=g),
            "delta.bias": torch.randn(16, generator=g),
            "abstain_net.weight": torch.randn(1, d), "abstain_net.bias": torch.zeros(1)}


def write_jeff_files(folder, d: int, bidirectional, softcap=None, kind="residual"):
    head_config = {"d_model": d, "k_slots": 16, "abstain": True, "kind": kind, "extra_dim": 0,
                   "extra_layers": [], "logit_stats": False, "t_min": 0.05}
    if softcap:
        head_config["softcap"] = softcap
    (folder / "head_config.json").write_text(json.dumps(head_config))
    (folder / "jeff_config.json").write_text(json.dumps(
        {"bidirectional": bidirectional, "prompt_version": "direct-options-v1"}))
    save_file(head_tensors(d), str(folder / "head.safetensors"))
    return folder


def test_the_head_forward_on_a_hand_computed_case():
    # h = (1, 2); slots 0-2 read rows (1, 0), (0, 1), (1, 1); u = (h - mu) / sigma = (0, 0.5).
    t = {"base_rows": torch.zeros(16, 2), "mu": torch.tensor([1.0, 0.0]),
         "sigma": torch.tensor([2.0, 4.0]), "delta.weight": torch.zeros(16, 2),
         "delta.bias": torch.zeros(16)}
    t["base_rows"][:3] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    t["delta.weight"][:3] = torch.tensor([[0.0, 2.0], [4.0, 0.0], [0.0, -2.0]])
    t["delta.bias"][:3] = torch.tensor([0.5, 0.0, 0.25])
    h = torch.tensor([1.0, 2.0])
    # Without soft-capping: z = (1 + 1 + 0.5, 2 + 0 + 0, 3 - 1 + 0.25).
    z = np.array([2.5, 2.0, 2.25])
    for k in (2, 3):
        want = np.exp(z[:k]) / np.exp(z[:k]).sum()
        np.testing.assert_allclose(jeff.DecisionHead(t)(h, k), want, rtol=1e-6)
    # With soft-capping c = 2, the letter term W0 h = (1, 2, 3) becomes 2 tanh(W0 h / 2).
    z = np.array([2 * math.tanh(0.5) + 1.5, 2 * math.tanh(1.0), 2 * math.tanh(1.5) - 0.75])
    p = jeff.DecisionHead(t, softcap=2.0)(h, 3)
    np.testing.assert_allclose(p, np.exp(z) / np.exp(z).sum(), rtol=1e-6)
    assert p.dtype == np.float64 and abs(p.sum() - 1) < 1e-12
    # The unused slots do not enter p(option).
    t["base_rows"][3:] = 100.0
    t["delta.bias"][3:] = 100.0
    np.testing.assert_array_equal(jeff.DecisionHead(t, softcap=2.0)(h, 3), p)


def test_head_files_are_found_and_loaded(tmp_path):
    assert jeff.folder("none/tiny", "0" * 40, path=str(tmp_path)) is None
    write_jeff_files(tmp_path, 8, None, softcap=30.0)
    assert jeff.folder("none/tiny", "0" * 40, path=str(tmp_path)) == tmp_path
    head = jeff.DecisionHead.load(tmp_path, "cpu")
    torch.testing.assert_close(head.rows, head_tensors(8)["base_rows"], rtol=0, atol=0)
    assert head.softcap == 30.0 and head.rows.dtype == torch.float32
    write_jeff_files(tmp_path, 8, None, kind="linear")
    with pytest.raises(ValueError, match="unsupported decision head"):
        jeff.DecisionHead.load(tmp_path, "cpu")


def test_bidirectional_layers_attend_to_every_token():
    model = tiny.model()
    assert jeff.bidirectional(model, None) is None
    assert [layer.self_attn.is_causal for layer in model.model.layers[1::2]] == [True, True]
    with pytest.raises(ValueError):
        jeff.bidirectional(model, "all")
    masks = jeff.bidirectional(model, "full")
    # Only the full-attention layers (1 and 3) change; linear-attention layers have no self_attn.
    assert [hasattr(layer, "self_attn") for layer in model.model.layers] == [False, True] * 2
    assert [layer.self_attn.is_causal for layer in model.model.layers[1::2]] == [False, False]
    torch.manual_seed(1)
    ids = torch.randint(0, 100, (1, 40))
    # No padding: the full-attention layers get no mask at all, so SDPA reads in both directions.
    assert masks(ids) == {"full_attention": None, "linear_attention": None}
    # The capture equals the eager attention weights of the same model without any mask.
    token_unit = torch.tensor([-1] * 5 + [0] * 10 + [1] * 12 + [2] * 8 + [-1] * 5)
    positions = [39 - d for d in range(4)]
    with torch.no_grad(), UnitAttention([1, 3], positions, token_unit, 3) as capture:
        model.model(input_ids=ids, attention_mask=masks(ids), use_cache=False)
    reference = tiny.model("eager")
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        out = reference(ids, attention_mask={"full_attention": None, "linear_attention": None},
                        output_attentions=True)
    eager = [a[0] for a in out.attentions]
    onehot = torch.nn.functional.one_hot(token_unit.clamp(min=0), 3).float()
    onehot *= (token_unit >= 0)[:, None]
    want = torch.cat([a[:, positions] @ onehot for a in eager]).permute(1, 2, 0)
    torch.testing.assert_close(capture.result(), want, rtol=1e-5, atol=1e-6)
    # Position T-3 attends to the three tokens after it.
    assert all(float(a[:, 36, 37:].sum(-1).min()) > 0 for a in eager)


def test_a_bidirectional_jeff_model_end_to_end(tmp_path):
    model, tokenizer = tiny.model(), tiny.tokenizer()
    write_jeff_files(tmp_path, model.config.hidden_size, "full", softcap=30.0)
    theta = np.random.default_rng(0).standard_normal(16).astype(np.float32)
    probe = Probe("tiny", "none/tiny", "0" * 40, (1, 3), 8, 2, theta)
    jev = Jevidence(probe, DecisionModel(model, tokenizer, tmp_path))
    assert isinstance(jev.decision_model.readout, jeff.DecisionHead)
    result = jev(QUESTION, OPTIONS, units=UNITS)
    # The decision: the head on the final hidden state of the bidirectional pass.
    enc = encode(tokenizer, QUESTION, OPTIONS, UNITS)
    ids = torch.tensor([enc.ids])
    with torch.no_grad():
        hidden = model.model(input_ids=ids, attention_mask=jev.decision_model.masks(ids),
                             use_cache=False).last_hidden_state[0, -1]
    head = jeff.DecisionHead(head_tensors(model.config.hidden_size), 30.0)
    np.testing.assert_array_equal(result.probs, head(hidden, 2))
    # The scores: the probe on the eager attention without masks.
    reference = tiny.model("eager")
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        out = reference(ids, attention_mask={"full_attention": None, "linear_attention": None},
                        output_attentions=True)
    token_unit = torch.as_tensor(enc.token_unit)
    onehot = torch.nn.functional.one_hot(token_unit.clamp(min=0), 3).float()
    onehot *= (token_unit >= 0)[:, None]
    last = len(enc.ids) - 1
    positions = [last - d for d in range(4)]
    a = torch.cat([w[0][:, positions] @ onehot for w in out.attentions]).permute(1, 2, 0)
    np.testing.assert_allclose(result.scores, linear_scores(a, 2, theta), rtol=1e-4, atol=1e-6)


def test_the_base_llm_path_is_unchanged(tmp_path):
    model, tokenizer = tiny.model(), tiny.tokenizer()
    plain = DecisionModel(model, tokenizer)
    assert isinstance(plain.readout, OptionReadout) and plain.masks is None
    assert all(layer.self_attn.is_causal for layer in model.model.layers[1::2])
    # A local copy without jeff_config.json loads as a base LLM.
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    loaded = DecisionModel.load("none/tiny", "0" * 40, device="cpu", path=str(tmp_path))
    assert isinstance(loaded.readout, OptionReadout) and loaded.masks is None
    # Its pass is the model's own causal pass.
    enc = encode(tokenizer, QUESTION, OPTIONS, UNITS)
    with torch.no_grad():
        want = model.model(input_ids=torch.tensor([enc.ids]), use_cache=False).last_hidden_state
    torch.testing.assert_close(plain._final_hidden(enc.ids), want[0, -1], rtol=0, atol=0)


def test_a_jeff_probe_is_refused_on_a_model_without_its_decision_head():
    model, tokenizer = tiny.model(), tiny.tokenizer()
    plain = DecisionModel(model, tokenizer)
    probe = Probe("tiny", "none", "0" * 40, tuple(plain.layers), plain.heads, 3,
                  np.zeros(2 * plain.heads, dtype=np.float32))
    with pytest.raises(RuntimeError, match="decision head"):
        Jevidence(dataclasses.replace(probe, decision_head=True), plain)
