"""One question end to end on a tiny random model.

The decision, the unit scores and leave-one-out are checked against direct computations from the
model's eager attention weights and logits.
"""
import numpy as np
import torch

import tiny
from jevidence import model as decision_model
from jevidence.model import DecisionModel
from jevidence.pipeline import Jevidence
from jevidence.prompt import Option, context_without, encode, render
from jevidence.probe import Probe, linear_scores

QUESTION = "Is the sky blue?"
OPTIONS = [Option("true", "Yes."), Option("false", "No.")]
CONTEXT = "The sky is blue. Grass is green.\nWater is wet."


def tiny_jevidence() -> Jevidence:
    theta = np.random.default_rng(0).standard_normal(16).astype(np.float32)
    probe = Probe("tiny", "none/tiny", "0" * 40, (1, 3), 8, 2, theta)
    return Jevidence(probe, DecisionModel(tiny.model(), tiny.tokenizer()))


def option_probs_from_logits(jev: Jevidence, prompt: str) -> np.ndarray:
    tokenizer, model = jev.decision_model.tokenizer, jev.decision_model.model
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, -1].double()
    # One form per letter in this tokenizer.
    letters = [tokenizer.convert_tokens_to_ids(c) for c in "AB"]
    return torch.softmax(logits[letters], 0).numpy()


def test_one_question_end_to_end():
    jev = tiny_jevidence()
    tokenizer, model = jev.decision_model.tokenizer, jev.decision_model.model
    # Plain pairs work as options.
    result = jev(QUESTION, [("true", "Yes."), ("false", "No.")], CONTEXT)
    assert result.units == ["The sky is blue. ", "Grass is green.\n", "Water is wet."]
    assert result.decision in ("true", "false") and abs(result.probs.sum() - 1) < 1e-12
    want_probs = option_probs_from_logits(jev, render(tokenizer, QUESTION, OPTIONS, CONTEXT))
    np.testing.assert_allclose(result.probs, want_probs, atol=1e-5)
    enc = encode(tokenizer, QUESTION, OPTIONS, result.units)
    eager = tiny.eager_attention(model, enc.ids)
    onehot = torch.zeros(len(enc.ids), 3)
    onehot[np.nonzero(enc.token_unit >= 0)[0], enc.token_unit[enc.token_unit >= 0]] = 1
    last = len(enc.ids) - 1
    positions = [last - d for d in range(4)]
    a = torch.cat([eager[l][:, positions] @ onehot for l in (1, 3)]).permute(1, 2, 0)
    np.testing.assert_allclose(result.scores, linear_scores(a, 2, jev.probe.theta),
                               rtol=1e-4, atol=1e-6)
    assert result.top(1) == [int(np.argmax(result.scores))]


def test_an_option_description_changes_the_prompt_not_the_keys():
    jev = tiny_jevidence()
    described = [Option("true", "Yes.", "Yes, it is."), Option("false", "No.", "No, it is not.")]
    result = jev(QUESTION, described, CONTEXT)
    assert result.decision in ("true", "false")
    prompt = render(jev.decision_model.tokenizer, QUESTION, described, CONTEXT)
    assert '"description": "Yes, it is."' in prompt and "true: Yes." not in prompt
    want_probs = option_probs_from_logits(jev, prompt)
    np.testing.assert_allclose(result.probs, want_probs, atol=1e-5)


def test_leave_one_out_drops():
    jev = tiny_jevidence()
    units = ["The sky is blue. ", "Grass is green.\n", "Water is wet."]
    tokenizer = jev.decision_model.tokenizer
    probs = jev(QUESTION, OPTIONS, units=units).probs
    drops = jev.decision_model.leave_one_out(QUESTION, OPTIONS, units, probs)
    full = option_probs_from_logits(jev, render(tokenizer, QUESTION, OPTIONS, "".join(units)))
    a = int(np.argmax(full))
    want = []
    for j in range(3):
        prompt = render(tokenizer, QUESTION, OPTIONS, context_without(units, j))
        want.append(full[a] - option_probs_from_logits(jev, prompt)[a])
    np.testing.assert_allclose(drops, want, atol=1e-5)


def test_load_from_a_local_copy(tmp_path):
    tiny.model().save_pretrained(tmp_path)
    tiny.tokenizer().save_pretrained(tmp_path)
    model, tokenizer = decision_model.load("none/tiny", "0" * 40, device="cpu", path=str(tmp_path))
    assert model.dtype == torch.bfloat16 and model.config._attn_implementation == "sdpa"
    chat = [{"role": "user", "content": "x"}]
    assert tokenizer.apply_chat_template(chat, tokenize=False) == "<|user|>x\n"
