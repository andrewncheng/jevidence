import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import tiny
from jevidence import data
from jevidence.prompt import Option, deletion_spans, document_without, encode, messages, render, token_units

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("JEVIDENCE_DATA", ROOT / "data"))
OPTIONS = [Option("true", "The passage says so."), Option("false", "It does not.")]


def test_messages_match_the_paper_format():
    system, user = messages("Is it red?", OPTIONS, "The car is red.\n")
    assert system == {"role": "system", "content": "Apply the supplied criterion to the supplied evidence. Choose "
                      "exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning."}
    assert user["content"] == ('{"evidence": "The car is red.\\n", "criterion": "Is it red?", "options": ['
                               '{"letter": "A", "description": "true: The passage says so."}, '
                               '{"letter": "B", "description": "false: It does not."}]}')


def test_options_as_dicts_pairs_or_options_give_the_same_prompt():
    tok = tiny.tokenizer()
    as_dicts = [{"key": o.key, "text": o.text} for o in OPTIONS]                 # the data-file format
    as_pairs = [(o.key, o.text) for o in OPTIONS]
    assert render(tok, "Q?", as_dicts, "Doc.") == render(tok, "Q?", as_pairs, "Doc.") == render(tok, "Q?", OPTIONS, "Doc.")
    with pytest.raises(TypeError):
        render(tok, "Q?", ["true: yes", "false: no"], "Doc.")
    with pytest.raises(TypeError):
        render(tok, "Q?", [{"key": "true"}, {"key": "false"}], "Doc.")


def test_deleting_every_unit_leaves_the_empty_marker():
    assert document_without(["Only unit."], 0) == "(no evidence)"
    assert document_without(["A b. ", "C d."], 0) == "C d."


def test_deletion_spans_shift_by_the_prefix_shared_with_the_next_unit():
    units = ["The cat sat. ", "The dog ran. ", "A bird sang."]
    prompt = render(tiny.tokenizer(), "Q?", OPTIONS, "".join(units))
    a = prompt.index("The cat")
    spans = deletion_spans(prompt, units).tolist()
    assert spans[0] == [a + 4, a + 4 + len(units[0])]             # shares "The " with the next unit
    assert spans[1] == [a + len(units[0]), a + len(units[0]) + len(units[1])]
    for (start, end), unit in zip(spans, units):                   # deleting the span gives the deleted document
        j = units.index(unit)
        shorter = render(tiny.tokenizer(), "Q?", OPTIONS, document_without(units, j))
        assert prompt[:start] + prompt[end:] == shorter


def test_a_unit_that_begins_the_unit_before_it_gets_no_tokens():
    """Pinned behaviour of the deletion-span map (as in the reference runs): the earlier copy's shifted span covers
    the later one and ties go to the earlier unit, so the later unit gets no tokens (its features, and score, are 0)."""
    tok = tiny.tokenizer()
    units = ["Intro line. ", "Signature ____\n", "Signature ____"]
    enc = encode(tok, "Q?", OPTIONS, units)
    counts = np.bincount(enc.token_unit[enc.token_unit >= 0], minlength=3)
    assert counts[1] > 0 and counts[2] == 0


def test_tokens_go_to_the_unit_they_overlap_most():
    offsets = np.array([[0, 2], [2, 5], [5, 9], [9, 12], [12, 14]])
    spans = np.array([[2, 6], [6, 12]])
    assert token_units(offsets, spans).tolist() == [-1, 0, 1, 1, -1]
    assert token_units(np.array([[4, 8]]), spans).tolist() == [0]        # a tie goes to the first unit


def test_encode_maps_document_tokens_to_units():
    tok = tiny.tokenizer()
    units = ["Red car. ", "Blue sky."]
    enc = encode(tok, "Q?", OPTIONS, units)
    text = "".join(tok.convert_ids_to_tokens(enc.ids[i]) for i in np.nonzero(enc.token_unit == 0)[0])
    assert text == "Red car. " and enc.n_units == 2
    assert enc.ids == tok.encode(render(tok, "Q?", OPTIONS, "".join(units)), add_special_tokens=False)


def _fixture():
    path = ROOT / "tests" / "fixtures" / "inputs.json"
    return json.loads(path.read_text()) if path.exists() else {"models": {}, "questions": {}}


@pytest.mark.skipif(not (DATA / "multirc.jsonl").exists(), reason="evaluation data not downloaded")
@pytest.mark.parametrize("model", sorted(_fixture()["models"]))
def test_inputs_equal_the_reference_runs(model):
    """Token ids and token -> unit maps of the reference runs (stored as sha256), with the model's own tokenizer."""
    transformers = pytest.importorskip("transformers")
    spec = _fixture()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(spec["models"][model]["hf_id"],
                                                         revision=spec["models"][model]["revision"],
                                                         local_files_only=not os.environ.get("JEVIDENCE_DOWNLOAD"))
    except OSError:
        pytest.skip(f"tokenizer of {model} not cached (set JEVIDENCE_DOWNLOAD=1 to fetch it)")
    questions = {q.id: q for name in data.DATASETS for q in data.load(name, DATA)}
    for ref in spec["questions"][model]:
        q = questions[ref["id"]]
        enc = encode(tok, q.question, list(q.options), list(q.units))
        digest = lambda a: hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()  # noqa: E731
        assert digest(enc.ids) == ref["ids_sha256"], ref["id"]
        assert digest(enc.token_unit) == ref["token_unit_sha256"], ref["id"]
