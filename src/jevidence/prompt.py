"""The model input (paper, Appendix A.5 "What the model receives") and the tokens of each unit.

The input is two chat messages: a fixed instruction and a user message holding one JSON object with the document
("evidence"), the question ("criterion") and the lettered options. The model's own chat template renders them, with
the generation prompt and with thinking disabled. The readout position T is the last token of the rendered prompt.

tok(u_j), the tokens of unit j (Eq. 2), are the tokens whose characters overlap most with the characters that
deleting unit j removes from the prompt (see `deletion_spans`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

SYSTEM = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")
LETTERS = "ABCDEFGHIJKLMNOP"                       # 16 option letters: the width of the decision head of the paper's four
                                                  # post-trained models (Jeff-1.1); kept so prompts match the fitted probes
EMPTY_DOCUMENT = "(no evidence)"                  # what the model reads when every unit is deleted


class Option(NamedTuple):
    key: str                                       # e.g. "true", "supports", "value_2"
    text: str                                      # what the option means; the model reads "<key>: <text>"


def as_option(option) -> Option:
    """An Option from an Option, a (key, text) pair, or a {"key": ..., "text": ...} dict (the data-file format)."""
    if isinstance(option, dict) and {"key", "text"} <= option.keys():
        return Option(option["key"], option["text"])
    if isinstance(option, (tuple, list)) and len(option) == 2:
        return Option(*option)
    raise TypeError(f"an option is an Option, a (key, text) pair or a {{'key', 'text'}} dict, not {option!r}")


@dataclass(frozen=True)
class Encoded:
    ids: list[int]                                 # prompt token ids; T is the last position
    token_unit: np.ndarray                         # unit index of every token, -1 for tokens outside the document
    n_units: int


def messages(question: str, options: list[Option], document: str) -> list[dict]:
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError(f"need 2 to {len(LETTERS)} options, got {len(options)}")
    payload = {"evidence": document, "criterion": question,
               "options": [{"letter": LETTERS[i], "description": f"{key}: {text}"}
                           for i, (key, text) in enumerate(map(as_option, options))]}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def render(tokenizer, question: str, options: list[Option], document: str) -> str:
    return tokenizer.apply_chat_template(messages(question, options, document), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def document_without(units: list[str], drop: int) -> str:
    """The document with one unit deleted (leave-one-out, Eq. 1)."""
    rest = "".join(u for i, u in enumerate(units) if i != drop)
    return rest if rest.strip() else EMPTY_DOCUMENT


def encode(tokenizer, question: str, options: list[Option], units: list[str]) -> Encoded:
    """Token ids of the prompt and the unit of each token."""
    prompt = render(tokenizer, question, options, "".join(units))
    tokens = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    spans = deletion_spans(prompt, units)
    return Encoded(list(tokens["input_ids"]), token_units(np.asarray(tokens["offset_mapping"]), spans), len(units))


def deletion_spans(prompt: str, units: list[str]) -> np.ndarray:
    """For each unit, the characters of the prompt that deleting it removes. Deleting unit j turns the prompt P into
    P[:a] + P[b:], where [a, b) is the unit's own span; the removed block is placed where the full and the shortened
    prompt stop agreeing, i.e. after their longest common prefix. That is [a, b) shifted right by the number of leading
    characters the unit shares with the text after it (often a few, e.g. "The " or "| "), so a unit's first word can
    count for the unit before it. A unit whose whole text begins the unit before it (e.g. two identical signature lines
    in a row) is covered by that unit's shifted span; ties go to the earlier unit, so it gets no tokens and scores 0
    (25 of the 120,730 evaluation units with the Qwen tokenizer). The released probes were fitted and evaluated with
    this map; keep it."""
    document = "".join(units)
    head = '"evidence": ' + json.dumps(document, ensure_ascii=False)
    start = prompt.find(head)
    if start < 0 or prompt.find(head, start + 1) >= 0:
        raise ValueError("the document must occur exactly once in the prompt")
    a = start + len('"evidence": "')
    spans = []
    for unit in units:
        b = a + len(json.dumps(unit, ensure_ascii=False)) - 2       # JSON escaping is per character
        shift = _common_prefix(prompt, a, b)
        spans.append((a + shift, b + shift))
        a = b
    return np.asarray(spans, dtype=np.int64).reshape(-1, 2)


def token_units(offsets: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Each token goes to the unit whose span it overlaps most (the first one on ties); -1 if it overlaps none."""
    offsets = offsets.reshape(-1, 2)
    if len(spans) == 0:
        return np.full(len(offsets), -1)
    overlap = (np.minimum(offsets[:, None, 1], spans[None, :, 1]) - np.maximum(offsets[:, None, 0], spans[None, :, 0]))
    return np.where(overlap.max(1) > 0, overlap.argmax(1), -1)


def _common_prefix(text: str, a: int, b: int) -> int:
    """Length of the longest common prefix of text[a:] and text[b:]."""
    n = 0
    while b + n < len(text) and text[a + n] == text[b + n]:
        n += 1
    return n
