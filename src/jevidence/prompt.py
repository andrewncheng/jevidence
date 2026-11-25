"""The model input and the tokens of each unit (paper, Appendix A.5 "What the model receives").

The input is two chat messages: a fixed instruction, and a user message holding one JSON object with
the context (under "evidence"), the question (under "criterion") and the lettered options. The
model's own chat template renders them, with the generation prompt and with thinking disabled. The
readout position T is the last token of the rendered prompt.

tok(u_j), the tokens of unit j (Eq. 2), are the tokens whose characters overlap most with the
characters that deleting unit j removes from the prompt (see `deletion_spans`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# The model reads this message, the JSON keys in `messages` and EMPTY_CONTEXT. The probes were
# fitted with exactly these strings.
SYSTEM = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed "
          "option. Respond with only its uppercase letter, with no explanation or reasoning.")
# 16 option letters: the width of the decision head of the paper's four Jeff 1.1 System One models.
# Kept so that prompts match the fitted probes.
LETTERS = "ABCDEFGHIJKLMNOP"
EMPTY_CONTEXT = "(no evidence)"  # what the model reads when every unit is deleted


class Option(NamedTuple):
    key: str    # e.g. "true", "supports", "value_2"
    text: str   # what the option means; the model reads "<key>: <text>"
    # Optional: the exact string the model reads instead of "<key>: <text>". The training questions
    # use it where the research prompt showed an option in another form.
    description: str | None = None


def as_option(option) -> Option:
    """Turn an Option, a (key, text) pair or a {"key", "text"} dict (data files; it may also have
    a "description") into an Option."""
    if isinstance(option, Option):
        return option
    if isinstance(option, dict) and {"key", "text"} <= option.keys():
        return Option(option["key"], option["text"], option.get("description"))
    if isinstance(option, (tuple, list)) and len(option) == 2:
        return Option(*option)
    raise TypeError(f"an option is an Option, a (key, text) pair or a {{'key', 'text'}} dict, "
                    f"not {option!r}")


@dataclass(frozen=True)
class Encoded:
    ids: list[int]           # prompt token ids; T is the last position
    token_unit: np.ndarray   # unit index of every token, -1 for tokens outside the context
    n_units: int


def messages(question: str, options: list[Option], context: str) -> list[dict]:
    """Build the two chat messages: the fixed instruction and the JSON object."""
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError(f"need 2 to {len(LETTERS)} options, got {len(options)}")
    lettered = []
    for i, option in enumerate(map(as_option, options)):
        # "<key>: <text>", unless the option gives its own description.
        shown = option.description
        if shown is None:
            shown = f"{option.key}: {option.text}"
        lettered.append({"letter": LETTERS[i], "description": shown})
    payload = {"evidence": context, "criterion": question, "options": lettered}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def render(tokenizer, question: str, options: list[Option], context: str) -> str:
    """Render the prompt text with the model's own chat template."""
    return tokenizer.apply_chat_template(messages(question, options, context), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def context_without(units: list[str], drop: int) -> str:
    """Return the context without unit `drop` (Eq. 1); EMPTY_CONTEXT if only whitespace is left."""
    rest = "".join(u for i, u in enumerate(units) if i != drop)
    return rest if rest.strip() else EMPTY_CONTEXT


def encode(tokenizer, question: str, options: list[Option], units: list[str]) -> Encoded:
    """Tokenize the prompt and find the unit of each token."""
    prompt = render(tokenizer, question, options, "".join(units))
    tokens = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    spans = deletion_spans(prompt, units)
    token_unit = token_units(np.asarray(tokens["offset_mapping"]), spans)
    return Encoded(list(tokens["input_ids"]), token_unit, len(units))


def deletion_spans(prompt: str, units: list[str]) -> np.ndarray:
    """Find, for each unit, the characters of the prompt that deleting the unit removes.

    Returns int64 [units, 2]: one character span [start, end) of `prompt` per unit.

    Unit j fills the span [a, b) of the prompt P, and deleting it gives P[:a] + P[b:]. Its span is
    placed where the full and the shortened prompt stop agreeing, after their longest common prefix.
    If the unit starts with the same characters as the text after it, the two prompts agree on those
    characters too, so the span is [a, b) shifted right by their number. Often that is a few
    characters, such as "The " or "| ", so a unit's first word can count for the unit before it.

    A unit whose whole text also begins the unit before it (two identical signature lines in a row,
    say) lies inside that earlier unit's shifted span. Ties go to the earlier unit, so the later
    unit gets no tokens and scores 0 (25 of the 120,730 evaluation units with the Qwen tokenizer).
    The released probes were fitted and evaluated with this map; keep it (AGENTS.md, "Tokens of a
    unit").
    """
    context = "".join(units)
    head = '"evidence": ' + json.dumps(context, ensure_ascii=False)
    start = prompt.find(head)
    if start < 0 or prompt.find(head, start + 1) >= 0:
        raise ValueError("the context must occur exactly once in the prompt")
    # a: where the current unit starts in the prompt, first just after the context's opening quote.
    a = start + len('"evidence": "')
    spans = []
    for unit in units:
        # JSON escapes character by character, so the unit's escaped length (minus the two quotes
        # that json.dumps adds) says where it ends in the prompt.
        b = a + len(json.dumps(unit, ensure_ascii=False)) - 2
        shift = _common_prefix(prompt, a, b)
        spans.append((a + shift, b + shift))
        a = b
    return np.asarray(spans, dtype=np.int64).reshape(-1, 2)


def token_units(offsets: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Assign each token to the unit whose span it overlaps most.

    `offsets` are the tokens' character spans in the prompt, `spans` the units' spans. A tie goes to
    the first of the units; a token that overlaps no unit gets -1.
    """
    offsets = offsets.reshape(-1, 2)
    if len(spans) == 0:
        return np.full(len(offsets), -1)
    # overlap[t, j]: the characters that token t shares with unit j (<= 0 if they do not meet).
    ends = np.minimum(offsets[:, None, 1], spans[None, :, 1])
    starts = np.maximum(offsets[:, None, 0], spans[None, :, 0])
    overlap = ends - starts
    return np.where(overlap.max(1) > 0, overlap.argmax(1), -1)


def _common_prefix(text: str, a: int, b: int) -> int:
    """Return the length of the longest common prefix of text[a:] and text[b:]."""
    n = 0
    while b + n < len(text) and text[a + n] == text[b + n]:
        n += 1
    return n
