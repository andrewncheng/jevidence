"""Document -> units (paper, Appendix A.6 "Document segmentation").

A unit is a sentence, a line, a table row or a heading. The rule reads only the document text, never the question,
the options or the evidence marks, so every model and every attribution method ranks the same units.

1. Line breaks. A run of line breaks starts a new unit when the next line looks like a new record (list marker,
   digit, "[", or a short "Key: " prefix), when the previous line ends a sentence (. ! ? : ;), when the run holds a
   blank line, or when the previous line is shorter than 40 characters. A line break followed by a lower-case
   letter after an unterminated line is wrapped prose and never splits.
2. Sentence ends. Within a line, a unit ends after . ! or ? (and closing quotes or brackets) followed by spaces and a
   capital letter or a digit, except after a listed abbreviation or a single capital letter (an initial).
3. A piece without any word character joins the next unit (the last one joins the previous unit).
4. At most 64 units: while there are more, the two neighbouring units with the shortest combined length are merged.

Units keep their trailing whitespace, so they tile the document: "".join(units) == document, and deleting one unit
leaves clean text.
"""
from __future__ import annotations

import re

MAX_UNITS = 64
ABBREVIATIONS = frozenset(
    "dr mr mrs ms st no vs e.g i.e inc ltd co jr sr etc approx fig u.s pp vol dept est ref corp sec art jan feb mar "
    "apr jun jul aug sep sept oct nov dec mt ft al cf".split())
LINE_BREAKS = re.compile(r"\n[ \t\r\n]*")
RECORD_START = re.compile(r"[ \t]*(?:[-*•#|>\[]|\d|[A-Za-z][\w /()&.-]{0,30}:\s)")
LINE_END = re.compile(r"[.!?:;][\"'”’)\]]*[ \t\r]*$")
SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*[ \t]+(?=[\"'“‘(\[]?[A-Z0-9])")
LAST_WORD = re.compile(r"(\S+)$")
WORD_CHAR = re.compile(r"\w")


def segment(document: str, max_units: int = MAX_UNITS) -> list[str]:
    """The units of `document`, in document order."""
    return [document[a:b] for a, b in unit_spans(document, max_units)]


def unit_spans(document: str, max_units: int = MAX_UNITS) -> list[tuple[int, int]]:
    """Character spans [start, end) of the units; they cover the document without gaps."""
    cuts = _line_cuts(document) | _sentence_cuts(document)
    edges = [0, *sorted(c for c in cuts if 0 < c < len(document)), len(document)]
    pieces = [(a, b) for a, b in zip(edges, edges[1:]) if b > a]
    return _merge_shortest(_join_wordless(document, pieces), max_units)


def _line_cuts(text: str) -> set[int]:
    cuts = set()
    for m in LINE_BREAKS.finditer(text):
        start = m.end()
        if start >= len(text):
            continue
        previous_line = text[:m.start()].rsplit("\n", 1)[-1]
        following = text[start:start + 40]
        if RECORD_START.match(following) or LINE_END.search(previous_line):
            cuts.add(start)
        elif re.match(r"[a-z]", following):
            continue                                            # wrapped prose
        elif m.group().count("\n") >= 2 or len(previous_line.strip()) < 40:
            cuts.add(start)
    return cuts


def _sentence_cuts(text: str) -> set[int]:
    cuts = set()
    for m in SENTENCE_END.finditer(text):
        word = LAST_WORD.search(text[:m.start()])
        word = word.group(1) if word else ""
        is_abbreviation = word.lower().rstrip(".") in ABBREVIATIONS or (len(word) == 1 and word.isupper())
        if text[m.start()] == "." and is_abbreviation:
            continue
        cuts.add(m.end())
    return cuts


def _join_wordless(text: str, pieces: list[tuple[int, int]]) -> list[list[int]]:
    """Pieces without a word character join the next piece; a trailing one joins the previous piece."""
    units, carry = [], None
    for a, b in pieces:
        a = a if carry is None else carry
        carry = None
        if WORD_CHAR.search(text[a:b]) is None:
            carry = a
            continue
        units.append([a, b])
    if carry is not None:
        if units:
            units[-1][1] = len(text)
        else:
            units.append([carry, len(text)])
    return units


def _merge_shortest(units: list[list[int]], max_units: int) -> list[tuple[int, int]]:
    while len(units) > max_units:
        i = min(range(len(units) - 1), key=lambda j: units[j + 1][1] - units[j][0])
        units[i:i + 2] = [[units[i][0], units[i + 1][1]]]
    return [(a, b) for a, b in units]
