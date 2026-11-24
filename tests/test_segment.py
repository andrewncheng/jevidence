import json
import os
from pathlib import Path

import pytest

from jevidence.data import DATASETS
from jevidence.segment import segment, unit_spans

DATA = Path(os.environ.get("JEVIDENCE_DATA", Path(__file__).resolve().parents[1] / "data"))


def test_units_tile_the_document():
    doc = "First sentence here. Second one follows!\nA new line.\n\n- item one\n- item two\n"
    units = segment(doc)
    assert "".join(units) == doc
    spans = unit_spans(doc)
    assert spans[0][0] == 0 and spans[-1][1] == len(doc)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_sentence_ends_and_their_exceptions():
    assert segment("It rained. Then it stopped.") == ["It rained. ", "Then it stopped."]
    assert segment("Ask Dr. Smith today. He knows.") == ["Ask Dr. Smith today. ", "He knows."]
    assert segment("Written by J. Smith in 2001. Fine.") == ["Written by J. Smith in 2001. ", "Fine."]
    assert segment("See e.g. Table 2 here. Done.") == ["See e.g. Table 2 here. ", "Done."]
    assert segment("Growth was 5. 3 units failed.") == ["Growth was 5. ", "3 units failed."]
    assert segment("no capital after. this stays") == ["no capital after. this stays"]


def test_line_breaks():
    long = "This line is long enough to be a wrapped line of running prose that"
    assert segment(long + "\ncontinues here.") == [long + "\ncontinues here."]          # wrapped prose
    assert segment("Short title\nBody text starts Here.") == ["Short title\n", "Body text starts Here."]
    assert segment(long + "\n- a list item") == [long + "\n", "- a list item"]           # record start
    assert segment(long + ":\nNext part") == [long + ":\n", "Next part"]                  # previous line ended
    assert segment(long + "\n\nNew paragraph") == [long + "\n\n", "New paragraph"]        # blank line


def test_pieces_without_words_join_the_next_unit():
    assert segment("Title\n---\nBody line.") == ["Title\n", "---\nBody line."]
    assert segment("Body line.\n***") == ["Body line.\n***"]


def test_more_than_64_units_merge_the_shortest_neighbours():
    doc = "".join(f"Line {i}.\n" for i in range(70))
    units = segment(doc)
    assert len(units) == 64 and "".join(units) == doc
    assert units[0] == "Line 0.\nLine 1.\n"                    # the first shortest pair is merged first
    assert segment(doc, max_units=1000) == [f"Line {i}.\n" for i in range(70)]


@pytest.mark.skipif(not (DATA / "multirc.jsonl").exists(), reason="evaluation data not downloaded")
def test_reproduces_the_released_units():
    for name in DATASETS:
        for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert segment("".join(row["units"])) == row["units"], row["id"]
