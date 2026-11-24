import json
import os
from pathlib import Path

import pytest

from jevidence import data
from jevidence.metrics import marked_units

DATA = Path(os.environ.get("JEVIDENCE_DATA", Path(__file__).resolve().parents[1] / "data"))


def test_a_modified_file_fails_verification(tmp_path):
    options = [{"key": "a", "text": "A."}, {"key": "b", "text": "B."}]
    row = {"id": "x", "question": "Q?", "options": options, "units": ["One. ", "Two."]}
    (tmp_path / "multirc.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="sha256"):
        data.load("multirc", tmp_path)
    # Reading without a checksum.
    q = data.read(tmp_path / "multirc.jsonl")[0]
    assert q.context == "One. Two." and q.evidence == () and q.document_id == "x"


@pytest.mark.skipif(not (DATA / "multirc.jsonl").exists(), reason="evaluation data not downloaded")
def test_released_sets():
    total = 0
    for name in data.DATASETS:
        questions = data.load(name, DATA)
        assert len(questions) == data.QUESTIONS[name]
        total += len(questions)
        for q in questions:
            assert q.evidence and q.answer in [o.key for o in q.options] and 2 <= len(q.units) <= 64
            ends = [len("".join(q.units[:i + 1])) for i in range(len(q.units))]
            spans = list(zip([0] + ends[:-1], ends))
            # The overlap rule.
            assert marked_units(spans, q.evidence_spans) == list(q.evidence), q.id
    assert total == 3279


@pytest.mark.skipif(not (DATA / "fallback" / "multirc.jsonl").exists(),
                    reason="fallback files not downloaded")
def test_fallback_form_reassembles_the_released_files(tmp_path):
    """Text-free fallback rows + fetched texts (and rows carrying their text inline, as a partly
    licensed set would) give back the full files byte for byte, i.e. with the released checksum."""
    (tmp_path / "texts").mkdir()
    (tmp_path / "fallback").mkdir()
    for name in data.DATASETS:
        full_lines = (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in full_lines]
        fallback_lines = (DATA / "fallback" / f"{name}.jsonl").read_text("utf-8").splitlines()
        fallback = [json.loads(line) for line in fallback_lines]
        texts = [{"id": r["id"], "question": r["question"], "document": "".join(r["units"])}
                 for r in rows]
        # Every other row carries its text inline.
        for row, text in list(zip(fallback, texts))[::2]:
            row.update(question=text["question"], document=text["document"])
        (tmp_path / "texts" / f"{name}.jsonl").write_text(
            "".join(json.dumps(t) + "\n" for t in texts[1::2]))
        (tmp_path / "fallback" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in fallback))
        # Assembles, then verifies.
        assert len(data.load(name, tmp_path)) == data.QUESTIONS[name]
    (tmp_path / "conditionalqa.jsonl").unlink()
    texts[1]["document"] += " "
    (tmp_path / "texts" / "conditionalqa.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in texts[1::2]))
    with pytest.raises(ValueError, match="differs"):
        data.load("conditionalqa", tmp_path)


def test_missing_text_points_to_the_data_readme(tmp_path):
    (tmp_path / "fallback").mkdir()
    (tmp_path / "fallback" / "scifact.jsonl").write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(FileNotFoundError,
                       match="no fetch script exists for scifact.*data/README.md"):
        data.load("scifact", tmp_path)


def test_command_line_help(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["python -m jevidence.data", "--help"])
    with pytest.raises(SystemExit) as stop:
        data.main()
    assert stop.value.code == 0 and "--download" in capsys.readouterr().out


def test_a_failed_download_prints_one_line(capsys, monkeypatch, tmp_path):
    def no_access(*args, **kwargs):
        raise OSError("401 Client Error\nRepository Not Found")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_access)
    monkeypatch.setattr("sys.argv", ["python -m jevidence.data", str(tmp_path), "--download"])
    assert data.main() == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "download failed: 401 Client Error" in err
    assert "hf auth login" in err and "Traceback" not in err
