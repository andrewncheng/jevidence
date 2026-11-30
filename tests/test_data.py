import hashlib
import json
import os
from pathlib import Path

import pytest

from jevidence import data
from jevidence.metrics import marked_units
from jevidence.segment import segment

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


def test_read_splits_rows_at_newlines_only(tmp_path):
    # U+2028 and U+0085 are line breaks for str.splitlines, but may occur inside JSON strings.
    options = [{"key": "a", "text": "A."}, {"key": "b", "text": "B."}]
    row = {"id": "x", "question": "Q?", "options": options, "units": ["One line. ", "Two\x85."]}
    (tmp_path / "q.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    (q,) = data.read(tmp_path / "q.jsonl")
    assert q.units == ("One line. ", "Two\x85.")


def test_read_keeps_an_option_description(tmp_path):
    options = [{"key": "pos", "text": "pos", "description": "pos"}, {"key": "neg", "text": "Neg."}]
    row = {"id": "x", "question": "Q?", "options": options, "units": ["One. "]}
    (tmp_path / "q.jsonl").write_text(json.dumps(row) + "\n")
    (q,) = data.read(tmp_path / "q.jsonl")
    assert [o.description for o in q.options] == ["pos", None]
    assert [o.key for o in q.options] == ["pos", "neg"]


def test_training_download_uses_the_pinned_revision_and_checks_the_files(capsys, monkeypatch,
                                                                         tmp_path):
    content = {"train.jsonl": b'{"id": "train-1"}\n', "dev.jsonl": b'{"id": "dev-1"}\n',
               "README.md": b"# Training data\n"}
    calls = []

    def fake_download(repo, filename, repo_type, revision, local_dir):
        calls.append((repo, filename, repo_type, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content[Path(filename).name])
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    sums = {name: hashlib.sha256(content[name]).hexdigest() for name in ("train.jsonl", "dev.jsonl")}
    monkeypatch.setattr(data, "TRAINING_SHA256", sums)
    monkeypatch.setattr("sys.argv", ["python -m jevidence.data", str(tmp_path), "--download",
                                     "--training"])
    assert data.main() == 0
    assert {c[1] for c in calls} == {"training/train.jsonl", "training/dev.jsonl",
                                     "training/README.md"}
    assert all(c[0] == data.DATA_REPO and c[2] == "dataset" and c[3] == data.DATA_REVISION
               for c in calls)
    assert "ok      training/train.jsonl" in capsys.readouterr().out
    # A changed file fails the check.
    (tmp_path / "training" / "dev.jsonl").write_bytes(b'{"id": "dev-2"}\n')
    monkeypatch.setattr("sys.argv", ["python -m jevidence.data", str(tmp_path), "--training"])
    assert data.main() == 1
    assert "FAILED  training/dev.jsonl: sha256" in capsys.readouterr().out


@pytest.mark.skipif(not (DATA / "training" / "train.jsonl").exists(),
                    reason="training data not downloaded")
def test_released_training_files():
    assert data.verify_training(DATA) == 0
    documents, units = {}, {}
    for name, n in (("train", 44747), ("dev", 2320)):
        questions = data.read(DATA / "training" / f"{name}.jsonl")
        assert len(questions) == n
        units.update({q.id: len(q.units) for q in questions})
        for q in questions:
            assert 2 <= len(q.options) <= 16
            assert q.answer in [o.key for o in q.options] and not q.evidence
            assert list(q.units) == segment(q.context)
        # Two data sources; the selection criterion averages over them.
        assert len({q.dataset for q in questions}) == 2
        documents[name] = {q.document_id for q in questions}
    # No document is in both files.
    assert not documents["train"] & documents["dev"]
    # Stored leave-one-out drops: one per unit.
    for model in ("gemma4-12b", "gemma4-31b"):
        stored = json.loads((DATA / "training" / "loo" / f"{model}.json").read_text())
        assert len(stored["questions"]) == 40830
        assert all(len(s["drops"]) == units[i] for i, s in stored["questions"].items())


def test_a_failed_download_prints_one_line(capsys, monkeypatch, tmp_path):
    def no_access(*args, **kwargs):
        raise OSError("401 Client Error\nRepository Not Found")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_access)
    monkeypatch.setattr("sys.argv", ["python -m jevidence.data", str(tmp_path), "--download"])
    assert data.main() == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "download failed: 401 Client Error" in err
    assert "see data/README.md" in err and "Traceback" not in err
