"""The metric path without a GPU.

Stored per-question records of qwen3.5-4b on SciFact (ids, marks, decisions and the three methods'
unit scores from the reference setup) must give the expected cells, through
reproduce_table.compare.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce_table",
                                              ROOT / "scripts" / "reproduce_table.py")
reproduce_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce_table)


def test_stored_records_reproduce_the_expected_cells():
    path = ROOT / "tests" / "fixtures" / "records_qwen3.5-4b_scifact.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = json.loads((ROOT / "expected" / "qwen3.5-4b.json").read_text())
    rows = reproduce_table.compare({"scifact": records}, expected, 0.001)
    rows = [r for r in rows if r["dataset"] == "scifact"]
    assert len(rows) == 10 and all(r["pass"] for r in rows), [r for r in rows if not r["pass"]]


def test_default_comparison_is_jevidence_and_decision_accuracy():
    path = ROOT / "tests" / "fixtures" / "records_qwen3.5-4b_scifact.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = json.loads((ROOT / "expected" / "qwen3.5-4b.json").read_text())
    rows = reproduce_table.compare({"scifact": records}, expected, 0.001,
                                   reproduce_table.DEFAULT_METHODS)
    rows = [r for r in rows if r["dataset"] == "scifact"]
    assert [(r["method"], r["metric"]) for r in rows] == [
        ("jevidence", "hit@1"), ("jevidence", "recall@5"), ("jevidence", "auroc"),
        ("decision_accuracy", "accuracy")]
    assert all(r["pass"] for r in rows)
