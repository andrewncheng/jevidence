"""Rebuild the MultiRC text for the fallback form (data README, "Fallback form") from ERASER.

Reads fallback/multirc.jsonl, downloads ERASER's multirc.tar.gz (checked by sha256), rebuilds each
question and context exactly as the released file has them, and writes texts/multirc.jsonl. Then
`python -m jevidence.data DIR` assembles multirc.jsonl and verifies it against the released
checksum.

    python data/fetch_multirc.py data [--archive multirc.tar.gz]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.eraserbenchmark.com/zipped/multirc.tar.gz"
SHA256 = "7d3364fad630d0949b40cc5c4b9fd7fac0ec9ebb3a31ffa92a491e3883edd826"
TEMPLATE = ("Question about the passage: {q}\nProposed answer: {a}\n"
            "Is the proposed answer correct according to the passage?")
NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", "%", ")", "]", "}", "''", "...", "n't", "'s",
                   "'re", "'ve", "'ll", "'d", "'m"}
NO_SPACE_AFTER = {"(", "[", "{", "$", "``", "#"}
REPLACE = {"``": '"', "''": '"', "-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]"}


def detokenize(line: str) -> str:
    """ERASER's space-separated tokens back to text (quotes attach to the words they enclose)."""
    text, quote_open, previous = "", False, None
    for i, token in enumerate(line.split(" ")):
        attach = (i == 0 or token in NO_SPACE_BEFORE or token.lower() in NO_SPACE_BEFORE
                  or previous in NO_SPACE_AFTER)
        if token == '"':
            attach = attach or quote_open
            quote_open = not quote_open
        elif previous == '"' and quote_open:
            attach = True
        text += ("" if attach else " ") + REPLACE.get(token, token)
        previous = token
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--archive", help="a local copy of multirc.tar.gz (default: download it)")
    args = ap.parse_args()
    root = Path(args.data_dir)
    archive = Path(args.archive) if args.archive else root / "originals" / "multirc.tar.gz"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        print(f"{archive}: unexpected sha256; expected the ERASER release {SHA256}",
              file=sys.stderr)
        return 1
    with tarfile.open(archive) as tar:
        read = lambda name: tar.extractfile(f"multirc/{name}").read().decode("utf-8")  # noqa: E731
        test_rows = map(json.loads, read("test.jsonl").splitlines())
        queries = {r["annotation_id"]: r["query"] for r in test_rows}
        fallback_lines = (root / "fallback" / "multirc.jsonl").read_text("utf-8").splitlines()
        texts = []
        for row in map(json.loads, fallback_lines):
            annotation = row["source"]["annotation_id"]
            lines = read(f"docs/{annotation.split(':')[0]}").split("\n")
            context = "\n".join(detokenize(line) for line in lines if line.strip())
            q, answer = (part.strip() for part in queries[annotation].split("||", 1))
            question = row.get("question") or TEMPLATE.format(q=detokenize(q), a=detokenize(answer))
            # "document" is the field name of the texts/ files.
            texts.append({"id": row["id"], "question": question, "document": context})
    (root / "texts").mkdir(exist_ok=True)
    content = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts)
    (root / "texts" / "multirc.jsonl").write_text(content, encoding="utf-8")
    print(f"wrote {len(texts)} questions to {root / 'texts' / 'multirc.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
