"""The seven evaluation sets (paper, Section 3 and Appendix A.4): download, checksums, loading.

One JSONL file per dataset, one question per line, with the fields:
  id, dataset, question, options [{key, text}] (in prompt order), answer (the correct option key),
  units (the context cut into units; "".join(units) is the context), evidence (indices of the
  marked units), evidence_spans (the annotated character spans in the context), document_id (equal
  for questions that share a context; intervals resample it), source (where the question comes
  from in the original release).

A set whose text is not redistributed ships in the fallback form instead. fallback/<dataset>.jsonl
holds every field except the text (unit character offsets, labels, ids, the sha256 of each question
and context; rows whose text is shipped can carry "question" and "document" inline).
data/fetch_<dataset>.py rebuilds the missing text from the original release into
texts/<dataset>.jsonl ({"id", "question", "document"} per line). `assemble` joins them into
<dataset>.jsonl, byte-identical to the full file, so one checksum covers both forms.

    python -m jevidence.data data --download   # download, unpack into data/, then verify
    python -m jevidence.data data              # assemble fallback-form sets, then verify every file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

from .prompt import Option

# Where the data bundle is hosted: a Hugging Face dataset, pinned to one revision.
DATA_REPO = "andrewcheng12/jevidence-data"
DATA_REVISION = "43bbf6febd3087651141447ff1f1ca7e86f9c89e"
DATA_FILE = "eval/jevidence-data-v1.tar.gz"
DATASETS = ("multirc", "scifact", "contractnli", "hotpotqa", "finqa", "evidence_inference",
            "conditionalqa")
# Questions per dataset, 3,279 in all.
QUESTIONS = {"multirc": 598, "scifact": 354, "contractnli": 206, "hotpotqa": 598, "finqa": 551,
             "evidence_inference": 527, "conditionalqa": 445}
FETCH_SCRIPTS = ("multirc",)  # the datasets with a data/fetch_<dataset>.py
SHA256 = {
    "multirc": "a6a078b3d201371478656fa8894cdfc1a0ce549ea5afaadc483c91467b1c5994",
    "scifact": "f1e1e6f6342261f1b2593aa40053f127159ab802ebc2809d6070f5c41d7be93a",
    "contractnli": "ce698ee79861b5e47d831795b70a42ff9b5291b8aa52cf2c8f5585e66f1df439",
    "hotpotqa": "8225928851fd06c837419d26396dcfdf5c027bf38593706fcebe75469ad11446",
    "finqa": "d37f63e4c686319663b4a516f7adb8723ad184d4577bd6c552ca69fb59b433b4",
    "evidence_inference": "6f89ab29d962e7a3daa095917ce790eb9313b735dbb37a610a3895ab314df714",
    "conditionalqa": "b283ca6bed50de7070a262426bc463df369c1afff2c53f7aab7aab3870b403c8",
}


@dataclass(frozen=True)
class Question:
    id: str
    dataset: str
    question: str
    options: tuple[Option, ...]
    answer: str
    units: tuple[str, ...]
    evidence: tuple[int, ...]
    evidence_spans: tuple[tuple[int, int], ...]
    document_id: str  # the data-file field: equal for questions that share a context
    source: dict

    @property
    def context(self) -> str:
        """Return the text the model decides from: the units joined."""
        return "".join(self.units)


def path_of(dataset: str, data_dir: str | Path) -> Path:
    """Return the path of a dataset's file in `data_dir`."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    return Path(data_dir) / f"{dataset}.jsonl"


def verify(dataset: str, data_dir: str | Path) -> None:
    """Raise ValueError if the dataset's file differs from the released one."""
    path = path_of(dataset, data_dir)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[dataset]:
        raise ValueError(f"{path}: sha256 {digest} does not match the released file "
                         f"({SHA256[dataset]})")


def load(dataset: str, data_dir: str | Path = "data") -> list[Question]:
    """Load all questions of one evaluation set, in file order, after verifying the file's checksum.

    A set in the fallback form is assembled first.
    """
    if not path_of(dataset, data_dir).exists():
        assemble(dataset, data_dir)
    verify(dataset, data_dir)
    return read(path_of(dataset, data_dir))


def assemble(dataset: str, data_dir: str | Path) -> Path:
    """Write <dataset>.jsonl from the fallback form and return its path.

    The rows come from fallback/<dataset>.jsonl; rows without their text inline take it from the
    fetched texts/<dataset>.jsonl. Refuses to write anything that differs from the released file.
    """
    root = Path(data_dir)
    fallback = root / "fallback" / f"{dataset}.jsonl"
    if not fallback.exists():
        raise FileNotFoundError(f"{dataset}: neither {path_of(dataset, root)} nor {fallback} "
                                "exists (see data/README.md)")
    rows = [json.loads(line) for line in fallback.read_text("utf-8").splitlines()]
    texts = {}
    if not all("document" in r for r in rows):
        fetched = root / "texts" / f"{dataset}.jsonl"
        if not fetched.exists():
            if dataset in FETCH_SCRIPTS:
                how = f"run data/fetch_{dataset}.py {root}"
            else:
                how = f"no fetch script exists for {dataset} (only for {', '.join(FETCH_SCRIPTS)})"
            raise FileNotFoundError(f"{dataset}: {fetched} is missing; {how}; see data/README.md")
        texts = {t["id"]: t for t in map(json.loads, fetched.read_text("utf-8").splitlines())}
    lines = []
    for row in rows:
        # The question and context text: from the row if it has them inline, else fetched.
        inline = {k: row[k] for k in ("question", "document") if k in row}
        text = {**texts.get(row["id"], {}), **inline}
        for field in ("question", "document"):
            digest = hashlib.sha256(text[field].encode("utf-8")).hexdigest()
            if digest != row[f"{field}_sha256"]:
                raise ValueError(
                    f"{dataset} {row['id']}: the fetched {field} differs from the released one")
        context = text["document"]
        full = {"id": row["id"], "dataset": row["dataset"], "question": text["question"],
                "options": row["options"], "answer": row["answer"],
                "units": [context[a:b] for a, b in row["unit_offsets"]],
                "evidence": row["evidence"], "evidence_spans": row["evidence_spans"],
                "document_id": row["document_id"], "source": row["source"]}
        lines.append(json.dumps(full, ensure_ascii=False) + "\n")
    content = "".join(lines).encode("utf-8")
    if hashlib.sha256(content).hexdigest() != SHA256[dataset]:
        raise ValueError(f"{dataset}: the assembled file does not match the released checksum")
    path = path_of(dataset, root)
    path.write_bytes(content)
    return path


def read(path: str | Path) -> list[Question]:
    """Read the questions of any JSONL file in this format, without a checksum.

    The evaluation fields (dataset, answer, evidence, evidence_spans, document_id, source) may be
    absent.
    """
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out.append(Question(
            id=r["id"], dataset=r.get("dataset", ""), question=r["question"],
            options=tuple(Option(o["key"], o["text"]) for o in r["options"]),
            answer=r.get("answer", ""), units=tuple(r["units"]),
            evidence=tuple(r.get("evidence", ())),
            evidence_spans=tuple(tuple(s) for s in r.get("evidence_spans", ())),
            document_id=r.get("document_id", r["id"]), source=r.get("source", {})))
    return out


def download(data_dir: str | Path) -> None:
    """Download the data bundle from Hugging Face and unpack it into `data_dir`.

    While the dataset is private this needs a Hugging Face login with access (`hf auth login`).
    """
    from huggingface_hub import hf_hub_download

    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REVISION)
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")


def main() -> int:
    description = ("Verify the evaluation files (assembling sets that came in the fallback form); "
                   "exit code 1 if any is missing or differs from the release.")
    ap = argparse.ArgumentParser(prog="python -m jevidence.data", description=description)
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("--download", action="store_true",
                    help=f"first download and unpack the Hugging Face dataset {DATA_REPO}")
    args = ap.parse_args()
    if args.download:
        try:
            download(args.data_dir)
        except Exception as error:
            # One line, whatever went wrong (no access, no network, a damaged archive).
            text = str(error).strip()
            reason = text.splitlines()[0] if text else type(error).__name__
            print(f"download failed: {reason}; the dataset {DATA_REPO} is private for now, so run "
                  "`hf auth login` with an account that has access (see data/README.md)",
                  file=sys.stderr)
            return 1
    failed = []
    for name in DATASETS:
        try:
            if not path_of(name, args.data_dir).exists():
                assemble(name, args.data_dir)
            verify(name, args.data_dir)
            print(f"ok      {name}")
        except (OSError, ValueError) as error:
            failed.append(name)
            print(f"FAILED  {name}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
