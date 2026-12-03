import hashlib
import json
from pathlib import Path

from examples.curriculum.schemas import Evidence, Observation

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/curriculum.pdf"
PROCESSED = ROOT / "data/processed"
INDEXES = ROOT / "indexes"
RESULTS = ROOT / "results"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\r\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_corpus(path=PROCESSED, variant="structured"):
    chunk_file = "chunks.jsonl" if variant == "structured" else "baseline.jsonl"
    manifest = read(path / "manifest.json")
    for filename in (chunk_file, "facts.jsonl"):
        if sha256(path / filename) != manifest["files"][filename]:
            raise ValueError(f"Corpus checksum mismatch: {filename}")
    return ([Evidence.model_validate(row) for row in rows(path / chunk_file)],
            [Observation.model_validate(row) for row in rows(path / "facts.jsonl")],
            manifest)
