"""Frozen handoff snapshots and run provenance, independent of model loading."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("runs/vi/spelling_e2e/step2_data")
SNAPSHOTS = {
    "select": {
        "inputs": "d4aa893219138b00d89290296ca6ef6d015f6261c599887888796d68a8c170a7",
        "gold": "d24e9b8632b9fc17b9323d3643ce3b9f07cc0b261c79c379d0d74b8e916f9778",
        "n": 1393,
    },
    "dev": {
        "inputs": "3ba5243c377b7353fcaf835444cf77b9437cdd159df77314ca3e4ee79e4a1910",
        "gold": "790a9e0cc46d35346bcfcafaf8c3d17c11d8acd5b25e4bc96492dcd8e8c8c4b9",
        "n": None,
    },
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def row_id(row):
    if (not isinstance(row.get("para_id"), str) or not row["para_id"]
            or type(row.get("sent_idx")) is not int or row["sent_idx"] < 0
            or not isinstance(row.get("text"), str) or not row["text"].strip()):
        raise ValueError("Expected a nonempty para_id/text and nonnegative integer sent_idx")
    return row["para_id"], row["sent_idx"]


def index_rows(rows):
    result = {}
    for row in rows:
        key = row_id(row)
        if key in result:
            raise ValueError(f"Duplicate sentence ID: {key}")
        result[key] = row
    return result


def load_inputs(path, split, limit):
    if limit < 0:
        raise ValueError("limit must be nonnegative; zero means the full snapshot")
    digest = sha256(path)
    if digest != SNAPSHOTS[split]["inputs"]:
        raise ValueError(f"Wrong {split.upper()} input SHA256: {digest}")
    rows = read_rows(path)
    if not rows or any(set(row) != {"para_id", "sent_idx", "text"} for row in rows):
        raise ValueError("Inference input must contain ONLY para_id, sent_idx, text")
    index_rows(rows)
    if SNAPSHOTS[split]["n"] and len(rows) != SNAPSHOTS[split]["n"]:
        raise ValueError("Wrong snapshot sentence count")
    return rows[:limit] if limit else rows


def models():
    return json.loads((Path(__file__).parent / "models.json").read_text(encoding="utf-8"))


def code_hashes():
    paths = [*Path(__file__).parent.glob("*.py"), Path(__file__).parent / "models.json",
             *[ROOT / p for p in ("vi/__init__.py", "vi/data/__init__.py", "vi/data/schema.py",
               "vi/data/gector_tags.py", "vi/evaluation/__init__.py", "vi/evaluation/slot_metrics.py",
               "common/__init__.py", "common/schema.py", "common/sentence_splitter.py",
               "common/text_normalizer.py", "common/paragraph_merger.py")]]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths)}


def environment():
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy",
                 "safetensors", "sentencepiece", "protobuf", "pydantic"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                  capture_output=True, check=True).stdout.decode().strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                   capture_output=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "git_revision": revision, "git_dirty": dirty,
            "code_sha256": code_hashes()}


def journal(message):
    # Local journal is deliberately excluded from Git and benchmark bundles.
    with (ROOT / "progress.md").open("a", encoding="utf-8") as stream:
        stream.write(f"\n## {now()} — SELECT model benchmark\n{message}\n")
