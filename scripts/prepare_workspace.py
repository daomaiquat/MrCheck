"""Materialize checksum-preserving data views used by the merged branches.

Tracked sources remain in data_vi/ and data/processed/en/. The data/vi/ and
data/en/processed/ views are disposable copies, never regenerated datasets.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_verified(source: Path, target: Path) -> bool:
    """Refuse to overwrite a different local dataset or a symlink."""
    expected = digest(source)
    if target.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {target}")
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Existing data differs from tracked source: {target}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"Copy checksum mismatch: {target}")
    return True


def prepare(root: Path = ROOT) -> dict:
    source = root / "data_vi"
    lock = json.loads((source / "split_lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["files_sha256"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Locked source checksum mismatch: {name}")

    pairs = [(path, root / "data/vi/benchmarks" / path.name)
             for path in sorted(source.iterdir()) if path.is_file()]
    for name in ("fixtures", "snapshots", "spelling_model", "grammar_model"):
        destination = root / "data/vi" / (
            f"training/{name}" if name.endswith("_model") else name
        )
        pairs.extend((path, destination / path.relative_to(source / name))
                     for path in sorted((source / name).rglob("*")) if path.is_file())
    for name in ("week1_sources.json", "week1_split_lock.json"):
        pairs.append((source / name, root / "data/vi/snapshots" / name))
    expansion = source / "raw/wiki_expansion_train.jsonl"
    if expansion.is_file():
        pairs.append((expansion, root / "data/vi/raw/wiki_expansion_train.jsonl"))
    english = root / "data/processed/en"
    pairs.extend((path, root / "data/en/processed" / path.name)
                 for path in sorted(english.iterdir()) if path.is_file())
    created = sum(copy_verified(left, right) for left, right in pairs)
    return {"locked_sources_verified": len(lock["files_sha256"]),
            "files_checked": len(pairs), "files_created": created}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(prepare(), ensure_ascii=False))


if __name__ == "__main__":
    main()
