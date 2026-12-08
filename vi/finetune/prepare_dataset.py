"""Prepare a self-contained GECToR dataset from existing sentence pairs."""

from __future__ import annotations

import argparse
from os import SEEK_END
from pathlib import Path
from shutil import copyfile, copyfileobj, rmtree
from uuid import uuid4

from common.manifest import file_sha256, write_json
from vi.data.gector_tags import SOURCE_FILES, build, write_outputs


def _append_train_pairs(train_path: Path, extra_train: Path) -> None:
    with extra_train.open("rb") as extra, train_path.open("r+b") as train:
        if not extra.peek(1):
            return
        if train.seek(0, SEEK_END):
            train.seek(-1, SEEK_END)
            if train.read(1) != b"\n":
                train.write(b"\n")
        copyfileobj(extra, train)


def prepare_gector_dataset(
    spelling_dir: Path,
    out_dir: Path,
    punct_mode: str = "keep",
    *,
    extra_train: Path | None = None,
) -> None:
    """Export tags from copied splits, optionally adding pairs to train only."""
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    if punct_mode not in ("keep", "split"):
        raise ValueError(f"Unknown punctuation mode: {punct_mode}")

    spelling_dir = spelling_dir.resolve()
    out_dir = out_dir.resolve()
    split_files = [f"{split}.jsonl" for split in SOURCE_FILES]
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    staging = out_dir.parent / f".{out_dir.name}-{uuid4().hex}"
    staging.mkdir()
    try:
        pairs_dir = staging / "spelling_model"
        tags_dir = staging / "spelling_tags"
        pairs_dir.mkdir()
        for name in split_files:
            copyfile(spelling_dir / name, pairs_dir / name)
        if extra_train is not None:
            _append_train_pairs(pairs_dir / "train.jsonl", extra_train)

        stats = build(staging, punct_mode)
        write_outputs(stats, tags_dir)
        files = [pairs_dir / name for name in split_files] + [
            tags_dir / name for name in (*split_files, "tag_vocab.json", "coverage_report.md")
        ]
        manifest = {
            "punct_mode": punct_mode,
            "sentences_by_split": stats["n_sentences"],
            "tag_rounds_by_split": {split: len(stats["samples"][split]) for split in SOURCE_FILES},
            "files_sha256": {path.relative_to(staging).as_posix(): file_sha256(path) for path in files},
        }
        if extra_train is not None:
            manifest["extra_train_sha256"] = file_sha256(extra_train)
        write_json(staging / "dataset_manifest.json", manifest)
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        staging.rename(out_dir)
    finally:
        if staging.is_dir() and staging.resolve() == staging:
            rmtree(staging)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--out-dir", type=Path, required=True, help="A new output directory")
    parser.add_argument("--punct-mode", choices=("keep", "split"), default="keep")
    parser.add_argument("--extra-train", type=Path, help="JSONL pairs to append to a copy of train.jsonl")
    args = parser.parse_args()

    try:
        prepare_gector_dataset(args.spelling_dir, args.out_dir, args.punct_mode, extra_train=args.extra_train)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    print(f"Dataset prepared in {args.out_dir}")


if __name__ == "__main__":
    main()
