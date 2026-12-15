"""Prepare a self-contained GECToR dataset from existing sentence pairs."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile, rmtree
from uuid import uuid4

from common.manifest import file_sha256, write_json
from vi.data.gector_tags import SOURCE_FILES, build, write_outputs


def prepare_gector_dataset(spelling_dir: Path, out_dir: Path, punct_mode: str = "keep") -> None:
    """Copy the sentence splits and export their tags to a new run directory."""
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
        pairs_dir.mkdir(parents=True)
        for name in split_files:
            copyfile(spelling_dir / name, pairs_dir / name)

        stats = build(staging, punct_mode)
        write_outputs(stats, tags_dir)
        files = [pairs_dir / name for name in split_files] + [
            tags_dir / name for name in (*split_files, "tag_vocab.json", "coverage_report.md")
        ]
        write_json(staging / "dataset_manifest.json", {
            "punct_mode": punct_mode,
            "sentences_by_split": stats["n_sentences"],
            "tag_rounds_by_split": {split: len(stats["samples"][split]) for split in SOURCE_FILES},
            "files_sha256": {path.relative_to(staging).as_posix(): file_sha256(path) for path in files},
        })
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        staging.rename(out_dir)
    finally:
        if staging.is_dir() and staging.resolve() == staging:
            rmtree(staging)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data_vi/spelling_model"))
    parser.add_argument("--out-dir", type=Path, required=True, help="A new output directory")
    parser.add_argument("--punct-mode", choices=("keep", "split"), default="keep")
    args = parser.parse_args()

    try:
        prepare_gector_dataset(args.spelling_dir, args.out_dir, args.punct_mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    print(f"Dataset prepared in {args.out_dir}")


if __name__ == "__main__":
    main()
