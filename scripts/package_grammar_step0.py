"""Verify Step 0 checkpoint files and bundle the repo inputs for Kaggle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ADAPTER_DIR = Path("runs/vi/week2_lora/kaggle_r16/adapter")
TRAIN_MANIFEST = ADAPTER_DIR.parent / "manifest.json"
REQUIRED = (
    Path("requirements-grammar-step0.txt"),
    Path("vi/evaluation/grammar_step0.py"),
    Path("scripts/audit_grammar_step0.py"),
    Path("tests/test_grammar_step0.py"),
    Path("data_vi/grammar_model/train.jsonl"),
    Path("data_vi/wiki_grammar_tune.jsonl"),
    Path("data_vi/paragraphs_tune.jsonl"),
    Path("data_vi/vgec_probe_decision.jsonl"),
    Path("runs/vi/week2_lora/overlap_wiki_grammar_tune.json"),
    TRAIN_MANIFEST,
)
CHECKPOINT_FILES = {
    "adapter_config.json", "adapter_model.safetensors", "dict.txt",
    "sentencepiece.bpe.model", "tokenizer_config.json",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("MrCheck-step0-kaggle.zip"))
    parser.add_argument("--force", action="store_true", help="Replace an existing output ZIP")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists() and not args.force:
        parser.error(f"{output} already exists. Choose a different name or pass --force.")

    paths = set(REQUIRED) | {ADAPTER_DIR / name for name in CHECKPOINT_FILES}
    missing = sorted(str(path) for path in paths if not (root / path).is_file())
    if missing:
        parser.error("Missing inputs:\n  " + "\n  ".join(missing))

    manifest = json.loads((root / TRAIN_MANIFEST).read_text(encoding="utf-8"))
    expected = manifest["model_artifact_hashes"][ADAPTER_DIR.as_posix()]
    for name in sorted(CHECKPOINT_FILES):
        digest = sha256((root / ADAPTER_DIR / name).read_bytes()).hexdigest()
        if digest != expected.get(name):
            parser.error(f"Checksum mismatch for {ADAPTER_DIR / name}")

    for directory in ("vi", "common", "scripts", "tests"):
        paths.update(
            path.relative_to(root) for path in (root / directory).rglob("*.py")
            if path.is_file() and "__pycache__" not in path.parts
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="step0-", suffix=".zip", dir=output.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(paths):
                archive.write(root / path, path.as_posix())
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Created {output} ({output.stat().st_size:,} bytes; {len(paths)} files)")


if __name__ == "__main__":
    main()
