"""The published bmd1905-v2 splits and notebook's scoring protocol."""

import csv
from itertools import islice
from pathlib import Path

from common.manifest import file_sha256

DATASET = "bmd1905/vi-error-correction-v2"
DATA_REVISION = "44476b93567061c440e952a69405de2631f4afe1"
BASELINE = "bmd1905/vietnamese-correction-v2"
BASELINE_REVISION = "a3d342348d39d87622aa58aabd07de38ade8c17b"
BARTPHO = "vinai/bartpho-syllable"
BART_MAX_LEN = 512
DATA_DIR = Path("data/vi/raw/vi-error-correction-v2")
RUN_DIR = Path("runs/vi/bmd1905_v2_shared")
DATA_FILES = {
    "train": ("train.csv", 339_993, "e704546aac18de941f14b5d08324d059375d4e38f1eb374b2bd09f50da2f95fa"),
    "test": ("test.csv", 20_000, "68c09f237a3ea99c0daee7844b2a32607a2a1d4e2fc428f9dc4893a9734507f9"),
}


def read_rows(data_dir, split):
    """Verify the exact CSV and return its input/output rows in published order."""
    filename, expected_rows, expected_hash = DATA_FILES[split]
    path = data_dir / filename
    if file_sha256(path) != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["input", "output"]:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        rows = [(row["input"], row["output"]) for row in reader]
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows in {path}, got {len(rows)}")
    return rows


def batches(rows, batch_size):
    stream = iter(rows)
    while batch := list(islice(stream, batch_size)):
        yield batch


def bart_inputs(tokenizer, texts, *, padding=False, return_tensors=None):
    return tokenizer(
        list(texts), max_length=BART_MAX_LEN, truncation=True,
        padding=padding, return_tensors=return_tensors,
    )


def bart_decode(tokenizer, ids):
    # The published checkpoint used Transformers 4.38.2, which cleaned these spaces by default.
    return [text.strip() for text in tokenizer.batch_decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=True,
    )]


def bart_references(tokenizer, targets):
    ids = tokenizer(text_target=list(targets), max_length=BART_MAX_LEN, truncation=True)["input_ids"]
    return bart_decode(tokenizer, ids)


def score_bleu(predictions, references):
    from sacrebleu.metrics import BLEU

    if len(predictions) != len(references) or not predictions:
        raise ValueError("SacreBLEU requires one prediction per reference")
    metric = BLEU()
    score = metric.corpus_score([text.strip() for text in predictions], [references])
    return {"sacrebleu": score.score, "signature": str(metric.get_signature())}
