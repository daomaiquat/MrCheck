"""Stream all published bmd1905-v2 training rows into GECToR windows."""

import argparse
from collections import Counter
import json
from pathlib import Path
from uuid import uuid4

from transformers import AutoTokenizer

from common.manifest import file_sha256, write_json
from vi.data.gector_tags import DELETE, KEEP, apply_labels, tokenize
from vi.finetune.train_gector import PHOBERT_REVISION

from .editing import START, WindowCollator, edit_rounds
from .protocol import BART_MAX_LEN, BARTPHO, DATA_DIR, DATA_FILES, DATA_REVISION, DATASET, RUN_DIR
from .protocol import bart_decode, bart_inputs, bart_references, batches, read_rows


def prepare_windows(rows, bart, collator, stream):
    counts = Counter()
    vocabulary = set()
    for batch in batches(rows, 128):
        texts, targets = zip(*batch, strict=True)
        encoded = bart_inputs(bart, texts)["input_ids"]
        sources = bart_decode(bart, encoded)
        references = bart_references(bart, targets)
        for source, target, ids in zip(sources, references, encoded, strict=True):
            row_id = counts["rows"]
            counts["rows"] += 1
            counts["inputs_at_bart_limit"] += len(ids) == BART_MAX_LEN
            tokens, gold = tokenize(source), tokenize(target)
            state = [START, *tokens]
            rounds, fallback = edit_rounds(tokens, gold)
            counts["fallback_rows"] += fallback
            counts["max_teacher_rounds"] = max(counts["max_teacher_rounds"], len(rounds))
            for round_number, tags in enumerate(rounds):
                vocabulary.update(tags)
                windows = list(collator.windows(state, tags))
                counts["multi_window_rounds"] += len(windows) > 1
                for number, sample in enumerate(windows):
                    counts["truncated_windows"] += collator.encode_sample(sample["tokens"], None)["truncated"]
                    sample.update(row_id=row_id, round=round_number, window=number, source=DATASET)
                    stream.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts["windows"] += 1
                state = apply_labels(state, tags)
            if state != [START, *gold]:
                raise ValueError(f"GECToR edits failed to reconstruct row {row_id}")
            if counts["rows"] % 25000 == 0:
                print(f"{counts['rows']:,} training pairs → {counts['windows']:,} windows", flush=True)
    return counts, [KEEP, DELETE, *sorted(vocabulary - {KEEP, DELETE})]


def prepare(args):
    out = args.out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Prepared output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".{out.name}-{uuid4().hex}"
    staging.mkdir()

    bart = AutoTokenizer.from_pretrained(args.bart_tokenizer, local_files_only=args.local_files_only)
    phobert = AutoTokenizer.from_pretrained(
        args.phobert_tokenizer, revision=PHOBERT_REVISION, local_files_only=args.local_files_only,
    )
    collator = WindowCollator(phobert, {}, args.max_len)
    tags = staging / "train_windows.jsonl"
    with tags.open("x", encoding="utf-8", newline="\n") as stream:
        counts, labels = prepare_windows(read_rows(args.data_dir, "train"), bart, collator, stream)

    vocab = staging / "tag_vocab.json"
    write_json(vocab, {"labels": labels})
    write_json(staging / "manifest.json", {
        "dataset": DATASET,
        "dataset_revision": DATA_REVISION,
        "train_csv_sha256": DATA_FILES["train"][2],
        "test_csv_sha256": DATA_FILES["test"][2],
        "bart_tokenizer": str(args.bart_tokenizer),
        "bart_tokenizer_config_sha256": (
            file_sha256(Path(args.bart_tokenizer) / "config.json")
            if Path(args.bart_tokenizer).is_dir() else None
        ),
        "bart_max_len": BART_MAX_LEN,
        "bart_clean_up_tokenization_spaces": True,
        "phobert_revision": PHOBERT_REVISION,
        "gec_window": args.max_len,
        "num_labels": len(labels),
        "counts": dict(counts),
        "train_windows_sha256": file_sha256(tags),
    })
    staging.rename(out)
    print(json.dumps({"out": str(out), "labels": len(labels), **counts}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=RUN_DIR / "prepared")
    parser.add_argument("--bart-tokenizer", default=BARTPHO)
    parser.add_argument("--phobert-tokenizer", default="vinai/phobert-base")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not 3 <= args.max_len <= 256:
        parser.error("--max-len must be in 3..256")
    prepare(args)


if __name__ == "__main__":
    main()
