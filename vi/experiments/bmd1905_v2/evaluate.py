"""Score both final checkpoints with the original bmd1905 test protocol."""

import argparse
import gc
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common.manifest import write_json
from vi.data.gector_tags import KEEP, tokenize
from vi.evaluation.calibrate_gector import BatchedTagger
from vi.finetune.train_gector import load_checkpoint

from .editing import START, WindowCollator, apply_round
from .protocol import (
    BASELINE, BASELINE_REVISION, BARTPHO, BART_MAX_LEN, DATA_DIR, DATA_FILES, DATA_REVISION, RUN_DIR,
    bart_decode, bart_inputs, bart_references, batches, read_rows, score_bleu,
)
from .train import TRAIN_STEPS


def decode_windows(tagger, texts, detect_threshold, rounds):
    states = [[START, *tokenize(text)] for text in texts]
    seen = [{tuple(state)} for state in states]
    active = list(range(len(states)))
    for _ in range(rounds):
        if not active:
            break
        windows = {
            i: [tuple(row["tokens"]) for row in tagger.collator.windows(states[i])]
            for i in active
        }
        tagger.prime(list(dict.fromkeys(window for chunks in windows.values() for window in chunks)))
        next_active = []
        for i in active:
            tags = []
            for j, window in enumerate(windows[i]):
                for scores in tagger.scores[window][int(j != 0):]:
                    tag, probability = scores.options[0]
                    tags.append(tag if scores.detect >= detect_threshold and probability > scores.keep else KEEP)
            candidate = apply_round(states[i], tags)
            key = tuple(candidate)
            if key not in seen[i]:
                states[i] = candidate
                seen[i].add(key)
                next_active.append(i)
        tagger.scores.clear()
        active = next_active
    return [" ".join(state[1:]) for state in states]


@torch.inference_mode()
def baseline_predictions(rows, bart, device, batch_size):
    model = AutoModelForSeq2SeqLM.from_pretrained(
        BASELINE, revision=BASELINE_REVISION, use_safetensors=True,
    ).to(device).eval()
    # The author's Transformers 4.38.2 evaluation counts the decoder start token in max_length.
    generation = {"max_length": 20, "num_beams": 1, "do_sample": False}
    predictions = []
    for batch in batches(rows, batch_size):
        texts, _ = zip(*batch, strict=True)
        encoded = bart_inputs(bart, texts, padding=True, return_tensors="pt").to(device)
        predictions.extend(bart_decode(bart, model.generate(**encoded, **generation)))
    return predictions, generation


@torch.inference_mode()
def gector_predictions(rows, bart, model, labels, tokenizer, config, device, batch_size):
    collator = WindowCollator(tokenizer, {label: i for i, label in enumerate(labels)}, config["max_len"])
    tagger = BatchedTagger(model, collator, labels, device, batch_size)
    predictions, references = [], []
    for batch in batches(rows, batch_size):
        texts, targets = zip(*batch, strict=True)
        encoded = bart_inputs(bart, texts)["input_ids"]
        sources = bart_decode(bart, encoded)
        predictions.extend(decode_windows(tagger, sources, config["tau_detect"], config["max_rounds"]))
        references.extend(bart_references(bart, targets))
    return predictions, references


def evaluate(args):
    if args.out.exists():
        raise FileExistsError(f"Score already exists at {args.out}")
    device = torch.device(args.device)
    checkpoint_file = args.checkpoint / "model.pt"
    model, labels, payload = load_checkpoint(checkpoint_file)
    config = payload["meta"]
    del payload
    if (
        config.get("step") != TRAIN_STEPS
        or config["dataset"]["dataset_revision"] != DATA_REVISION
        or config["dataset"]["train_csv_sha256"] != DATA_FILES["train"][2]
        or config["dataset"]["counts"]["rows"] != DATA_FILES["train"][1]
    ):
        raise ValueError("Expected the completed 105,000-step GECToR trained on the full bmd1905-v2 train")
    rows = read_rows(args.data_dir, "test")
    bart = AutoTokenizer.from_pretrained(args.bart_tokenizer, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    predictions, references = gector_predictions(
        rows, bart, model, labels, tokenizer, config, device, args.batch_size,
    )
    gector_score = score_bleu(predictions, references)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    baseline, generation = baseline_predictions(rows, bart, device, args.batch_size)
    baseline_score = score_bleu(baseline, references)
    report = {
        "dataset_revision": DATA_REVISION, "split": "test", "rows": len(rows),
        "test_csv_sha256": DATA_FILES["test"][2], "bart_max_input_and_reference_len": BART_MAX_LEN,
        "bart_clean_up_tokenization_spaces": True,
        "model_bmd1905": {"id": BASELINE, "revision": BASELINE_REVISION, "generate": generation,
                          **baseline_score},
        "model_gector": {"checkpoint": str(checkpoint_file), "step": config["step"], **gector_score},
        "delta": gector_score["sacrebleu"] - baseline_score["sacrebleu"],
    }
    write_json(args.out, report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--bart-tokenizer", default=BARTPHO)
    parser.add_argument("--checkpoint", type=Path, default=RUN_DIR / "gector")
    parser.add_argument("--out", type=Path, default=RUN_DIR / "sacrebleu_test.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
