"""Fine-tune the spelling detector, then measure local proposals on SELECT."""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common.manifest import file_sha256, write_json
from common.sentence_splitter import split_sentences_with_spans
from vi.spelling_e2e.detector import (
    PHOBERT, REVISION, PhoBertInput, SpanGapDetector, detect_positions, detector_loss, predict_batches,
)
from vi.spelling_e2e.local_candidates import LocalCandidates, LocalRules, MaskedFills
from vi.spelling_e2e.measure_local import candidate_metrics, position_metrics
from vi.spelling_e2e.prepare_data import DEFAULT_OUTPUT, check_hash, read_jsonl, write_jsonl

REQUIRED_DATA = (
    "train.detector.jsonl", "dev.detector.jsonl", "select.detector.jsonl", "select.inputs.jsonl",
    "train.gold.jsonl", "select.gold.jsonl", "train_resources.json",
)
THRESHOLDS = (0.1, 0.25, 0.5, 0.7, 0.9)


def verified_data(data: Path, required=REQUIRED_DATA) -> dict:
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["ready"]:
        raise ValueError("Step 2 data report contains reconstruction failures")
    return {
        name: check_hash(data / name, manifest["output_sha256"][name])
        for name in required
    }


def limited_examples(rows: list[dict], limit: int) -> list[dict]:
    if not limit:
        return rows
    gap_example = next((i for i, row in enumerate(rows) if 1 in row["gap_labels"]), None)
    clean_example = next((
        i for i, row in enumerate(rows) if all(label == "O" for label in row["span_labels"])
        and not any(row["gap_labels"])
    ), None)
    indices = dict.fromkeys(i for i in (0, gap_example, clean_example, *range(min(len(rows), limit))) if i is not None)
    return [rows[i] for i in list(indices)[:limit]]


def opening_grid(scores, labels) -> list[dict]:
    return [
        {"span_threshold": span, "gap_threshold": gap, **position_metrics(
            labels, [detect_positions(*score, span, gap) for score in scores],
        )}
        for span in THRESHOLDS for gap in THRESHOLDS
    ]


def train(args) -> None:
    start_time = time.monotonic()
    if args.device == "cpu" and not args.limit:
        raise SystemExit("Use --limit for a CPU smoke or run the full experiment on Kaggle GPU.")
    if args.limit < 0 or min(args.epochs, args.batch_size, args.threads, args.k) < 1:
        raise ValueError("Invalid experiment limits")
    if args.out_dir.resolve().is_relative_to(args.data_dir.resolve()):
        raise ValueError("Write the run outside the Step 2 data directory")
    if not 0 <= args.span_threshold <= 1 or not 0 <= args.gap_threshold <= 1:
        raise ValueError("Detector thresholds must be in [0, 1]")
    data_hashes = verified_data(args.data_dir)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(
        PHOBERT, revision=REVISION, local_files_only=args.offline, use_fast=False,
    )
    mapper = PhoBertInput(tokenizer, args.max_length)
    encoder = AutoModel.from_pretrained(PHOBERT, revision=REVISION, local_files_only=args.offline)
    model = SpanGapDetector(encoder).to(device)
    del encoder

    train_rows = limited_examples(read_jsonl(args.data_dir / "train.detector.jsonl"), args.limit)
    dev = limited_examples(read_jsonl(args.data_dir / "dev.detector.jsonl"), args.limit)
    train_encoded = [(mapper.encode(row["text"]), row) for row in train_rows]
    train_set = [(encoding, row) for encoding, row in train_encoded if not encoding.over_limit]
    dev_examples = [(mapper.encode(row["text"]), row) for row in dev]
    positives = [example for example in train_set if 1 in example[1]["gap_labels"]]
    runs = train_set + positives * (args.gap_repeat - 1)
    if not runs:
        raise ValueError("No train rows fit the encoder")
    loader = DataLoader(runs, batch_size=args.batch_size, shuffle=True, collate_fn=list,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    bio_weight = torch.tensor([1.0, 2.0, 2.0], device=device)
    gap_weight = torch.tensor(args.gap_weight, device=device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / "checkpoint"
    epoch_metrics, best = [], None
    update_steps = 0
    print(f"[DATA] train={len(train_set)} dev={len(dev)} gap_rows={len(positives)} steps={steps}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = torch.zeros((), device=device)
        for batch_number, samples in enumerate(loader, 1):
            batch = mapper.collate(samples, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16) if gpu else nullcontext():
                bio, gap = model(batch)
                loss = detector_loss(bio, gap, batch, bio_weight, gap_weight, args.gap_scale)
            running += loss.detach()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not gpu)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                update_steps += 1
            if batch_number % 100 == 0:
                print(f"[TRAIN] epoch {epoch} batch {batch_number}/{len(loader)} loss={running.item() / batch_number:.4f}",
                      flush=True)
        scores = predict_batches(model, mapper, dev_examples, args.batch_size, device)
        predictions = [detect_positions(*score, args.span_threshold, args.gap_threshold) for score in scores]
        metrics = position_metrics(dev, predictions)
        key = (metrics["span"]["f1"] or 0, metrics["gap"]["f1"] or 0, -metrics["opened_positions_per_sentence"])
        if best is None or key > best[0]:
            best = (key, epoch)
            model.save(checkpoint, tokenizer)
            best_probe = next((score for score in scores if not score[0].over_limit), None)
        epoch_metrics.append({
            "epoch": epoch, "loss": running.item() / len(loader), "optimizer_updates": update_steps,
            "metrics": metrics, "grid": opening_grid(scores, dev),
        })
        write_json(args.out_dir / "dev_epochs.json", epoch_metrics)
        print(f"[DEV] epoch {epoch} {json.dumps(metrics)}", flush=True)

    del model, optimizer, batch, bio, gap, loss
    if gpu:
        torch.cuda.empty_cache()
    model, saved_tokenizer = SpanGapDetector.load(checkpoint, device)
    mapper = PhoBertInput(saved_tokenizer, args.max_length)
    probe = next((row for encoding, row in dev_examples if not encoding.over_limit), None)
    if probe is not None:
        reloaded = predict_batches(model, mapper, [(mapper.encode(probe["text"]), probe)], 1, device)[0]
        assert reloaded[0].ids == best_probe[0].ids
        for expected, actual in zip(best_probe[1:], reloaded[1:], strict=True):
            torch.testing.assert_close(torch.tensor(expected), torch.tensor(actual), atol=5e-5, rtol=1e-4)

    config = {
        "seed": args.seed, "limit": args.limit, "epochs": args.epochs, "batch_size": args.batch_size,
        "max_length": args.max_length, "span_threshold": args.span_threshold, "gap_threshold": args.gap_threshold,
        "k": args.k, "bio_class_weights": bio_weight.tolist(), "gap_positive_weight": args.gap_weight,
        "gap_loss_scale": args.gap_scale, "gap_positive_row_repeats": args.gap_repeat,
        "clean_sampling": "Keep all train rows that fit and shuffle. Repeat only rows with positive gaps.",
        "lr": args.lr, "warmup_steps": int(0.1 * steps), "word_segmentation": "PhoBERT vocabulary longest match, max 5 syllables",
        "checkpoint_selection": "Dev span F1 at fixed thresholds, then gap F1, then fewer opened positions.",
        "precision": "fp16 AMP" if gpu else "fp32",
    }
    manifest = {
        "config": config, "model": PHOBERT, "revision": REVISION, "tokenizer_revision": REVISION,
        "inputs_sha256": data_hashes, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device) if gpu else "cpu", "best_epoch": best[1],
        "optimizer_updates": update_steps,
        "train": {
            "rows": len(train_set), "over_limit": len(train_rows) - len(train_set),
            "clean_rows": sum(
                all(label == "O" for label in row["span_labels"]) and not any(row["gap_labels"])
                for _, row in train_set
            ),
            "token_positive": sum(sum(label != "O" for label in row["span_labels"]) for _, row in train_set),
            "token_total": sum(len(row["span_labels"]) for _, row in train_set),
            "gap_positive": sum(sum(row["gap_labels"]) for _, row in train_set),
            "gap_total": sum(len(row["gap_labels"]) for _, row in train_set),
            "gap_positive_rows": len(positives),
            "rows_per_epoch": len(runs),
        },
        "dev": {"rows": len(dev), "over_limit": sum(encoding.over_limit for encoding, _ in dev_examples)},
        "checkpoint_sha256": {p.name: file_sha256(p) for p in sorted(checkpoint.iterdir()) if p.is_file()},
        "checkpoint_reload_verified": probe is not None,
    }
    write_json(args.out_dir / "manifest.json", manifest)
    report = evaluate(args, model, mapper, device)
    report["elapsed_seconds"] = round(time.monotonic() - start_time, 2)
    write_json(args.out_dir / "report.json", report)
    print(f"[REPORT] {args.out_dir / 'report.json'}", flush=True)


def evaluate(args, model, mapper, device) -> dict:
    inputs = read_jsonl(args.data_dir / "select.inputs.jsonl")
    if args.limit:
        inputs = inputs[:args.limit]
    examples = [(mapper.encode(row["text"]), row) for row in inputs]
    scores = predict_batches(model, mapper, examples, args.batch_size, device)
    candidates = LocalCandidates(
        LocalRules.load(args.data_dir),
        MaskedFills(mapper.tokenizer, device, local_files_only=args.offline),
        args.k,
    )
    trace = []
    for row, score in zip(inputs, scores, strict=True):
        text = row["text"]
        positions = detect_positions(*score, args.span_threshold, args.gap_threshold)
        proposals = candidates.propose(text, [(0, len(text))], 0, score[0], positions)
        trace.append({**row, "encoder_over_limit": score[0].over_limit, "positions": proposals})
    write_jsonl(args.out_dir / "select_proposals.jsonl", trace)
    # Gold is read after generation. Neither the detector nor proposal sources can read it.
    identities = [(row["para_id"], row["sent_idx"], row["text"]) for row in inputs]
    labels = read_jsonl(args.data_dir / "select.detector.jsonl")[:len(inputs)]
    gold = read_jsonl(args.data_dir / "select.gold.jsonl")[:len(inputs)]
    for collection in (labels, gold):
        if identities != [(row["para_id"], row["sent_idx"], row["text"]) for row in collection]:
            raise ValueError("SELECT gold and inference identities differ")
    proposals = [row["positions"] for row in trace]
    return {
        "split": "VSEC SELECT", "limit": args.limit, "sentences": len(trace),
        "over_limit": sum(row["encoder_over_limit"] for row in trace),
        "span_threshold": args.span_threshold, "gap_threshold": args.gap_threshold,
        "detector": position_metrics(labels, proposals),
        "detector_grid": opening_grid(scores, labels),
        "candidate_recall": candidate_metrics(gold, labels, proposals, sorted({1, min(3, args.k), args.k})),
    }


def propose(args) -> None:
    torch.set_num_threads(args.threads)
    resources = ("train.gold.jsonl", "train_resources.json")
    verified_data(args.data_dir, resources)
    run = args.checkpoint.parent
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    for filename, checksum in manifest["checkpoint_sha256"].items():
        check_hash(args.checkpoint / filename, checksum)
    for filename in resources:
        check_hash(args.data_dir / filename, manifest["inputs_sha256"][filename])
    config = manifest["config"]
    device = torch.device(args.device)
    model, tokenizer = SpanGapDetector.load(args.checkpoint, device)
    mapper = PhoBertInput(tokenizer, config["max_length"])
    spans = split_sentences_with_spans(args.text)
    examples = [(mapper.encode(args.text[a:b]), {}) for a, b in spans]
    candidates = LocalCandidates(
        LocalRules.load(args.data_dir),
        MaskedFills(tokenizer, device, local_files_only=args.offline),
        config["k"],
    )
    span_threshold = config["span_threshold"] if args.span_threshold is None else args.span_threshold
    gap_threshold = config["gap_threshold"] if args.gap_threshold is None else args.gap_threshold
    output = {"text": args.text, "sentences": []}
    scores = predict_batches(model, mapper, examples, args.batch_size, device)
    for i, score in enumerate(scores):
        positions = detect_positions(*score, span_threshold, gap_threshold)
        output["sentences"].append({
            "sent_id": i, "sentence_span": spans[i], "encoder_over_limit": score[0].over_limit,
            "positions": candidates.propose(args.text, spans, i, score[0], positions),
        })
    if args.output:
        write_json(args.output, output)
    else:
        print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fit = subcommands.add_parser("train")
    infer = subcommands.add_parser("propose")
    for command in (fit, infer):
        command.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT)
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--offline", action="store_true")
        command.add_argument("--span-threshold", type=float, default=0.5 if command is fit else None)
        command.add_argument("--gap-threshold", type=float, default=0.5 if command is fit else None)
    fit.add_argument("--out-dir", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--limit", type=int, default=0, help="Smoke row limit for each split")
    fit.add_argument("--max-length", type=int, choices=range(8, 257), metavar="[8–256]", default=128)
    fit.add_argument("--lr", type=float, default=2e-5)
    fit.add_argument("--gap-weight", type=float, default=128.0)
    fit.add_argument("--gap-scale", type=float, default=1.0)
    fit.add_argument("--gap-repeat", type=int, choices=range(1, 33), metavar="[1–32]", default=8)
    fit.add_argument("--k", type=int, default=8)
    infer.add_argument("--checkpoint", required=True, type=Path)
    infer.add_argument("--text", required=True)
    infer.add_argument("--output", type=Path)
    args = parser.parse_args()
    (train if args.command == "train" else propose)(args)


if __name__ == "__main__":
    main()
