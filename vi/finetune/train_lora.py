"""Fine-tune bmd1905/vietnamese-correction-v2 with LoRA (peft) for Vietnamese grammar correction.

Implements Plan V.4 / Week-2 handoff:
- Warm-starts from ``bmd1905/vietnamese-correction-v2`` (MBartForConditionalGeneration)
  at a pinned revision and verifies requested ``target_modules`` against the loaded
  model architecture before wrapping with PEFT LoRA.
- Reads ``text -> target`` NFC pairs, blocks hold-out templates (G4/G5) and FINAL/locked
  inputs, masks label padding tokens with ``-100``, and logs truncation statistics.
- Supports ``--max-steps`` for CPU smoke-testing and ``--fp16`` for Kaggle T4 / Colab GPU.
- Saves PEFT adapter, tokenizer, step-level training loss log, summary, and
  reproducibility manifest via ``common.manifest.make_manifest``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from common.manifest import make_manifest, write_json
from common.text_normalizer import normalize_nfc
from vi.data.grammar_split_guard import check_experiment_path, is_holdout_template

DEFAULT_MODEL_ID = "bmd1905/vietnamese-correction-v2"
DEFAULT_REVISION = "a3d342348d39d87622aa58aabd07de38ade8c17b"


@dataclass(frozen=True)
class TrainPair:
    """Single NFC-normalized seq2seq training pair."""

    source: str
    target: str
    template: str
    origin: str


def _parse_target_modules(raw: Sequence[str] | str) -> list[str]:
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        items = []
        for entry in raw:
            items.extend(part.strip() for part in str(entry).split(",") if part.strip())
    if not items:
        raise ValueError("target_modules must be non-empty")
    return list(dict.fromkeys(items))


def load_finetune_pairs(
    jsonl_path: str | Path,
    *,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[TrainPair]:
    """Load ``text -> target`` pairs from JSONL while blocking hold-out/FINAL leaks."""
    path = Path(jsonl_path)
    check_experiment_path(path)
    if path.stem.casefold() == "vgec_probe_decision" or path.resolve().stem.casefold() == "vgec_probe_decision":
        raise ValueError(f"Refusing to train on VGEC decision input: {path}")
    pairs: list[TrainPair] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            split = str(obj.get("split", "")).strip().casefold()
            origin = str(obj.get("origin", ""))
            template = str(obj.get("template", "unknown"))

            if split not in {"", "train"} or any(
                marker in origin.casefold() for marker in ("holdout", "hold_out", "locked", "vgec")
            ):
                raise ValueError(
                    f"Refusing to train on FINAL/hold-out record at line {line_no} ({origin!r})"
                )
            if is_holdout_template(template):
                raise ValueError(
                    f"Refusing to train on hold-out template {template!r} at line {line_no}"
                )

            source = normalize_nfc(str(obj["text"])).strip()
            target = normalize_nfc(str(obj["target"])).strip()
            if not source or not target:
                continue
            pairs.append(TrainPair(source=source, target=target, template=template, origin=origin))

    if not pairs:
        raise ValueError(f"No valid training pairs found in {path}")

    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        rng = random.Random(seed)
        indices = list(range(len(pairs)))
        rng.shuffle(indices)
        pairs = [pairs[i] for i in indices[:max_samples]]

    return pairs


def verify_target_modules(model: Any, target_modules: Sequence[str]) -> list[str]:
    """Verify every requested LoRA target module exists as an nn.Linear leaf in ``model``."""
    import torch

    linear_leaves = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    missing = [name for name in target_modules if name not in linear_leaves]
    if missing:
        raise ValueError(
            f"Requested target_modules {missing} not found in model Linear leaves: {sorted(linear_leaves)}"
        )
    return sorted(linear_leaves)


def tokenize_pairs(
    pairs: Sequence[TrainPair],
    tokenizer: Any,
    *,
    max_source_len: int = 160,
    max_target_len: int = 160,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Tokenize seq2seq pairs and count inputs/targets truncated by length limits."""
    encoded_items: list[dict[str, list[int]]] = []
    truncated_inputs = 0
    truncated_targets = 0
    max_obs_in = 0
    max_obs_tgt = 0

    for pair in pairs:
        full_in_len = len(tokenizer(pair.source, truncation=False)["input_ids"])
        full_tgt_len = len(tokenizer(text_target=pair.target, truncation=False)["input_ids"])
        max_obs_in = max(max_obs_in, full_in_len)
        max_obs_tgt = max(max_obs_tgt, full_tgt_len)
        if full_in_len > max_source_len:
            truncated_inputs += 1
        if full_tgt_len > max_target_len:
            truncated_targets += 1

        src_enc = tokenizer(pair.source, truncation=True, max_length=max_source_len)
        tgt_enc = tokenizer(text_target=pair.target, truncation=True, max_length=max_target_len)
        encoded_items.append(
            {
                "input_ids": list(src_enc["input_ids"]),
                "attention_mask": list(src_enc["attention_mask"]),
                "labels": list(tgt_enc["input_ids"]),
            }
        )

    stats = {
        "total_pairs": len(pairs),
        "truncated_inputs": truncated_inputs,
        "truncated_targets": truncated_targets,
        "max_observed_input_tokens": max_obs_in,
        "max_observed_target_tokens": max_obs_tgt,
    }
    return encoded_items, stats


def collate_seq2seq_batch(
    features: Sequence[dict[str, list[int]]],
    pad_token_id: int,
) -> dict[str, Any]:
    """Pad batch tensors dynamically and mask padding label positions with ``-100``."""
    import torch

    max_in = max(len(item["input_ids"]) for item in features)
    max_lbl = max(len(item["labels"]) for item in features)

    input_ids = []
    attention_mask = []
    labels = []
    for item in features:
        in_pad = max_in - len(item["input_ids"])
        lbl_pad = max_lbl - len(item["labels"])
        input_ids.append(item["input_ids"] + [pad_token_id] * in_pad)
        attention_mask.append(item["attention_mask"] + [0] * in_pad)
        labels.append(item["labels"] + [-100] * lbl_pad)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return requested


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extra_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("peft", "accelerate"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def train_lora(
    *,
    train_file: str | Path,
    output_dir: str | Path,
    model_path: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    lr: float = 2e-4,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 1,
    max_source_len: int = 160,
    max_target_len: int = 160,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
    seed: int = 42,
    max_steps: int | None = None,
    max_samples: int | None = None,
    device: str = "auto",
    fp16: bool = False,
    local_files_only: bool = False,
    log_every: int = 1,
) -> dict[str, Any]:
    """Train a LoRA adapter on ``train_file`` and save adapter + logs + manifest."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    _set_seed(seed)
    resolved_device = _resolve_device(device)
    use_fp16 = bool(fp16 and resolved_device == "cuda")
    if resolved_device == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    modules_list = _parse_target_modules(target_modules)
    pairs = load_finetune_pairs(train_file, max_samples=max_samples, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, revision=revision, local_files_only=local_files_only
    )
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, revision=revision, local_files_only=local_files_only
    )
    linear_leaves = verify_target_modules(base_model, modules_list)
    actual_revision = revision or getattr(base_model.config, "_commit_hash", None)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=modules_list,
        bias="none",
    )
    model = get_peft_model(base_model, lora_config).to(resolved_device)
    trainable_params, total_params = model.get_nb_trainable_parameters()

    encoded_data, tok_stats = tokenize_pairs(
        pairs, tokenizer, max_source_len=max_source_len, max_target_len=max_target_len
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    steps_per_epoch = max(1, math.ceil(len(encoded_data) / max(1, batch_size * grad_accum)))
    total_opt_steps = max_steps if max_steps is not None else steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * 0.06)) if total_opt_steps > 5 else 0

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"

    model.train()
    opt_step = 0
    micro_step = 0
    accum_loss = 0.0
    loss_history: list[dict[str, Any]] = []
    rng = random.Random(seed)
    t0 = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, epochs + 1):
        order = list(range(len(encoded_data)))
        rng.shuffle(order)
        for batch_start in range(0, len(order), batch_size):
            if max_steps is not None and opt_step >= max_steps:
                break
            batch_indices = order[batch_start : batch_start + batch_size]
            batch = collate_seq2seq_batch([encoded_data[i] for i in batch_indices], pad_id)
            batch = {k: v.to(resolved_device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            accum_loss += float(loss.detach().cpu())
            micro_step += 1

            is_epoch_end = batch_start + batch_size >= len(order)
            if micro_step % grad_accum == 0 or is_epoch_end:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                entry = {
                    "step": opt_step,
                    "epoch": epoch,
                    "loss": round(accum_loss, 6),
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                loss_history.append(entry)
                if opt_step % max(1, log_every) == 0 or opt_step == total_opt_steps:
                    print(json.dumps(entry, ensure_ascii=False), flush=True)
                accum_loss = 0.0

        if max_steps is not None and opt_step >= max_steps:
            break

    elapsed = round(time.perf_counter() - t0, 2)
    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    with log_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in loss_history:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "model_id": model_path,
        "revision": actual_revision,
        "model_type": getattr(base_model.config, "model_type", "unknown"),
        "linear_leaf_names": linear_leaves,
        "target_modules": modules_list,
        "device": resolved_device,
        "fp16": use_fp16,
        "seed": seed,
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "lr": lr,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_steps_requested": max_steps,
        "optimizer_steps": opt_step,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "train_loss_first": loss_history[0]["loss"] if loss_history else None,
        "train_loss_last": loss_history[-1]["loss"] if loss_history else None,
        "train_loss_mean": round(sum(x["loss"] for x in loss_history) / max(1, len(loss_history)), 6),
        "elapsed_sec": elapsed,
        "adapter_dir": str(adapter_dir),
        **tok_stats,
    }
    write_json(out / "train_summary.json", summary)

    manifest = make_manifest(
        run="vi_week2_lora_train",
        seed=seed,
        inputs=[str(train_file)],
        models={
            model_path: {
                "revision": actual_revision,
                "path": str(adapter_dir),
                "tokenizer_revision": actual_revision,
            }
        },
        config={
            "r": r,
            "alpha": alpha,
            "dropout": dropout,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_source_len": max_source_len,
            "max_target_len": max_target_len,
            "target_modules": modules_list,
            "max_steps": max_steps,
            "max_samples": max_samples,
            "device": resolved_device,
            "fp16": use_fp16,
        },
    )
    manifest["libraries"].update(_extra_library_versions())
    write_json(out / "manifest.json", manifest)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default="data_vi/wiki_grammar_finetune_train.jsonl")
    parser.add_argument("--output-dir", default="runs/vi/week2_lora/train_smoke")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-source-len", type=int, default=160)
    parser.add_argument("--max-target-len", type=int, default=160)
    parser.add_argument("--target-modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--log-every", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = train_lora(
        train_file=args.train_file,
        output_dir=args.output_dir,
        model_path=args.model_path,
        revision=args.revision,
        r=args.r,
        alpha=args.alpha,
        dropout=args.dropout,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        target_modules=args.target_modules,
        seed=args.seed,
        max_steps=args.max_steps,
        max_samples=args.max_samples,
        device=args.device,
        fp16=args.fp16,
        local_files_only=args.local_files_only,
        log_every=args.log_every,
    )
    print("Training summary:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
