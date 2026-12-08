"""Train GECToR for the agreed update budget with resumable checkpoints."""

import argparse
from array import array
import json
from pathlib import Path
from time import monotonic

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from common.manifest import file_sha256, write_json
from vi.finetune.train_gector import (
    DEFAULT_MODEL, PHOBERT_REVISION, GectorTwoHead, head_parameters, load_tag_vocab, save_checkpoint,
    set_encoder_frozen, two_head_loss, warmup_linear,
)

from .editing import WindowCollator
from .protocol import DATA_FILES, DATA_REVISION, RUN_DIR

TRAIN_STEPS = 105_000


class TrainingWindows(Dataset):
    def __init__(self, path):
        self.path = path
        self.offsets = array("Q")
        with path.open("rb") as stream:
            position = 0
            for line in stream:
                self.offsets.append(position)
                position += len(line)
        self.stream = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self.stream is None:
            self.stream = self.path.open("rb")
        self.stream.seek(self.offsets[index])
        return json.loads(self.stream.readline())


class OpenEncoder(TrainerCallback):
    def __init__(self, cold_steps):
        self.cold_steps = cold_steps

    def on_train_begin(self, args, state, control, **kwargs):
        set_encoder_frozen(kwargs["model"], state.global_step < self.cold_steps)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.cold_steps:
            set_encoder_frozen(kwargs["model"], False)


class StopAfterTime(TrainerCallback):
    def __init__(self, hours):
        self.deadline = monotonic() + hours * 3600

    def on_step_end(self, args, state, control, **kwargs):
        if monotonic() >= self.deadline:
            control.should_save = True
            control.should_training_stop = True
        return control


class CorrectionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(inputs["input_ids"], inputs["attention_mask"], inputs["first_idx"])
        loss, _, _ = two_head_loss(*outputs, inputs["detect_ids"], inputs["tag_ids"])
        if loss is None or not torch.isfinite(loss):
            raise ValueError("GECToR training batch has no finite loss")
        return (loss, outputs) if return_outputs else loss


def schedule(optimizer, cold_steps, steps):
    joint_steps = steps - cold_steps
    warmup = min(300, joint_steps - 1)

    def heads(step):
        return 10.0 if step < cold_steps else warmup_linear(step - cold_steps, warmup, joint_steps)

    def encoder(step):
        return 0.0 if step < cold_steps else warmup_linear(step - cold_steps, warmup, joint_steps)

    return LambdaLR(optimizer, [heads, encoder])


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this 105,000-update run")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU with CUDA_VISIBLE_DEVICES=0 for reproducible batching")
    prepared = args.prepared.resolve()
    source = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    tags = prepared / "train_windows.jsonl"
    if (
        source["dataset_revision"] != DATA_REVISION
        or source["train_csv_sha256"] != DATA_FILES["train"][2]
        or source["counts"]["rows"] != DATA_FILES["train"][1]
        or source.get("bart_clean_up_tokenization_spaces") is not True
        or source["train_windows_sha256"] != file_sha256(tags)
    ):
        raise ValueError("Prepared data must match all published bmd1905-v2 training rows")
    train_set = TrainingWindows(tags)
    labels, label_to_id = load_tag_vocab(prepared / "tag_vocab.json")
    if len(train_set) != source["counts"]["windows"] or len(labels) != source["num_labels"]:
        raise ValueError("Prepared window or label count differs from the manifest")

    set_seed(args.seed)
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    completed = output / "model.pt"
    if completed.exists():
        raise FileExistsError(f"Completed checkpoint already exists at {completed}")
    effective_batch = args.micro_batch * args.grad_accum
    cold_steps = -(-len(train_set) // effective_batch)
    if cold_steps >= TRAIN_STEPS:
        raise ValueError("Increase the effective batch so the budget covers more than one epoch")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    fp16 = args.fp16 and not bf16
    config = {
        "dataset": source,
        "tag_vocab_sha256": file_sha256(prepared / "tag_vocab.json"),
        "model": DEFAULT_MODEL, "revision": PHOBERT_REVISION,
        "seed": args.seed, "max_len": source["gec_window"], "punct_mode": "keep",
        "max_rounds": 5, "tau_detect": 0.5, "tag_decision": "argmax_including_keep",
        "loss": "unweighted detect cross-entropy plus unweighted edit-tag cross-entropy",
        "max_steps": TRAIN_STEPS, "cold_steps": cold_steps,
        "micro_batch": args.micro_batch, "grad_accum": args.grad_accum,
        "precision": "bf16" if bf16 else ("fp16" if fp16 else "fp32"),
    }
    manifest = output / "train_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume settings differ from the existing training manifest")
    else:
        write_json(manifest, config)

    if args.phobert_tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=PHOBERT_REVISION)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.phobert_tokenizer, local_files_only=True)
    model = GectorTwoHead(AutoModel.from_pretrained(DEFAULT_MODEL, revision=PHOBERT_REVISION), len(labels))
    if len(tokenizer) != model.encoder.config.vocab_size:
        raise ValueError("PhoBERT tokenizer and pretrained encoder vocabulary sizes differ")
    optimizer = AdamW([
        {"params": head_parameters(model), "lr": 1e-4},
        {"params": list(model.encoder.parameters()), "lr": 2e-5},
    ], weight_decay=0.01)
    callbacks = [OpenEncoder(cold_steps)]
    if args.stop_after_hours is not None:
        callbacks.append(StopAfterTime(args.stop_after_hours))
    trainer = CorrectionTrainer(
        model=model,
        train_dataset=train_set,
        data_collator=WindowCollator(tokenizer, label_to_id, config["max_len"]),
        args=TrainingArguments(
            output_dir=str(output), max_steps=TRAIN_STEPS,
            per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=args.grad_accum,
            bf16=bf16, fp16=fp16, max_grad_norm=0.0, seed=args.seed, remove_unused_columns=False,
            eval_strategy="no", logging_steps=100, save_steps=args.save_steps, save_total_limit=2,
            report_to="none",
        ),
        callbacks=callbacks,
        optimizers=(optimizer, schedule(optimizer, cold_steps, TRAIN_STEPS)),
    )
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(output)))
    write_json(output / "training_progress.json", {
        "completed_steps": trainer.state.global_step,
        "target_steps": TRAIN_STEPS,
        "last_checkpoint": get_last_checkpoint(str(output)),
    })
    if trainer.state.global_step != TRAIN_STEPS:
        if args.stop_after_hours is None:
            raise RuntimeError(f"Expected {TRAIN_STEPS} updates, finished {trainer.state.global_step}")
        print(f"Saved progress at {trainer.state.global_step}/{TRAIN_STEPS}; resume from the same data")
        return
    save_checkpoint(output, model, labels, {**config, "step": trainer.state.global_step}, tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=RUN_DIR / "prepared")
    parser.add_argument("--out-dir", type=Path, default=RUN_DIR / "gector")
    parser.add_argument("--phobert-tokenizer", type=Path)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=2000)
    parser.add_argument("--stop-after-hours", type=float, help="Save and exit before a Kaggle session limit")
    parser.add_argument("--fp16", action="store_true",
                        help="Mixed-precision AMP for GPUs without bf16 support, e.g. Kaggle T4")
    args = parser.parse_args()
    if min(args.micro_batch, args.grad_accum, args.save_steps) < 1:
        parser.error("batch size, accumulation and save frequency must be positive")
    if args.stop_after_hours is not None and args.stop_after_hours <= 0:
        parser.error("--stop-after-hours must be positive")
    train(args)


if __name__ == "__main__":
    main()
