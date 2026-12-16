import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from peft import LoraConfig, TaskType, get_peft_model


# Configuration
MODEL_NAME = "vennify/t5-base-grammar-correction"

DATA_DIR = Path("data/processed/en")
OUTPUT_DIR = Path("outputs/finetuned/t5-base-grammar-lora-v1")

MAX_SOURCE_LENGTH = 256
MAX_TARGET_LENGTH = 256

EPOCHS = 5
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 1e-4
VALIDATION_RATIO = 0.10
SEED = 42


def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}"
                ) from exc

    return rows


def load_training_pairs():
    paragraphs = read_jsonl(DATA_DIR / "tune.paragraphs.jsonl")
    references = read_jsonl(DATA_DIR / "tune.references.jsonl")

    paragraph_by_id = {}

    for p in paragraphs:
        para_id = p["para_id"]
        if para_id in paragraph_by_id:
            raise ValueError(f"Duplicate paragraph ID: {para_id}")
        paragraph_by_id[para_id] = p

    reference_by_id = {}

    for r in references:
        para_id = r["para_id"]
        if para_id in reference_by_id:
            raise ValueError(f"Duplicate reference ID: {para_id}")
        reference_by_id[para_id] = r

    paragraph_ids = set(paragraph_by_id)
    reference_ids = set(reference_by_id)

    if paragraph_ids != reference_ids:
        missing = paragraph_ids - reference_ids
        extra = reference_ids - paragraph_ids
        raise ValueError(
            f"Paragraph/reference IDs do not match. "
            f"Missing references: {len(missing)}, "
            f"extra references: {len(extra)}"
        )

    pairs = []

    for para_id, p in paragraph_by_id.items():
        r = reference_by_id[para_id]

        source = p.get("text", "").strip()
        target = r.get("gold", "").strip()

        if not source or not target:
            raise ValueError(f"Empty source or target: {para_id}")

        essay_id = (
            r.get("essay_id")
            or p.get("essay_id")
            or para_id.rsplit("-p", 1)[0]
        )

        pairs.append({
            "para_id": para_id,
            "essay_id": essay_id,
            "source": "grammar: " + source,
            "target": target,
        })

    return pairs


def split_by_essay(pairs):
    by_essay = {}

    for pair in pairs:
        by_essay.setdefault(pair["essay_id"], []).append(pair)

    essay_ids = list(by_essay)

    if len(essay_ids) < 2:
        raise ValueError("Not enough essays for train/validation split.")

    random.Random(SEED).shuffle(essay_ids)

    val_count = max(
        1,
        round(len(essay_ids) * VALIDATION_RATIO)
    )

    val_essays = set(essay_ids[:val_count])

    train_pairs = [
        pair
        for pair in pairs
        if pair["essay_id"] not in val_essays
    ]

    val_pairs = [
        pair
        for pair in pairs
        if pair["essay_id"] in val_essays
    ]

    assert not (
        {p["essay_id"] for p in train_pairs}
        & {p["essay_id"] for p in val_pairs}
    )

    return train_pairs, val_pairs


class GrammarDataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.features = []
        self.source_truncated = 0
        self.target_truncated = 0

        for pair in pairs:
            source_length = len(
                tokenizer(
                    pair["source"],
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )

            target_length = len(
                tokenizer(
                    text_target=pair["target"],
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )

            if source_length > MAX_SOURCE_LENGTH:
                self.source_truncated += 1

            if target_length > MAX_TARGET_LENGTH:
                self.target_truncated += 1

            model_inputs = tokenizer(
                pair["source"],
                max_length=MAX_SOURCE_LENGTH,
                truncation=True,
            )

            labels = tokenizer(
                text_target=pair["target"],
                max_length=MAX_TARGET_LENGTH,
                truncation=True,
            )

            self.features.append({
                "input_ids": model_inputs["input_ids"],
                "attention_mask": model_inputs["attention_mask"],
                "labels": labels["input_ids"],
            })

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


def main():
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. "
            "This configuration expects your RTX 3050."
        )

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise RuntimeError(
            f"Output directory already contains files: {OUTPUT_DIR}\n"
            "Choose a new OUTPUT_DIR rather than overwriting it."
        )

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    print("GPU:", torch.cuda.get_device_name(0))
    free_vram, total_vram = torch.cuda.mem_get_info()
    print(
        f"Free VRAM: {free_vram / 1024**3:.2f} / "
        f"{total_vram / 1024**3:.2f} GB"
    )

    print("\nLoading teammate's training data...")
    pairs = load_training_pairs()
    train_pairs, val_pairs = split_by_essay(pairs)

    print("Total pairs:", len(pairs))
    print("Train pairs:", len(train_pairs))
    print("Validation pairs:", len(val_pairs))
    print(
        "Train essays:",
        len({p["essay_id"] for p in train_pairs})
    )
    print(
        "Validation essays:",
        len({p["essay_id"] for p in val_pairs})
    )

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = GrammarDataset(train_pairs, tokenizer)
    val_dataset = GrammarDataset(val_pairs, tokenizer)

    print(
        "Train source truncations:",
        train_dataset.source_truncated
    )
    print(
        "Train target truncations:",
        train_dataset.target_truncated
    )
    print(
        "Validation source truncations:",
        val_dataset.source_truncated
    )
    print(
        "Validation target truncations:",
        val_dataset.target_truncated
    )

    print("\nLoading pretrained T5 in FP16...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    )

    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q", "v"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR),

        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,

        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_steps=10,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        max_grad_norm=1.0,

        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
        use_cache=False,

        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,

        logging_strategy="steps",
        logging_steps=10,
        report_to="none",

        dataloader_num_workers=0,
        dataloader_pin_memory=True,

        seed=SEED,
        data_seed=SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    print("\nStarting LoRA fine-tuning...")
    train_result = trainer.train()

    print("\nSaving best adapter...")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    trainer.save_state()

    metadata = {
        "base_model": MODEL_NAME,
        "method": "LoRA",
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q", "v"],
        "train_pairs": len(train_pairs),
        "validation_pairs": len(val_pairs),
        "train_essays": len({
            p["essay_id"] for p in train_pairs
        }),
        "validation_essays": len({
            p["essay_id"] for p in val_pairs
        }),
        "max_source_length": MAX_SOURCE_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_metrics": train_result.metrics,
    }

    with (OUTPUT_DIR / "training_info.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

    print("\nFine-tuning completed.")
    print("Best validation loss:", trainer.state.best_metric)
    print("Saved adapter:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
