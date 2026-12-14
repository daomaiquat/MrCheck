import json
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.sentence_splitter import split_sentences
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "vennify/t5-base-grammar-correction"
ADAPTER = "outputs/finetuned/t5-base-grammar-lora-v1"
DATA = Path("data/processed/en/final.paragraphs.jsonl")

with DATA.open(encoding="utf-8") as f:
    paragraphs = [json.loads(line) for line in f if line.strip()]

samples = []

for p in paragraphs:
    text = p["text"]
    for start, end in split_sentences(text):
        sentence = text[start:end].strip()
        if 30 <= len(sentence) <= 350:
            samples.append(sentence)
        if len(samples) >= 8:
            break
    if len(samples) >= 8:
        break

if not samples:
    raise RuntimeError("No suitable sentences found.")

device = "cuda"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)

print("Loading base T5...")
base = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    local_files_only=True,
).to(device)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

def generate(text):
    inputs = tokenizer(
        "grammar: " + text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=5,
            early_stopping=True,
        )

    return tokenizer.decode(
        output[0],
        skip_special_tokens=True,
    )

for i, sentence in enumerate(samples, 1):
    with model.disable_adapter():
        base_output = generate(sentence)

    tuned_output = generate(sentence)

    print(f"\n{'=' * 70}")
    print(f"SAMPLE {i}")
    print("SOURCE:", sentence)
    print("BASE:  ", base_output)
    print("TUNED: ", tuned_output)

print("\nComparison completed.")
