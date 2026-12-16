import json
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "vennify/t5-base-grammar-correction"
ADAPTER = ROOT / "outputs/finetuned/t5-base-grammar-lora-v1"
DATA_DIR = ROOT / "data/processed/en"
OUTPUT_DIR = ROOT / "outputs/evaluation/t5_lora_v1"

PARAGRAPHS_FILE = DATA_DIR / "final.paragraphs.jsonl"
REFERENCES_FILE = DATA_DIR / "final.references.jsonl"

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalize(text):
    return " ".join(text.split())

def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def generate(model, tokenizer, source, device):
    inputs = tokenizer(
        "grammar: " + source,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    ).to(device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=5,
            early_stopping=True,
        )

    return normalize(tokenizer.decode(
        output[0],
        skip_special_tokens=True,
    ))

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not ADAPTER.exists():
        raise FileNotFoundError(f"Adapter not found: {ADAPTER}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    paragraphs = load_jsonl(PARAGRAPHS_FILE)
    references = load_jsonl(REFERENCES_FILE)

    reference_map = {
        row["para_id"]: normalize(row["gold"])
        for row in references
    }

    pairs = []
    for row in paragraphs:
        para_id = row["para_id"]
        if para_id not in reference_map:
            raise ValueError(f"Missing reference: {para_id}")

        pairs.append({
            "para_id": para_id,
            "source": normalize(row["text"]),
            "gold": reference_map[para_id],
        })

    if len(pairs) != len(reference_map):
        raise ValueError("Paragraph/reference counts do not match.")

    if len({x["para_id"] for x in pairs}) != len(pairs):
        raise ValueError("Duplicate paragraph IDs.")

    print(f"Evaluation paragraphs: {len(pairs)}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
    )

    print("Loading base T5...")
    base = AutoModelForSeq2SeqLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        local_files_only=True,
    ).to("cuda")

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()

    base_results = []
    tuned_results = []

    for i, item in enumerate(pairs, 1):
        source = item["source"]

        with model.disable_adapter():
            base_prediction = generate(model, tokenizer, source, "cuda")

        tuned_prediction = generate(model, tokenizer, source, "cuda")

        base_results.append({
            **item,
            "prediction": base_prediction,
        })

        tuned_results.append({
            **item,
            "prediction": tuned_prediction,
        })

        if i % 25 == 0 or i == len(pairs):
            print(f"Evaluated {i}/{len(pairs)} paragraphs", flush=True)

    write_jsonl(OUTPUT_DIR / "base_predictions.jsonl", base_results)
    write_jsonl(OUTPUT_DIR / "tuned_predictions.jsonl", tuned_results)

    text_files = {
        "source.txt": [x["source"] for x in base_results],
        "gold.txt": [x["gold"] for x in base_results],
        "base.txt": [x["prediction"] for x in base_results],
        "tuned.txt": [x["prediction"] for x in tuned_results],
    }

    for filename, lines in text_files.items():
        (OUTPUT_DIR / filename).write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

    base_changed = sum(
        x["source"] != x["prediction"] for x in base_results
    )
    tuned_changed = sum(
        x["source"] != x["prediction"] for x in tuned_results
    )
    different = sum(
        b["prediction"] != t["prediction"]
        for b, t in zip(base_results, tuned_results)
    )

    print("\nGeneration completed.")
    print(f"Base changed paragraphs: {base_changed}/{len(pairs)}")
    print(f"Tuned changed paragraphs: {tuned_changed}/{len(pairs)}")
    print(f"Different predictions: {different}/{len(pairs)}")
    print(f"Results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
