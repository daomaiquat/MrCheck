# -*- coding: utf-8 -*-
"""
scripts/generate_lora_sentences.py: run T5 SENTENCE BY SENTENCE on FINAL, base vs LoRA.

Answers one question: does the LoRA adapter help when used the way the pipeline uses T5
(split each paragraph into sentences, correct each sentence, put the paragraph back together)?

Two passes over the same sentences, same settings:
    base_sent  vennify/t5-base-grammar-correction                (should land close to our_B = 0.4312)
    lora_sent  vennify + outputs/finetuned/t5-base-grammar-lora-v1 (adapter merged into the weights)
Top-1 beam per sentence (= run B). No selection layer, no tau.

Input : data/processed/en/final.paragraphs.jsonl  (the exported data: para_id, text, sent_spans)
Output: outputs/evaluation/t5_lora_v1_sent/
          final.base_sent.jsonl   final.lora_sent.jsonl   (para_id, text)       -> send these two back
          final.base_sent.sentences.jsonl  final.lora_sent.sentences.jsonl  (per-sentence detail)
          manifest.json

Run from the repo root, on a GPU (torch, transformers, peft installed):
    python scripts/generate_lora_sentences.py --limit 3      # quick test: 3 paragraphs
    python scripts/generate_lora_sentences.py                # full FINAL (810 paragraphs, ~2.2k sentences)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "vennify/t5-base-grammar-correction"
ADAPTER = ROOT / "outputs" / "finetuned" / "t5-base-grammar-lora-v1"
DATA = ROOT / "data" / "processed" / "en" / "final.paragraphs.jsonl"
OUT_DIR = ROOT / "outputs" / "evaluation" / "t5_lora_v1_sent"

PREFIX = "grammar: "          # same prefix as training (finetune_t5_lora.py) and as run B
NUM_BEAMS = 5
MAX_INPUT_TOKENS = 256        # longer sentences are kept unchanged (same rule as run B)

_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?%)\]}])")


def normalize_output(text: str) -> str:
    """Same output normalisation as run B (common/candidate_pool.normalize_output, default flags)."""
    return _SPACE_BEFORE_PUNCT.sub(r"\1", _SPACES.sub(" ", text).strip())


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_model(use_adapter: bool, device: str, fp16: bool):
    dtype = torch.float16 if fp16 else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    if use_adapter:
        from peft import PeftModel

        if not (ADAPTER / "adapter_config.json").exists():
            raise FileNotFoundError(f"adapter not found: {ADAPTER}")
        model = PeftModel.from_pretrained(model, str(ADAPTER))
        model = model.merge_and_unload()   # plain T5 with the LoRA weights folded in
    return model.to(device).eval()


@torch.inference_mode()
def correct(sentences, model, tok, device, batch_size):
    """Top-1 beam for each sentence. Returns (outputs, n_too_long)."""
    lengths = [len(tok(PREFIX + s)["input_ids"]) for s in sentences]
    outputs = list(sentences)                       # default: unchanged
    idx = sorted((i for i, n in enumerate(lengths) if n <= MAX_INPUT_TOKENS), key=lambda i: lengths[i])
    t0 = time.time()
    for b in range(0, len(idx), batch_size):
        chunk = idx[b:b + batch_size]
        enc = tok([PREFIX + sentences[i] for i in chunk], return_tensors="pt", padding=True).to(device)
        max_new = min(512, int(enc["input_ids"].shape[1] * 1.5) + 20)
        gen = model.generate(**enc, num_beams=NUM_BEAMS, num_return_sequences=1,
                             max_new_tokens=max_new, early_stopping=True)
        for i, text in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
            outputs[i] = normalize_output(text)
        done = min(b + batch_size, len(idx))
        if (b // batch_size) % 10 == 0 or done == len(idx):
            print(f"  {done}/{len(idx)} sentences  ({time.time() - t0:.0f}s)", flush=True)
    return outputs, len(sentences) - len(idx)


def merge(text, spans, choices):
    out, pos = [], 0
    for (s, e), c in zip(spans, choices):
        out.append(text[pos:s])
        out.append(c)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description="T5 sentence by sentence on FINAL: base vs LoRA")
    ap.add_argument("--limit", type=int, default=None, help="only the first N paragraphs (testing)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fp16", action="store_true", help="half precision (faster, T5 may be unstable)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, this will be slow.")
    paras = read_jsonl(DATA)
    if args.limit:
        paras = paras[: args.limit]
    if paras and "-p" not in paras[0]["para_id"]:
        raise SystemExit(f"{DATA} is not the exported data (para_id {paras[0]['para_id']!r}). "
                         "Put the 4 exported files in data/processed/en first.")

    sents, where = [], []
    for p in paras:
        for k, (s, e) in enumerate(p["sent_spans"]):
            sents.append(p["text"][s:e])
            where.append((p["para_id"], k))
    print(f"{len(paras)} paragraphs, {len(sents)} sentences, device={device}, fp16={args.fp16}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"base_model": BASE_MODEL, "adapter": str(ADAPTER.relative_to(ROOT)), "data": str(DATA.relative_to(ROOT)),
                "prefix": PREFIX, "num_beams": NUM_BEAMS, "top": 1, "max_input_tokens": MAX_INPUT_TOKENS,
                "batch_size": args.batch_size, "fp16": args.fp16, "paragraphs": len(paras),
                "sentences": len(sents), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "systems": {}}

    results = {}
    for name, use_adapter in (("base_sent", False), ("lora_sent", True)):
        print(f"\n[{name}] loading model (adapter={use_adapter})...")
        t0 = time.time()
        model = load_model(use_adapter, device, args.fp16)
        outs, too_long = correct(sents, model, tok, device, args.batch_size)
        results[name] = outs
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        by_para = {}
        for (pid, k), o in zip(where, outs):
            by_para.setdefault(pid, []).append(o)
        rows = [{"para_id": p["para_id"],
                 "text": merge(p["text"], [tuple(x) for x in p["sent_spans"]], by_para.get(p["para_id"], []))}
                for p in paras]
        write_jsonl(OUT_DIR / f"final.{name}.jsonl", rows)
        write_jsonl(OUT_DIR / f"final.{name}.sentences.jsonl",
                    [{"para_id": pid, "sent_id": k, "source_text": s, "candidate_text": o,
                      "gen_source": name, "beam_rank": 0} for (pid, k), s, o in zip(where, sents, outs)])
        changed = sum(o != s for o, s in zip(outs, sents))
        manifest["systems"][name] = {"sentences_changed": changed, "too_long_kept": too_long,
                                     "seconds": round(time.time() - t0, 1)}
        print(f"[{name}] changed {changed}/{len(sents)} sentences, {too_long} too long (kept), "
              f"{time.time() - t0:.0f}s")

    diff = sum(a != b for a, b in zip(results["base_sent"], results["lora_sent"]))
    manifest["sentences_different_base_vs_lora"] = diff
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nbase vs lora: {diff}/{len(sents)} sentences differ")
    if diff == 0:
        print("WARNING: LoRA gave exactly the same output as base. Check that the adapter was loaded.")
    print(f"Saved to {OUT_DIR}\nSend back: final.base_sent.jsonl, final.lora_sent.jsonl, manifest.json")


if __name__ == "__main__":
    main()
