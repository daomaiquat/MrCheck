"""Save predictions without reading gold. Single-sentence latency is measured."""
from collections import Counter
from pathlib import Path
import json
import re
import time
import unicodedata

from .contracts import (ROOT, environment, journal, load_inputs, models, now,
                        sha256, write_json)


def prepare_text(text, spec):
    if spec["preprocessing"] == "nfc_whitespace":
        text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    return spec["prefix"] + text


def generation_config(spec, n_tokens):
    result = {"do_sample": False, "num_beams": spec["num_beams"],
              "num_return_sequences": 1, "length_penalty": 1.0}
    if spec["num_beams"] > 1:
        result["early_stopping"] = True
    if "max_length" in spec:
        result["max_length"] = spec["max_length"]
    elif "output_ratio" in spec:
        result["max_new_tokens"] = int(n_tokens * spec["output_ratio"]) + spec["output_offset"]
    else:
        result["max_new_tokens"] = spec["max_new_tokens"]
    return result


def output_details(ids, *, decoder_start_token_id, eos_token_id, pad_token_id, budget):
    """Count generated tokens excluding decoder start and padding after EOS."""
    values = list(ids)
    if values and values[0] == decoder_start_token_id:
        values = values[1:]
    eos = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or [])
    at = next((i for i, value in enumerate(values) if value in eos), None)
    if at is not None:
        values = values[:at + 1]
    elif pad_token_id not in eos:
        while values and values[-1] == pad_token_id:
            values.pop()
    return {"output_tokens": len(values), "eos": at is not None,
            "hit_output_cap": len(values) >= budget}


class Seq2SeqRunner:
    def __init__(self, spec, model_path, device, dtype):
        import torch
        from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
        self.torch, self.device = torch, device
        # These ViT5 checkpoints publish BPE tokenizers, whereas transformers 5's
        # T5Tokenizer constructor assumes Unigram. Load the published tokenizer
        # JSON directly instead of rebuilding or changing its vocabulary.
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            model_input_names=["input_ids", "attention_mask"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            dtype=getattr(torch, dtype)).to(device).eval()
        self.spec = spec
        self.generation_defaults = self.model.generation_config.to_dict()
        self.last_latency = None

    def verify_tokenizer(self, model_path, rows):
        import sentencepiece as spm
        processor = spm.SentencePieceProcessor(model_file=str(Path(model_path) / "spiece.model"))
        for row in rows[:6]:
            text = prepare_text(row["text"], self.spec)
            expected = processor.encode(text) + [self.tokenizer.eos_token_id]
            if self.tokenizer(text)["input_ids"] != expected:
                raise ValueError("Published fast tokenizer differs from checkpoint SentencePiece")

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def predict(self, text):
        """No truncation, no post-correction guard or gold-based output selection."""
        prepared = prepare_text(text, self.spec)
        row = {"model_input": prepared, "raw_output": None, "prediction": text,
               "status": "ok", "error": None, "input_tokens": None,
               "output_tokens": None, "eos": None, "hit_output_cap": None,
               "latency_seconds": None, "generation": None}
        self.sync()
        start = time.perf_counter()
        try:
            encoded = self.tokenizer(prepared, return_tensors="pt", truncation=False)
            n_tokens = int(encoded["input_ids"].shape[1])
            row["input_tokens"] = n_tokens
            if n_tokens > self.spec["max_input_tokens"]:
                row.update(status="too_long", error="input_token_limit; original fallback")
                return row
            config = generation_config(self.spec, n_tokens)
            row["generation"] = config
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with self.torch.inference_mode():
                output = self.model.generate(**encoded, **config)
            ids = output[0].tolist()
            budget = config.get("max_new_tokens", config.get("max_length", 0) - 1)
            row.update(output_details(ids,
                decoder_start_token_id=self.model.generation_config.decoder_start_token_id,
                eos_token_id=self.model.generation_config.eos_token_id,
                pad_token_id=self.model.generation_config.pad_token_id, budget=budget))
            raw = self.tokenizer.decode(output[0], skip_special_tokens=True)
            row["raw_output"] = raw
            # Fixed parser: direct decoded text, no stripping punctuation/whitespace.
            if raw.strip():
                row["prediction"] = raw
            else:
                row.update(status="empty", error="empty_decode; original fallback")
        except Exception as error:
            row.update(status="runtime_error", error=f"{type(error).__name__}: {error}")
            if self.device.startswith("cuda"):
                self.torch.cuda.empty_cache()
        finally:
            self.sync()
            self.last_latency = time.perf_counter() - start
            row["latency_seconds"] = self.last_latency
        return row


def resolve_checkpoint(spec, local_model=None):
    if local_model:
        path = Path(local_model)
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(spec["model_id"], revision=spec["revision"],
                                     allow_patterns=list(spec["files_sha256"])))
    # A local directory cannot merely claim to be the pinned revision.
    actual = {}
    for name, digest in spec["files_sha256"].items():
        actual[name] = sha256(path / name)
        if actual[name] != digest:
            raise ValueError(f"Pinned model/tokenizer file mismatch: {name}")
    return path, actual


def predict(*, model, inputs, output, split="select", limit=6, device="cpu",
            dtype="float32", threads=2, seed=7, local_model=None):
    import torch
    if threads < 1 or seed != 7:
        raise ValueError("Use positive CPU threads and the fixed seed 7")
    if device == "cpu" and dtype != "float32":
        raise ValueError("CPU runs use float32; GPU dtype is an explicitly separate config")
    spec = models()[model]
    rows = load_inputs(inputs, split, limit)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh run directory; predictions are immutable")
    manifest = {"schema_version": 1, "status": "prepared_before_inference",
        "created_at": now(), "split": split, "limit": limit, "n": len(rows),
        "scope": "full" if limit == 0 else "smoke", "model_key": model, "model": spec,
        "seed": seed, "device": device, "dtype": dtype, "threads": threads,
        "quantization": None, "batch_size": 1, "run_path": str(out.resolve()),
        "input_path": str(inputs), "input_sha256": sha256(inputs),
        "parser": "decode(skip_special_tokens=True); no text rewrite or stripping",
        "fallback": "original input for too_long, runtime_error, empty",
        "environment": environment()}
    write_json(out / "manifest.json", manifest)
    # Ship the exact source alongside each run, rather than hashes alone.
    for name in manifest["environment"]["code_sha256"]:
        target = out / "runner_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    (out / "requirements.freeze.txt").write_text("".join(
        f"{name}=={version}\n" for name, version in manifest["environment"]["packages"].items()),
        encoding="utf-8", newline="\n")
    start = time.perf_counter()
    try:
        model_path, hashes = resolve_checkpoint(spec, local_model)
        manifest["model_files_sha256"] = hashes
        manifest["model_path"] = str(model_path)
        torch.manual_seed(seed)
        torch.set_num_threads(threads)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        runner = Seq2SeqRunner(spec, model_path, device, dtype)
        runner.verify_tokenizer(model_path, rows)
        manifest["tokenizer_loader"] = "PreTrainedTokenizerFast from published tokenizer.json"
        manifest["tokenizer_sentencepiece_parity"] = {"checked": min(6, len(rows)), "passed": True}
        manifest["checkpoint_generation_defaults"] = runner.generation_defaults
    except Exception as error:
        manifest.update(status="model_load_failed", error=f"{type(error).__name__}: {error}")
        write_json(out / "manifest.json", manifest)
        journal(f"Run: {out}; {split.upper()}; model={model}; load failed: {manifest['error']}. No score.")
        raise
    manifest["load_seconds"] = time.perf_counter() - start
    if device.startswith("cuda"):
        manifest["device_name"] = torch.cuda.get_device_name(device)
    else:
        manifest["device_name"] = "CPU"
    # Warm-up is labelled and excluded from throughput and latency percentiles.
    warm_start = time.perf_counter()
    warm = runner.predict(rows[0]["text"])
    manifest["warmup_seconds"] = time.perf_counter() - warm_start
    manifest["warmup_status"] = warm["status"]
    if warm["status"] == "runtime_error":
        manifest.update(status="smoke_failed", error=warm["error"])
        write_json(out / "manifest.json", manifest)
        journal(f"Run: {out}; {split.upper()}; model={model}; warmup failed; no predictions/score.")
        raise RuntimeError(warm["error"])
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    manifest["status"] = "predicting"
    write_json(out / "manifest.json", manifest)
    counts = Counter({name: 0 for name in ("ok", "too_long", "empty", "runtime_error", "hit_output_cap")})
    latencies = []
    start = time.perf_counter()
    partial = out / f"{split}.predictions.partial.jsonl"
    with partial.open("w", encoding="utf-8", newline="\n") as stream:
        for i, row in enumerate(rows):
            predicted = runner.predict(row["text"])
            stream.write(json.dumps({**row, **predicted}, ensure_ascii=False) + "\n")
            stream.flush()
            counts[predicted["status"]] += 1
            counts["hit_output_cap"] += bool(predicted["hit_output_cap"])
            latencies.append(predicted["latency_seconds"])
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                print(f"{model}: {i + 1}/{len(rows)} [{time.perf_counter() - start:.1f}s]", flush=True)
    elapsed = time.perf_counter() - start
    final = out / f"{split}.predictions.jsonl"
    partial.replace(final)
    import numpy as np
    manifest.update(status="predictions_saved", predictions_sha256=sha256(final),
                    saved_at=now(), counts=dict(counts))
    manifest["timing"] = {"inference_seconds": elapsed,
        "sentences_per_second": len(rows) / elapsed,
        "latency_p50_seconds": float(np.percentile(latencies, 50)),
        "latency_p95_seconds": float(np.percentile(latencies, 95)),
        "latency_unit": "one sentence (batch_size=1)",
        "timed_scope": "tokenize + generate + decode; CUDA synchronized; excludes warmup/load",
        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None}
    write_json(out / "manifest.json", manifest)
    journal(f"Run: {out}; {split.upper()}; scope={manifest['scope']}; model={model}; N={len(rows)}; "
            f"predictions saved before gold; counts={dict(counts)}; elapsed={elapsed:.2f}s; metrics pending.")
    return manifest
