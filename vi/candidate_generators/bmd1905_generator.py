"""Deterministic bmd1905 corrections and sentence candidates."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common.text_normalizer import normalize_generated
from vi.data import normalize_nfc

BMD_MODEL = "bmd1905/vietnamese-correction-v2"
BMD_REVISION = "a3d342348d39d87622aa58aabd07de38ade8c17b"
BMD_MAX_LENGTH = 512
MODEL_ID = BMD_MODEL


class Bmd1905Corrector:
    def __init__(self, device: str, batch_size: int):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(BMD_MODEL, revision=BMD_REVISION)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            BMD_MODEL, revision=BMD_REVISION, use_safetensors=True,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()

    @torch.inference_mode()
    def correct(self, texts: list[str]) -> tuple[list[str], dict[str, int]]:
        results = list(texts)
        too_long = empty = 0
        for start in range(0, len(texts), self.batch_size):
            group = texts[start : start + self.batch_size]
            encoded = self.tokenizer(group, truncation=False, return_token_type_ids=False)["input_ids"]
            valid = [i for i, ids in enumerate(encoded) if len(ids) <= BMD_MAX_LENGTH]
            too_long += len(group) - len(valid)
            if not valid:
                continue
            batch = self.tokenizer.pad(
                {"input_ids": [encoded[i] for i in valid]}, padding=True, return_tensors="pt",
            ).to(self.device)
            generated = self.model.generate(**batch, do_sample=False, num_beams=1, max_length=BMD_MAX_LENGTH)
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for i, text in zip(valid, decoded, strict=True):
                if text.strip():
                    results[start + i] = normalize_nfc(text)
                else:
                    empty += 1
        return results, {"too_long_fallback": too_long, "empty_fallback": empty}


class Bmd1905Generator:
    def __init__(self, model_path=MODEL_ID, *, revision=None, device="cpu",
                 num_beams=4, k=1, max_new_tokens=128, local_files_only=False):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if num_beams < k or k < 1:
            raise ValueError("Require num_beams >= k >= 1")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, revision=revision, local_files_only=local_files_only)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path, revision=revision, local_files_only=local_files_only).to(device).eval()
        self.device, self.num_beams, self.k = device, num_beams, k
        self.max_new_tokens = max_new_tokens
        self.revision = revision or getattr(self.model.config, "_commit_hash", None)
        self.torch = torch

    def generate(self, text):
        trace = self.generate_with_trace(text)
        if trace["skip_reason"]:
            raise ValueError(trace["skip_reason"])
        return [beam["text"] for beam in trace["beams"]]

    def generate_with_trace(self, text):
        """Decode independently of the detector and retain actual termination metadata."""
        encoded = self.tokenizer(text, return_tensors="pt", truncation=False)
        input_tokens = encoded["input_ids"].shape[1]
        trace = {
            "input_tokens": input_tokens, "skip_reason": None, "beams": [],
            "revision": self.revision,
            "decode": {"num_beams": self.num_beams, "k": self.k,
                       "max_new_tokens": self.max_new_tokens, "do_sample": False,
                       "length_penalty": 1.0},
            "normalization": "common.text_normalizer.normalize_generated(raw_text, source)",
        }
        if input_tokens > BMD_MAX_LENGTH:
            trace["skip_reason"] = "Input exceeds 512 tokens; do not silently truncate"
            return trace
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, num_beams=self.num_beams,
                                          num_return_sequences=self.k,
                                          max_new_tokens=self.max_new_tokens,
                                          do_sample=False, length_penalty=1.0)
        raw = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        for rank, (ids, value) in enumerate(zip(outputs.tolist(), raw, strict=True)):
            # Encoder-decoder generation starts with one decoder token, which may itself be EOS.
            generated = ids[1:]
            end = next((i + 1 for i, token in enumerate(generated) if token in eos_ids), None)
            length = end if end is not None else len(generated)
            trace["beams"].append({
                "rank": rank, "raw_text": value, "text": normalize_generated(value, text),
                "generated_tokens": length, "ended_with_eos": end is not None,
                # A forced EOS at the final allowed position also hits the cap.
                "hits_generation_limit": length >= self.max_new_tokens,
            })
        return trace
