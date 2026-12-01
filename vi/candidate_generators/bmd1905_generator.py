"""Deterministic sentence candidates from the plan's spelling checkpoint."""
from common.text_normalizer import normalize_generated

MODEL_ID = "bmd1905/vietnamese-correction-v2"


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
        encoded = self.tokenizer(text, return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[1] > 512:
            raise ValueError("Input exceeds 512 tokens; do not silently truncate")
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, num_beams=self.num_beams,
                                          num_return_sequences=self.k,
                                          max_new_tokens=self.max_new_tokens,
                                          do_sample=False, length_penalty=1.0)
        return [normalize_generated(value, text) for value in
                self.tokenizer.batch_decode(outputs, skip_special_tokens=True)]
