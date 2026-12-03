"""Pinned, deterministic bmd1905 zero-shot spelling baseline."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from vi.data import normalize_nfc

BMD_MODEL = "bmd1905/vietnamese-correction-v2"
BMD_REVISION = "a3d342348d39d87622aa58aabd07de38ade8c17b"
BMD_MAX_LENGTH = 512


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
