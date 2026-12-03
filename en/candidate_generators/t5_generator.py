from collections.abc import Sequence
from common.schema import CandidateRecord
import torch


class T5Generator:
    def __init__(
        self,
        model_name: str = "vennify/t5-base-grammar-correction",
        device: str | None = None,
        max_input_length: int = 512,
        max_new_tokens: int = 128,
    ):
        self.model_name = model_name
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens

        self.tokenizer = None
        self.model = None

    def load_model(self):
        if self.model is not None and self.tokenizer is not None:
            return

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        text: str,
        num_beams: int = 5,
        num_return_sequences: int = 3,
    ) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            return []

        if num_beams < 1:
            raise ValueError("num_beams must be at least 1")

        if not 1 <= num_return_sequences <= num_beams:
            raise ValueError(
                "num_return_sequences must be between 1 and num_beams"
            )

        self.load_model()

        inputs = self.tokenizer(
            f"grammar: {text}",
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                max_new_tokens=self.max_new_tokens,
                early_stopping=True,
            )

        candidates = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )

        unique_candidates = []
        seen = set()

        for candidate in candidates:
            candidate = candidate.strip()

            if candidate and candidate not in seen:
                seen.add(candidate)
                unique_candidates.append(candidate)

        return unique_candidates

    def generate_batch(
        self,
        texts: Sequence[str],
        num_beams: int = 5,
        num_return_sequences: int = 3,
    ) -> list[list[str]]:
        return [
            self.generate(
                text,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
            )
            for text in texts
        ]

    def generate_records(
        self,
        para_id: str,
        sent_id: int,
        text: str,
        num_beams: int = 5,
        num_return_sequences: int = 3,
    ) -> list[CandidateRecord]:
        candidates = self.generate(
            text,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
        )

        return [
            CandidateRecord(
                para_id=para_id,
                sent_id=sent_id,
                source_text=text,
                candidate_text=candidate,
                gen_source="t5",
                beam_rank=rank,
            )
            for rank, candidate in enumerate(candidates)
        ]