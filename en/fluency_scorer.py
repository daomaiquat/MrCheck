import math
from collections.abc import Sequence

import torch

from common.schema import CandidateRecord


class FluencyScorer:
    def __init__(
        self,
        model_name: str = "gpt2",
        device: str | None = None,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_length = max_length

        self.tokenizer = None
        self.model = None

    def load_model(self):
        if self.model is not None and self.tokenizer is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def score(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            return {
                "seq_logp": 0.0,
                "logp_tok": None,
                "perplexity": None,
                "token_count": 0,
            }

        self.load_model()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        input_ids = inputs["input_ids"]

        if input_ids.shape[1] < 2:
            return {
                "seq_logp": 0.0,
                "logp_tok": None,
                "perplexity": None,
                "token_count": 0,
            }

        with torch.inference_mode():
            outputs = self.model(**inputs)
            logits = outputs.logits[:, :-1, :]
            targets = input_ids[:, 1:]

            token_log_probs = torch.log_softmax(
                logits, dim=-1
            ).gather(
                dim=-1,
                index=targets.unsqueeze(-1),
            ).squeeze(-1)

        seq_logp = token_log_probs.sum().item()
        token_count = token_log_probs.numel()
        logp_tok = seq_logp / token_count
        perplexity = math.exp(-logp_tok)

        return {
            "seq_logp": seq_logp,
            "logp_tok": logp_tok,
            "perplexity": perplexity,
            "token_count": token_count,
        }

    def score_records(
        self,
        records: Sequence[CandidateRecord],
    ) -> list[CandidateRecord]:
        scored_records = []

        for record in records:
            scores = self.score(record.candidate_text)

            scored_records.append(
                record.model_copy(
                    update={
                        "seq_logp": scores["seq_logp"],
                        "logp_tok": scores["logp_tok"],
                    }
                )
            )

        return scored_records