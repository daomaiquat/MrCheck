"""Load the frozen Vietnamese LoRA v2 candidate generator."""

import json
import math
from pathlib import Path

from common.candidate_pool import build_candidate_pool
from common.manifest import file_sha256
from common.schema import CandidateRecord, ParagraphRecord
from vi.evaluation.grammar_step0 import ScoredPredictor, eligible_candidates

DEFAULT_HANDOFF = Path("runs/vi/step2/candidate-v2/step2_handoff.json")
GEN_SOURCE = "vi_lora_v2"
ADAPTER_FILES = {
    "adapter_config.json", "adapter_model.safetensors", "dict.txt",
    "sentencepiece.bpe.model", "tokenizer_config.json",
}


class BartphoGrammarGenerator:
    """Generate admissible sentence candidates plus the unchanged original."""

    def __init__(self, handoff_path=DEFAULT_HANDOFF, *, device="cpu", batch_size=4,
                 local_files_only=False):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        handoff_path = Path(handoff_path)
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        if (handoff.get("schema_version") != 1 or handoff.get("stage") != "step2"
                or handoff.get("status") != "decision_gates_passed"):
            raise ValueError("Expected a Step 2 handoff that passed the decision gates")

        adapter = handoff["adapter"]
        adapter_dir = (handoff_path.parent / adapter["path"]).resolve()
        expected = adapter["sha256"]
        if set(expected) != ADAPTER_FILES:
            raise ValueError("The handoff must pin all five adapter files")
        for name, digest in expected.items():
            if file_sha256(adapter_dir / name) != digest:
                raise ValueError(f"Adapter checksum mismatch: {name}")

        settings = handoff["candidate_selection"]
        base = handoff["base_model"]
        if settings["model_path"] != base["id"] or settings["revision"] != base["revision"]:
            raise ValueError("The candidate settings must match the pinned base model")
        self.threshold = settings["margin_threshold"]
        self.max_edit_ratio = settings["max_edit_ratio"]
        if not settings["keep_original_fallback"]:
            raise ValueError("Original fallback must be enabled")
        if (not math.isfinite(settings["scale"]) or not 0 <= settings["scale"] <= 1
                or not math.isfinite(self.max_edit_ratio) or not 0 < self.max_edit_ratio <= 1
                or (self.threshold is not None and not math.isfinite(self.threshold))):
            raise ValueError("Invalid frozen scale, margin or edit ratio")
        if not 1 <= settings["top_k"] <= settings["num_beams"]:
            raise ValueError("Invalid frozen top-k configuration")

        self.predictor = ScoredPredictor(
            model_path=base["id"], revision=base["revision"], adapter_path=adapter_dir,
            top_k=settings["top_k"], num_beams=settings["num_beams"],
            length_penalty=settings["length_penalty"], max_new_tokens=settings["max_new_tokens"],
            batch_size=batch_size, device=device, local_files_only=local_files_only,
        )
        self.predictor.set_scale(settings["scale"])

    def candidate_pool(self, paragraph: ParagraphRecord) -> dict[int, list[CandidateRecord]]:
        if paragraph.lang != "vi":
            raise ValueError("The Vietnamese grammar generator requires lang='vi'")
        texts = [paragraph.text[start:end] for start, end in paragraph.sent_spans]
        rows = self.predictor.score_many(texts, self.max_edit_ratio, progress=False)
        candidates = []
        for sent_id, (text, row) in enumerate(zip(texts, rows, strict=True)):
            if row["source"] != text:
                raise ValueError("Scored input does not match the paragraph sentence")
            candidates.append(CandidateRecord(
                para_id=paragraph.para_id, sent_id=sent_id, source_text=text,
                candidate_text=text, gen_source="original", logp_tok=row["source_score"],
            ))
            for rank, candidate in eligible_candidates(row, self.threshold):
                candidates.append(CandidateRecord(
                    para_id=paragraph.para_id, sent_id=sent_id, source_text=text,
                    candidate_text=candidate["text"], gen_source=GEN_SOURCE,
                    beam_rank=rank, logp_tok=candidate["score"],
                ))
        return build_candidate_pool(paragraph, candidates)
