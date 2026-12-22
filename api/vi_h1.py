"""H1 serving adapter: original paragraph context, exact edits, explicit runtime status."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from vi.spelling_e2e.lm_scoring import LMConfig, TeacherForcedScorer
from vi.spelling_e2e.paragraph_selector import SelectorConfig, select_paragraph

ROOT = Path(__file__).resolve().parents[1]


class H1Unavailable(RuntimeError):
    pass


class ViH1Corrector:
    model_name = "Qwen3-1.7B/rerank8"

    def __init__(self, builder=None, scorer=None, config: SelectorConfig | None = None):
        self.builder = builder
        self.scorer = scorer
        self.spelling_context = getattr(builder, "spelling_context", None)
        self.config = config or SelectorConfig(
            margin=float(os.environ.get("MRCHECK_H1_MARGIN", "0")),
            edit_cost=float(os.environ.get("MRCHECK_H1_EDIT_COST", "0")),
        )
        self.lock = threading.Lock()

    def load(self):
        if self.builder is not None and self.scorer is not None:
            return
        from vi.spelling_e2e.selector_proposals import ProposalBuilder

        device = os.environ.get("MRCHECK_H1_DEVICE", "cpu")
        dtype = os.environ.get("MRCHECK_H1_DTYPE", "float16" if device.startswith("cuda") else "bfloat16")
        import torch
        torch.set_num_threads(int(os.environ.get("MRCHECK_H1_THREADS", "4")))
        torch.manual_seed(7)
        try:
            # No implicit multi-GB network download during an interactive request.
            scorer = TeacherForcedScorer.load(LMConfig(
                device=device, dtype=dtype, local_model_dir=os.environ.get("MRCHECK_H1_MODEL_DIR"),
            ), offline=True)
            builder = ProposalBuilder(
                ROOT / "runs/vi/spelling_e2e/step3/seed7/checkpoint",
                ROOT / "runs/vi/spelling_e2e/h1_resources.json", device=device, offline=True,
            )
        except (OSError, RuntimeError, MemoryError) as error:
            raise H1Unavailable(
                "H1 chưa sẵn sàng: cần Qwen3-1.7B đã ghim, detector và tài nguyên suy luận. "
                "Xem hướng dẫn H1 trong docs/khac/vi/llm_selector_implementation_plan.md. "
                "Bạn có thể chọn GECToR để kiểm tra baseline. "
                f"({type(error).__name__})"
            ) from error
        self.scorer, self.builder = scorer, builder
        self.spelling_context = builder.spelling_context

    def correct_paragraph(self, text: str) -> tuple[list[dict], dict]:
        with self.lock:  # protect model memory/cache and preserve request-local telemetry
            graph = self.builder.build(text)
            result = select_paragraph(graph, "rerank8", self.config, self.scorer, self.spelling_context)
        issues = []
        for index, ((base, _), sentence) in enumerate(zip(graph.sent_spans, result["sentences"], strict=True)):
            for atom_index, edit in enumerate(sentence["edits"]):
                issues.append({"id": f"vi-h1-{index}-{atom_index}", "category": "spelling",
                               "sentence_index": index, "wrong": edit["before"], "right": edit["replacement"],
                               "span": (base + edit["start"], base + edit["end"]), "application": "verbatim",
                               "reason": "H1 chọn phương án sửa trong nhóm ứng viên có sẵn."})
        diagnostics = []
        for i, sentence in enumerate(result["sentences"]):
            chosen = next((s for s in sentence["scores"] if s["candidate_id"] == sentence["candidate_id"]), {})
            verified = next((s for s in sentence["verification_scores"] if s["candidate_id"] == sentence["candidate_id"]), {})
            alternative = max((s for s in sentence["scores"] if s["candidate_id"] != "C0" and not s["guard_flags"]),
                              key=lambda s: s["Q"], default=None)
            diagnostics.append({"sentence_index": i, "candidate_id": sentence["candidate_id"],
                                "reason": sentence["reason"], "candidates_scored": len(sentence["scores"]),
                                "feature_profile": sentence["feature_profile"], "lm_delta": chosen.get("delta"),
                                "verification_candidates": len(sentence["verification_scores"]),
                                "verification_delta": verified.get("delta"), "context_support": chosen.get("context_support"),
                                "margin": sentence["margin"],
                                "best_edit": ({k: alternative[k] for k in ("candidate_id", "delta", "context_support", "Q")}
                                              if alternative else None)})
        return issues, {"selector": "rerank8", "calibrated": False,
                        "fallback_sentences": sum(s["reason"].startswith(("lm_fallback", "proposal_fallback")) for s in result["sentences"]),
                        "sentence_decisions": diagnostics}
