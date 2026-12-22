"""Serve the train-fitted Vietnamese logistic edit profile."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from common.manifest import file_sha256
from vi.spelling_e2e.edit_mvp import ROOT, SCHEMA, EditProposalBuilder, LogisticSelector, select_sentence
from vi.spelling_e2e.edit_qwen import EditChoice, QwenEditJudge, QwenEditPolicy, review_paragraph
from vi.spelling_e2e.lm_scoring import LOCAL_MODEL_DIR, LMConfig

QWEN_CALIBRATION = ROOT / "config/vi_edit_qwen.json"
SEED7_SELECTOR = ROOT / "checkpoints/vi/edit_selector_full_seed7"


class EditMvpUnavailable(RuntimeError):
    pass


class ViEditMvpCorrector:
    model_name = "PhoBERT + ProtonX v1.4 / logistic"
    qwen_model_name = model_name + " + Qwen3-1.7B"
    context_model_name = model_name + " + LLM context review"

    def __init__(self, builder=None, selector=None, *, judge=None, qwen_policy: QwenEditPolicy | None = None):
        self.builder = builder
        self.selector = selector
        self.judge = judge
        self.qwen_policy = qwen_policy if qwen_policy is not None else QwenEditPolicy()
        self.qwen_calibration = None
        self.qwen_calibration_error = False
        self.lock = threading.Lock()

    def load(self):
        if self.builder is not None and self.selector is not None:
            return
        location = Path(os.environ.get("MRCHECK_EDIT_MVP_MODEL_DIR", str(SEED7_SELECTOR)))
        try:
            import torch

            if not (location / "selector.json").is_file() or not (location / "manifest.json").is_file():
                raise FileNotFoundError("MVP selector artifact")
            torch.set_num_threads(int(os.environ.get("MRCHECK_EDIT_MVP_THREADS", "4")))
            selector = LogisticSelector.load(location)
            builder = EditProposalBuilder(device=os.environ.get("MRCHECK_EDIT_MVP_DEVICE", "cpu"),
                                          with_context=selector.schema == SCHEMA)
            selector.verify_provenance(builder.provenance)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, MemoryError, ImportError) as error:
            raise EditMvpUnavailable(
                f"MVP tiếng Việt chưa sẵn sàng ({type(error).__name__}). "
                "Kiểm tra checkpoint PhoBERT, ProtonX và artifact logistic theo README.md."
            ) from error
        calibration_path = Path(os.environ.get("MRCHECK_EDIT_QWEN_CALIBRATION", str(QWEN_CALIBRATION)))
        try:
            artifact = json.loads(calibration_path.read_text(encoding="utf-8"))
            if (artifact["split"] != "wiki_calibration" or artifact["smoke"] or not selector.calibrated
                    or artifact["selector_sha256"] != file_sha256(location / "selector.json")):
                raise ValueError("Qwen calibration requires the matching frozen logistic selector")
            self.qwen_policy = QwenEditPolicy(**artifact["policy"])
            self.qwen_calibration = artifact
        except (OSError, ValueError, KeyError, TypeError):
            self.qwen_calibration_error = True
        self.builder, self.selector = builder, selector

    @staticmethod
    def _qwen_config():
        return LMConfig(
            device=os.environ.get("MRCHECK_EDIT_MVP_DEVICE", "cpu"),
            local_model_dir=os.environ.get("MRCHECK_EDIT_QWEN_MODEL_DIR", str(LOCAL_MODEL_DIR)),
        )

    def _judge(self, choice, max_input_tokens):
        if self.qwen_calibration_error:
            raise ValueError("Qwen calibration is unavailable for this logistic selector")
        if self.judge is None:
            config = self._qwen_config()
            judge = QwenEditJudge.load(config)
            artifact = self.qwen_calibration
            if artifact is not None and (
                artifact.get("model") != config.model or artifact.get("revision") != config.revision
                or artifact.get("dtype") != config.dtype or artifact.get("prompt_sha256") != judge.prompt_sha256
                or artifact.get("model_files_sha256") != judge.model_files_sha256
            ):
                self.qwen_calibration_error = True
                raise ValueError("Qwen prompt or checkpoint does not match the calibration")
            self.judge = judge
        return self.judge(choice, max_input_tokens)

    def warmup_qwen(self):
        with self.lock:
            self._judge(EditChoice("Tôi mở lọ mực.", "Tôi mở lọ mật.", "", "Tôi chuẩn bị ký tên."),
                        self.qwen_policy.max_input_tokens)

    def correct_paragraph(self, text: str, *, with_qwen: bool = False,
                          with_context_llm: bool = False) -> tuple[list[dict], dict]:
        if with_qwen and with_context_llm:
            raise ValueError("Choose one spelling review mode")
        qwen_review = llm_review = None
        with self.lock:
            rows = self.builder.build(text)
            selected = [select_sentence(row, self.selector) for row in rows]
            if with_qwen:
                qwen_review = review_paragraph(text, rows, selected, self._judge, self.qwen_policy)
                selector_name = "edit_qwen"
                calibrated = self.qwen_calibration is not None and not self.qwen_calibration_error
            else:
                selector_name, calibrated = "edit_logistic", getattr(self.selector, "calibrated", False)
        if with_context_llm:
            from api.vi_spelling_context import review_with_llm

            llm_review = review_with_llm(text, rows, selected)
            selector_name, calibrated = "edit_llm_context", False
        issues, diagnostics = [], []
        for index, (row, result) in enumerate(zip(rows, selected, strict=True)):
            offset = row["span"][0]
            ids = []
            for atom_index, edit in enumerate(result["edits"]):
                issue_id = f"vi-mvp-{index}-{atom_index}"
                ids.append(issue_id)
                reason = "Bộ chọn MVP nhận đề xuất chính tả đã qua kiểm tra nội dung."
                if atom_index == result.get("llm_edit_index"):
                    reason = "LLM chọn phép sửa đã có dựa trên ngữ cảnh lân cận."
                elif atom_index == result.get("qwen_edit_index"):
                    reason = "Qwen chọn phương án chính tả phù hợp với câu lân cận."
                issues.append({
                    "id": issue_id, "category": "spelling", "sentence_index": index,
                    "wrong": edit["before"], "right": edit["replacement"], "application": "verbatim",
                    "span": (offset + edit["start"], offset + edit["end"]),
                    "reason": reason,
                })
            diagnostics.append({
                "sentence_index": index, "reason": result["reason"], "threshold": result["threshold"],
                "margin": result["margin"],
                "source_status": row["source_status"], "guard_rejections": row["guard_rejections"],
                "guard_flags": result.get("guard_flags", []), "candidates_scored": len(result["decisions"]),
                "issue_groups": [[ids[i] for i in group] for group in result["undo_groups"]],
            })
        meta = {"selector": selector_name, "calibrated": calibrated,
                "fallback_sentences": sum(row["reason"] == "source_fallback" for row in diagnostics),
                "sentence_decisions": diagnostics}
        if qwen_review is not None:
            meta["qwen_review"] = qwen_review
        if llm_review is not None:
            meta["llm_review"] = llm_review
        return issues, meta
