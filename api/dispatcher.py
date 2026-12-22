"""Chuyển hướng đầu vào sang pipeline tiếng Việt hoặc tiếng Anh (plan I.2).

- Tiếng Việt: detector + ProtonX + logistic full seed 7 + Qwen xác minh.
- Tiếng Anh: `EnglishPipeline` đầy đủ (T5 sinh ứng viên, GPT-2 chấm trôi chảy,
  MiniLM tương đồng, spaCy NER, tầng chọn rồi ghép đoạn).
"""

import threading
import time
from pathlib import Path

from api.language_detection import detect_language, lang_label
from api.schemas import CheckResponse, IssueItem, MAX_TEXT_CHARS
from api.text_diff import DiffReasons, apply_issues, diff_issues, tokenize_with_offsets
from api.vi_spelling import ViSpellingCorrector
from api.vi_h1 import ViH1Corrector
from api.vi_edit_mvp import ViEditMvpCorrector

REPO_ROOT = Path(__file__).resolve().parents[1]

EN_REASONS = DiffReasons(
    replace="Mô hình ngữ pháp T5 đề xuất thay cụm từ này.",
    delete="Mô hình ngữ pháp T5 đề xuất bỏ từ thừa.",
    insert="Mô hình ngữ pháp T5 đề xuất bổ sung từ còn thiếu.",
)

_vi_corrector: ViSpellingCorrector | None = None
_en_pipeline = None
_vi_h1 = None
_vi_edit_mvp: ViEditMvpCorrector | None = None

# FastAPI chạy endpoint sync trong threadpool; hai request đầu tiên cùng lúc
# (vd. React StrictMode ở dev) sẽ cùng lazy-import transformers và cùng nạp
# model trên một instance -> ImportError/độ nạp chắp vá. Khóa + warmup một lần
# để mọi request sau dùng model đã nạp đầy.
_init_lock = threading.Lock()


def get_vi_corrector() -> ViSpellingCorrector:
    global _vi_corrector
    if _vi_corrector is None:
        with _init_lock:
            if _vi_corrector is None:
                corrector = ViSpellingCorrector()
                corrector.load()
                corrector.correct_sentences(["Khởi động mô hình."])
                _vi_corrector = corrector
    return _vi_corrector


def get_vi_h1() -> ViH1Corrector:
    global _vi_h1
    if _vi_h1 is None:
        with _init_lock:
            if _vi_h1 is None:
                corrector = ViH1Corrector()
                corrector.load()
                _vi_h1 = corrector
    return _vi_h1


def get_vi_edit_mvp() -> ViEditMvpCorrector:
    global _vi_edit_mvp
    if _vi_edit_mvp is None:
        with _init_lock:
            if _vi_edit_mvp is None:
                corrector = ViEditMvpCorrector()
                corrector.load()
                _vi_edit_mvp = corrector
    return _vi_edit_mvp


def get_en_pipeline():
    global _en_pipeline
    if _en_pipeline is None:
        with _init_lock:
            if _en_pipeline is None:
                from en.candidate_generators.t5_generator import T5Generator
                from en.embedding_model import EmbeddingModel
                from en.fluency_scorer import FluencyScorer
                from en.ner_extractor import NERExtractor
                from en.pipeline import EnglishPipeline

                pipeline = EnglishPipeline(
                    generator=T5Generator(
                        model_name=str(REPO_ROOT / "checkpoints" / "en" / "t5-base-grammar-correction")
                    ),
                    fluency_scorer=FluencyScorer(
                        model_name=str(REPO_ROOT / "checkpoints" / "en" / "gpt2")
                    ),
                    embedding_model=EmbeddingModel(),
                    ner_extractor=NERExtractor(),
                )
                pipeline.process_paragraph("Warm up the model.")
                _en_pipeline = pipeline
    return _en_pipeline


def check_paragraph(text: str, lang: str | None = None, vi_mode: str = "edit_qwen") -> CheckResponse:
    """Chạy sửa lỗi cho cả đoạn văn, trả response theo contract `api.schemas`."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text rỗng sau khi bỏ khoảng trắng")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Văn bản vượt giới hạn {MAX_TEXT_CHARS} ký tự")

    detected = lang if lang in ("vi", "en") else detect_language(text)
    if detected == "en":
        text = text.strip()
    started = time.perf_counter()

    # `split_sentences_with_spans` tách đúng câu tiếng Việt. `split_sentences`
    # hiện bỏ ranh giới sau từ tiếng Việt kết thúc bằng một chữ ASCII (vd.
    # "hiểu.") vì lọc tên viết tắt kiểu chữ cái đầu.
    from common.sentence_splitter import split_sentences_with_spans

    if detected == "vi":
        spans = [(start, end) for start, end in split_sentences_with_spans(text)]
    else:
        from common.sentence_splitter import split_sentences

        spans = split_sentences(text)
    issues_raw: list[dict] = []
    selector_meta = {}

    if detected == "vi" and vi_mode == "rerank8":
        corrector = get_vi_h1()
        issues_raw, selector_meta = corrector.correct_paragraph(text)
        model = corrector.model_name
        gen_source = "spelling_e2e_local_bmd"
    elif detected == "vi" and vi_mode in ("edit_logistic", "edit_qwen", "edit_llm_context"):
        corrector = get_vi_edit_mvp()
        if vi_mode == "edit_llm_context":
            issues_raw, selector_meta = corrector.correct_paragraph(text, with_context_llm=True)
            model = corrector.context_model_name
        elif vi_mode == "edit_qwen":
            issues_raw, selector_meta = corrector.correct_paragraph(text, with_qwen=True)
            model = corrector.qwen_model_name
        else:
            issues_raw, selector_meta = corrector.correct_paragraph(text)
            model = corrector.model_name
        gen_source = "spelling_e2e_local_protonx"
    elif detected == "vi":
        if vi_mode != "gector":
            raise ValueError("Unknown Vietnamese selector")
        corrector = get_vi_corrector()
        sentences = [text[start:end] for start, end in spans]
        per_sentence = corrector.correct_sentences(sentences)
        for index, sentence_issues in enumerate(per_sentence):
            start = spans[index][0]
            for issue in sentence_issues:
                issue["span"] = (issue["span"][0] + start, issue["span"][1] + start)
            issues_raw.extend(sentence_issues)
        model = corrector.model_name
        gen_source = "gector"
    else:
        pipeline = get_en_pipeline()
        result = pipeline.process_paragraph(text)
        paragraph = result["paragraph"]
        for item in result["selection"].selections:
            if item.reason == "kept_original":
                continue
            sent_start, sent_end = paragraph.sent_spans[item.sent_id]
            source = text[sent_start:sent_end]
            rows = tokenize_with_offsets(source)
            tokens = [row[0] for row in rows]
            offsets = [(row[1], row[2]) for row in rows]
            after = [row[0] for row in tokenize_with_offsets(item.chosen)]
            sentence_issues = diff_issues(
                tokens,
                after,
                offsets,
                base=sent_start,
                sentence_index=item.sent_id,
                sentence_end=sent_end,
                default_category="grammar",
                reasons=EN_REASONS,
                id_prefix="en",
            )
            issues_raw.extend(sentence_issues)
        model = "t5-base-grammar-correction"
        gen_source = "t5"

    issues = [IssueItem(**issue) for issue in issues_raw]
    corrected = apply_issues(text, issues_raw)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return CheckResponse(
        lang=detected,
        lang_label=lang_label(detected),
        original_text=text,
        corrected_text=corrected,
        word_count=len(text.split()),
        issues=issues,
        meta={
            "model": model,
            "gen_source": gen_source,
            "elapsed_ms": elapsed_ms,
            "n_sentences": len(spans),
            **selector_meta,
        },
    )
