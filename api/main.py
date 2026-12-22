"""FastAPI app của MrCheck: nhận đoạn văn, trả đoạn đã sửa + danh sách lỗi.

Chạy: `python -X utf8 -m scripts.run_api` rồi gọi `http://127.0.0.1:8000/api/...`.
Qwen cục bộ có thể được nạp trước khi bật chế độ kiểm tra tương ứng.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from threading import Thread

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api import __version__
from api.dispatcher import check_paragraph, get_vi_edit_mvp
from api.vi_h1 import H1Unavailable
from api.vi_edit_mvp import EditMvpUnavailable
from api.language_detection import detect_language, lang_label
from api.schemas import (CheckRequest, CheckResponse, DetectRequest, DetectResponse,
                         GrammarRequest, GrammarResponse, GrammarMeta, WordImportResponse)
from api.text_diff import apply_issues
from api.vi_grammar import check_vi_grammar, merge_grammar_issues
from api.word_import import MAX_WORD_BYTES, WordImportError, extract_word_text

logger = logging.getLogger(__name__)


def preload_qwen(app: FastAPI):
    try:
        get_vi_edit_mvp().warmup_qwen()
    except (EditMvpUnavailable, OSError, RuntimeError, ValueError, KeyError, TypeError, MemoryError, ImportError):
        app.state.qwen_readiness = "unavailable"
        logger.exception("Vietnamese Qwen warmup did not complete")
    else:
        app.state.qwen_readiness = "ready"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.qwen_readiness = "on_demand"
    if os.environ.get("MRCHECK_EDIT_QWEN_PRELOAD", "0") == "1":
        app.state.qwen_readiness = "loading"
        Thread(target=preload_qwen, args=(app,), name="mrcheck-qwen-warmup", daemon=True).start()
    yield


app = FastAPI(title="MrCheck API", version=__version__, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/readiness")
def readiness() -> dict:
    return {"edit_qwen": getattr(app.state, "qwen_readiness", "on_demand")}


@app.post("/api/detect", response_model=DetectResponse)
def detect(request: DetectRequest) -> DetectResponse:
    lang = detect_language(request.text)
    return DetectResponse(
        lang=lang,
        lang_label=lang_label(lang),
        word_count=len(request.text.split()),
    )


@app.post("/api/import/word", response_model=WordImportResponse)
async def import_word(file: UploadFile) -> WordImportResponse:
    try:
        content = await file.read(MAX_WORD_BYTES + 1)
        if len(content) > MAX_WORD_BYTES:
            raise HTTPException(status_code=413, detail="Tệp Word vượt giới hạn 10 MB.")
        return WordImportResponse(**extract_word_text(content, file.filename or ""))
    except WordImportError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        await file.close()


@app.post("/api/check", response_model=CheckResponse)
async def check(request: CheckRequest) -> CheckResponse:
    try:
        detected = request.lang or detect_language(request.text)
        spelling = asyncio.to_thread(check_paragraph, request.text, detected, request.vi_mode)
        if detected != "vi" or not request.vi_grammar:
            result = await spelling
            if detected == "vi":
                result.meta.grammar = GrammarMeta(
                    status="disabled", message="Ngữ pháp được kiểm tra riêng hoặc đã tắt.")
            return result
        result, grammar = await asyncio.gather(spelling, check_vi_grammar(request.text))
        result.issues, result.alternatives = merge_grammar_issues(result.issues, grammar.issues)
        grammar.meta.conflict_count = len(result.alternatives)
        result.meta.grammar = grammar.meta
        result.meta.elapsed_ms = max(result.meta.elapsed_ms, grammar.meta.elapsed_ms)
        result.corrected_text = apply_issues(result.original_text, [issue.model_dump() for issue in result.issues])
        return result
    except (H1Unavailable, EditMvpUnavailable) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001 — trả thông điệp gọn cho FE demo
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        ) from error


@app.post("/api/check/grammar", response_model=GrammarResponse)
async def check_grammar(request: GrammarRequest) -> GrammarResponse:
    """Independent grammar result so a slow local model cannot block its display."""
    detected = request.lang or detect_language(request.text)
    if detected != "vi":
        return GrammarResponse(original_text=request.text, meta=GrammarMeta(
            status="not_applicable", message="Nhánh này chỉ kiểm tra ngữ pháp tiếng Việt."))
    return await check_vi_grammar(request.text)
