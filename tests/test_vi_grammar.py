"""Grammar API contracts with mocked HTTP only: never spend tokens or load models."""
import asyncio
import json
import os
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from api.schemas import CheckResponse, GrammarMeta, GrammarResponse, IssueItem
from api.text_diff import apply_issues
from api.vi_grammar import (GrammarConfig, ModelEdit, _cache, _read_env_file, check_vi_grammar,
                            merge_grammar_issues, resolve_edits, sentence_chunks)


@pytest.fixture(autouse=True)
def no_key_or_cache(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("api.vi_grammar._read_env_file", lambda: {})
    monkeypatch.setenv("MRCHECK_EDIT_QWEN_PRELOAD", "0")
    _cache.clear()
    yield
    _cache.clear()


def edit(before="đã đã", after="đã", sid=0):
    return ModelEdit(sentence_id=sid, before=before, after=after,
                     type="redundant_word", reason="Thừa từ lặp.")


def response(edits=(), finish="STOP"):
    payload = {"edits": [item.model_dump() for item in edits]}
    return httpx.Response(200, json={"candidates": [{"finishReason": finish,
        "content": {"parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}}]})


def run(text, handler, **options):
    config = options.pop("config", GrammarConfig(api_key="test-secret"))
    return asyncio.run(check_vi_grammar(text, config=config,
                       transport=httpx.MockTransport(handler), **options))


def test_no_key_is_unavailable_and_does_not_make_network_requests():
    result = run("Tôi đã đã học.", lambda _: pytest.fail("No network without key"), config=GrammarConfig())
    assert result.meta.status == "unavailable"
    assert not result.issues
    assert "API key" in result.meta.message


def test_config_reads_root_dotenv_without_launcher_or_matching_cwd(tmp_path, monkeypatch):
    from api import vi_grammar
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=file-test-key\nMRCHECK_GRAMMAR_DEADLINE=4\n", encoding="utf-8")
    monkeypatch.setattr(vi_grammar, "ENV_FILE", env_file)
    monkeypatch.setattr(vi_grammar, "_read_env_file", _read_env_file)
    monkeypatch.delenv("MRCHECK_GRAMMAR_DEADLINE", raising=False)
    monkeypatch.chdir(tmp_path.parent)
    config = GrammarConfig.from_env()
    assert config.api_key == "file-test-key"
    assert config.deadline == 4
    assert "GEMINI_API_KEY" not in os.environ
    env_file.write_text("GEMINI_API_KEY=updated-file-key\n", encoding="utf-8")
    assert GrammarConfig.from_env().api_key == "updated-file-key"


def test_nonempty_shell_settings_override_dotenv_and_empty_key_falls_back(monkeypatch):
    monkeypatch.setattr("api.vi_grammar._read_env_file", lambda: {"GEMINI_API_KEY": "file-test-key"})
    monkeypatch.setenv("GEMINI_API_KEY", "shell-test-key")
    assert GrammarConfig.from_env().api_key == "shell-test-key"
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert GrammarConfig.from_env().api_key == "file-test-key"


@pytest.mark.parametrize(("source", "proposal", "target"), [
    ("  😀 Tôi đã đã học.  ", edit(), "  😀 Tôi đã học.  "),
    ("Tôi rất thích môn học.", edit("rất thích", "rất rất thích"), "Tôi rất rất thích môn học."),
    ("Tôi đã  đã học.", edit("đã  đã", "đã"), "Tôi đã học."),
    ("Tôi học.", edit("Tôi học", "Tôi đang học"), "Tôi đang học."),
])
def test_exact_unicode_anchors_reconstruct_target(source, proposal, target):
    result = run(source, lambda _: response([proposal]))
    assert result.meta.status == "complete"
    assert len(result.issues) == 1
    issue = result.issues[0]
    assert source[slice(*issue.span)] == issue.wrong
    assert issue.application == "verbatim"
    assert apply_issues(source, [issue.model_dump()]) == target


@pytest.mark.parametrize("proposal", [
    edit("đã", "đang"),  # duplicate source anchor
    edit("không tồn tại", "có"),
    edit(sid=99),
    edit("đã đã", "đã\n"),
    edit("đã đã", "đã. Tôi"),
])
def test_ambiguous_invalid_or_boundary_changing_edits_are_not_shown(proposal):
    result = run("Tôi đã đã học.", lambda _: response([proposal]))
    assert not result.issues
    assert result.meta.status == "complete"
    assert result.meta.rejected_edits == 1
    assert result.meta.chunks_checked == result.meta.chunks_total == 1
    assert sum(result.meta.rejection_reasons.values()) == 1
    assert result.meta.failure_reasons == {}
    assert "Đã bỏ qua 1 đề xuất" in result.meta.message


@pytest.mark.parametrize(("source", "before", "after"), [
    ("Lan có 12 quyển sách.", "12", "13"),
    ("Lan không đi học.", "không ", ""),
    ("Lan đi học.", "Lan", "Hoa"),
])
def test_protects_numbers_names_and_negation(source, before, after):
    result = run(source, lambda _: response([edit(before, after)]))
    assert not result.issues
    assert result.meta.rejected_edits == 1
    assert result.meta.status == "complete"
    assert next(iter(result.meta.rejection_reasons)).startswith("protected_")


def test_valid_and_filtered_proposals_do_not_report_incomplete_coverage():
    source = "Tôi đã đã học và có 12 quyển sách."
    result = run(source, lambda _: response([edit(), edit("12", "13")]))
    assert result.meta.status == "complete"
    assert result.meta.failure_reasons == {}
    assert result.meta.rejection_reasons == {"protected_numbers": 1}
    assert len(result.issues) == 1
    assert apply_issues(source, [item.model_dump() for item in result.issues]) == "Tôi đã học và có 12 quyển sách."


@pytest.mark.parametrize(("proposal", "reason"), [
    (edit("đã", "đang"), "source_quote_ambiguous"),
    (edit("absent", "word"), "source_quote_missing"),
    (edit(sid=99), "sentence_out_of_scope"),
])
def test_rejection_diagnostics_identify_the_filter_without_exposing_text(proposal, reason):
    result = run("Tôi đã đã học.", lambda _: response([proposal]))
    assert result.meta.rejection_reasons == {reason: 1}
    assert proposal.before not in json.dumps(result.meta.rejection_reasons)


def test_overlapping_edits_are_rejected():
    source = "Tôi đã đã học."
    spans, _ = sentence_chunks(source, 1200)
    issues, rejected = resolve_edits(source, spans, [0], [edit(), edit()])
    assert len(issues) == rejected == 1


def test_token_deletion_whitespace_cannot_overlap_grammar_replacement():
    deletion = IssueItem(id="s", category="spelling", sentence_index=0, wrong="a", right="",
                         span=(0, 1), reason="Test")
    grammar = IssueItem(id="g", category="grammar", sentence_index=0, wrong=" b", right=" c",
                        span=(1, 3), application="verbatim", reason="Test")
    kept, alternatives = merge_grammar_issues([deletion], [grammar])
    assert kept == [deletion]
    assert alternatives == [grammar]
    assert apply_issues("a b", [issue.model_dump() for issue in kept]) == "b"


def test_request_uses_structured_output_and_server_side_header():
    def handler(request):
        assert request.url.path.endswith("/gemini-3.5-flash-lite:generateContent")
        assert request.headers["x-goog-api-key"] == "test-secret"
        assert "test-secret" not in str(request.url)
        body = json.loads(request.content)
        generation = body["generationConfig"]
        assert generation["responseFormat"]["text"]["schema"]["properties"]["edits"]
        assert generation["thinkingConfig"]["thinkingLevel"] == "MINIMAL"
        payload = json.loads(body["contents"][0]["parts"][0]["text"])
        assert payload["targets"] == [{"sentence_id": 0, "text": "Tôi học."}]
        return response()
    result = run("Tôi học.", handler)
    assert result.meta.status == "complete"
    assert not result.issues
    assert "test-secret" not in result.model_dump_json()


@pytest.mark.parametrize("provider_response", [
    httpx.Response(401, text="private-provider-body test-secret"),
    httpx.Response(429, text="private-provider-body test-secret"),
    httpx.Response(200, json={"candidates": []}),
    httpx.Response(200, json={"candidates": [17]}),
    httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [17]}}]}),
    httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "not JSON"}]}}]}),
    response(finish="MAX_TOKENS"),
    response(finish="SAFETY"),
])
def test_provider_failures_are_not_clean_results_or_leaked(provider_response):
    result = run("Tôi học.", lambda _: provider_response)
    assert result.meta.status == "unavailable"
    assert result.meta.chunks_checked == 0
    assert sum(result.meta.failure_reasons.values()) == 1
    assert "private-provider-body" not in result.model_dump_json()
    assert "test-secret" not in result.model_dump_json()


def test_successful_reviews_are_cached_but_changed_context_is_not():
    calls = []
    def handler(request):
        calls.append(request)
        return response([edit()])
    first = run("Tôi đã đã học.", handler)
    second = run("Tôi đã đã học.", handler)
    assert first.meta.cache_hits == 0
    assert second.meta.cache_hits == 1
    assert len(calls) == 1
    run("Tôi đã đã học. Tôi ngủ.", handler)
    run("Tôi đã đã học.", handler, config=GrammarConfig(api_key="another-key"))
    run("Tôi đã đã học.", handler, config=GrammarConfig(api_key="test-secret", cache_seconds=0))
    assert len(calls) == 4


def test_deadline_cancels_inflight_work_and_returns_completed_chunks():
    cancelled = []
    async def handler(request):
        payload = json.loads(json.loads(request.content)["contents"][0]["parts"][0]["text"])
        sid = payload["targets"][0]["sentence_id"]
        if sid == 0:
            return response([edit()])
        try:
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            cancelled.append(sid)
            raise
        return response()
    result = run("Tôi đã đã học. Tôi ngủ.", handler,
                 config=GrammarConfig(api_key="test-secret", chunk_chars=15, deadline=0.08))
    assert result.meta.status == "partial"
    assert result.meta.chunks_checked == 1
    assert result.meta.failure_reasons == {"timeout": 1}
    assert "1/2" in result.meta.message
    assert "quá thời gian chờ" in result.meta.message
    assert len(result.issues) == 1
    assert cancelled == [1]


def test_chunk_concurrency_is_bounded():
    active = peak = 0
    async def handler(_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return response()
    result = run("Tôi học. " * 8, handler,
                 config=GrammarConfig(api_key="test-secret", chunk_chars=10, concurrency=3))
    assert result.meta.status == "complete"
    assert peak == 3
    assert result.meta.chunks_checked == 8


def test_slow_provider_has_timeout_status():
    async def handler(_):
        await asyncio.sleep(2)
        return response()
    result = run("Tôi học.", handler, config=GrammarConfig(api_key="test-secret", deadline=0.03))
    assert result.meta.status == "timeout"
    assert result.meta.elapsed_ms < 1000
    assert result.meta.failure_reasons == {"timeout": 1}


def test_partial_rate_limit_reports_actual_incomplete_chunk_and_keeps_valid_edits():
    def handler(request):
        payload = json.loads(json.loads(request.content)["contents"][0]["parts"][0]["text"])
        if payload["targets"][0]["sentence_id"] == 0:
            return response([edit()])
        return httpx.Response(429, text="secret provider details")
    result = run("Tôi đã đã học. Tôi ngủ.", handler,
                 config=GrammarConfig(api_key="test-secret", chunk_chars=15))
    assert result.meta.status == "partial"
    assert len(result.issues) == 1
    assert result.meta.failure_reasons == {"rate_limit": 1}
    assert "1/2" in result.meta.message
    assert "giới hạn lượt gọi" in result.meta.message
    assert "secret provider details" not in result.model_dump_json()


@pytest.mark.parametrize(("finish", "failure"), [("MAX_TOKENS", "output_truncated"), ("SAFETY", "blocked_response")])
def test_incomplete_provider_generation_has_specific_failure_reason(finish, failure):
    result = run("Tôi học.", lambda _: response(finish=finish))
    assert result.meta.status == "unavailable"
    assert result.meta.failure_reasons == {failure: 1}


def test_sentence_chunks_keep_adjacent_context_and_original_offsets():
    text = "😀 Tôi học.\n\nTôi ngủ. Tôi đọc sách."
    spans, chunks = sentence_chunks(text, 12)
    assert [text[slice(*span)] for span in spans] == ["😀 Tôi học.", "Tôi ngủ.", "Tôi đọc sách."]
    assert chunks == [[0], [1], [2]]


def test_combined_api_runs_branches_concurrently_and_keeps_conflicts(monkeypatch):
    from api import main
    reached = threading.Event()
    source = "Tôi đã đã học."
    spelling = IssueItem(id="spell", category="spelling", sentence_index=0, wrong="đã",
                         right="đang", span=(4, 6), reason="Test", application="verbatim")
    grammar = IssueItem(id="grammar", category="grammar", sentence_index=0, wrong="đã đã",
                        right="đã", span=(4, 9), reason="Test", application="verbatim")
    def local(*_):
        assert reached.wait(2), "Grammar must start before local completion"
        return CheckResponse(lang="vi", lang_label="Tiếng Việt", original_text=source,
            corrected_text="Tôi đang đã học.", word_count=4, issues=[spelling],
            meta={"model": "stub", "gen_source": "stub", "elapsed_ms": 1, "n_sentences": 1})
    async def llm(text):
        reached.set()
        return GrammarResponse(original_text=text, issues=[grammar],
                               meta=GrammarMeta(status="complete", message="Done"))
    monkeypatch.setattr(main, "check_paragraph", local)
    monkeypatch.setattr(main, "check_vi_grammar", llm)
    result = TestClient(main.app).post("/api/check", json={"text": source, "lang": "vi"})
    assert result.status_code == 200
    data = result.json()
    assert data["issue_counts"] == {"all": 1, "spelling": 1, "grammar": 0}
    assert data["alternatives"][0]["id"] == "grammar"
    assert data["meta"]["grammar"]["conflict_count"] == 1


def test_grammar_endpoint_is_available_without_local_models():
    from api.main import app
    client = TestClient(app)
    result = client.post("/api/check/grammar", json={"text": "Tôi học.", "lang": "vi"})
    assert result.status_code == 200
    assert result.json()["meta"]["status"] == "unavailable"
    english = client.post("/api/check/grammar", json={"text": "I go.", "lang": "en"})
    assert english.json()["meta"]["status"] == "not_applicable"
    assert client.post("/api/check/grammar", json={"text": " "}).status_code == 422


def test_disabled_combined_api_never_calls_grammar(monkeypatch):
    from api import main
    def local(text, lang, mode):
        return CheckResponse(lang=lang, lang_label="Tiếng Việt", original_text=text,
            corrected_text=text, word_count=2, issues=[],
            meta={"model": "stub", "gen_source": "stub", "elapsed_ms": 0, "n_sentences": 1})
    monkeypatch.setattr(main, "check_paragraph", local)
    monkeypatch.setattr(main, "check_vi_grammar", lambda _: pytest.fail("Grammar disabled"))
    result = TestClient(main.app).post("/api/check", json={"text": "Tôi học.", "lang": "vi", "vi_grammar": False})
    assert result.status_code == 200
    assert result.json()["meta"]["grammar"]["status"] == "disabled"
