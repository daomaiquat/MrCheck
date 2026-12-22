import json
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from api import dispatcher
from api import vi_edit_mvp as api_edit
from api.main import app
from api.vi_edit_mvp import ViEditMvpCorrector
from api.vi_grammar import GrammarConfig
from api.vi_spelling_context import review_with_llm


from common.manifest import file_sha256
from scripts.vi.run_edit_mvp import group_label
from vi.spelling_e2e.detector import PhoBertInput
from vi.spelling_e2e.context_rerank import ContextChoice, QwenContextReranker, review_context
from vi.spelling_e2e.edit_mvp import BASE_FEATURES, _collect_groups, add_mlm_context, select_sentence
from vi.spelling_e2e.edit_ops import EditOp
from vi.spelling_e2e.edit_qwen import EditChoice, QwenEditJudge, QwenEditPolicy
from vi.spelling_e2e.gold_alignment import edit_record, pair_edits
from vi.spelling_e2e.lm_scoring import LMConfig
from vi.spelling_e2e.mlm_edit_context import score_replacements


@pytest.fixture(autouse=True)
def no_live_grammar_credentials(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("api.vi_grammar._read_env_file", lambda: {})


class FixedSelector:
    threshold = 0.85
    margin = 0.0

    def score(self, values):
        return values[0]


class ContextTokenizer:
    bos_token_id = 0
    eos_token_id = 1
    pad_token_id = 2
    mask_token_id = 3
    unk_token_id = 4
    vocab = {word: index for index, word in enumerate(("anh", "i@@", "eu", "em", "nhất", "yêu", "tiêu"), 5)}

    def get_vocab(self):
        return self.vocab

    def tokenize(self, word):
        return ["i@@", "eu"] if word == "ieu" else [word]

    def convert_tokens_to_ids(self, pieces):
        return [self.vocab.get(piece, self.unk_token_id) for piece in pieces]


def test_mlm_context_shares_masked_neighbors_and_handles_different_bpe_lengths():
    tokenizer = ContextTokenizer()
    calls = []

    def base_model(input_ids, attention_mask):
        calls.extend(ids[mask.bool()].tolist() for ids, mask in zip(input_ids, attention_mask, strict=True))
        return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))

    def lm_head(states):
        assert torch.all(states == tokenizer.mask_token_id)
        logits = torch.zeros((len(states), 12))
        logits[:, tokenizer.vocab["yêu"]] = 3
        logits[:, tokenizer.vocab["tiêu"]] = 1
        return logits

    fills = SimpleNamespace(tokenizer=tokenizer, device="cpu",
                            model=SimpleNamespace(base_model=base_model, lm_head=lm_head))
    mapper = PhoBertInput(tokenizer)
    text = "anh ieu em nhất"
    yev = EditOp(0, 4, 7, "ieu", "yêu")
    tieu = EditOp(0, 4, 7, "ieu", "tiêu")
    insertion = EditOp(0, 10, 10, "", " rất")
    scores = score_replacements(text, [yev, tieu, insertion], mapper, fills)
    assert calls == [[0, 5, 3, 3, 8, 9, 1], [0, 5, 3, 8, 9, 1]]
    assert scores[yev.key][0] == pytest.approx(3)
    assert scores[tieu.key][0] == pytest.approx(1)
    assert insertion.key not in scores
    row = add_mlm_context(proposal(text, group(0, 0.0, yev, insertion)), mapper, fills)
    assert row["groups"][0]["features"][-3:] == pytest.approx([3, scores[yev.key][1], 0.5])


def group(index, score, *edits):
    return {"id": index, "features": [score], "edits": [asdict(edit) for edit in edits],
            "ranks": {"protonx": 0}}


def proposal(text, *groups, span=None):
    return {"text": text, "sent_idx": 0, "groups": groups, "span": span or (0, len(text)),
            "source_status": {"local": "ok", "protonx": "ok"}, "guard_rejections": {}}


def test_proposals_merge_local_and_protonx_and_protect_numbers():
    original = "em đang đoc được 12 trang."
    record = asdict(EditOp(0, 8, 11, "đoc", "đọc", ("mlm",)))
    positions = [{"start": 8, "end": 11, "p_span": 0.9, "rule_copy_mlm": [record]}]
    beams = [{"status": "ok", "eos": True, "hit_output_cap": False,
              "rank": 0, "prediction": "em đang đọc được 21 trang."}]
    groups, rejected = _collect_groups(original, 0, positions, beams, {}, {})
    assert len(groups) == 1
    assert groups[0]["ranks"] == {"mlm": 0, "protonx": 0}
    assert set(groups[0]["edits"][0]["sources"]) == {"mlm", "protonx"}
    assert rejected == {"protected_span": 1}


def test_threshold_conflict_and_grouped_undo():
    shared = EditOp(0, 2, 3, "b", "y")
    result = select_sentence(proposal(
        "a b c d e.",
        group(0, 0.9, EditOp(0, 0, 1, "a", "x"), shared),
        group(1, 0.85, shared, EditOp(0, 4, 5, "c", "z")),
        group(2, 0.86, EditOp(0, 2, 3, "b", "q")),
        group(3, 0.84, EditOp(0, 6, 7, "d", "r")),
    ), FixedSelector())
    assert result["corrected_text"] == "x y z d e."
    assert result["undo_groups"] == [[0, 1, 2]]
    assert [item["reason"] for item in result["decisions"]] == [
        "selected", "conflict", "selected", "below_threshold"]


def test_margin_keeps_ambiguous_span_but_allows_independent_edit():
    selector = FixedSelector()
    selector.margin = 0.05
    text = "anh ieu em mỏi ngày."
    love = EditOp(0, 4, 7, "ieu", "yêu")
    rival = EditOp(0, 4, 7, "ieu", "tiêu")
    independent = EditOp(0, 11, 14, "mỏi", "mỗi")
    row = proposal(text, group(0, 0.90, love), group(1, 0.88, rival), group(2, 0.89, independent))
    result = select_sentence(row, selector)
    assert result["corrected_text"] == "anh ieu em mỗi ngày."
    assert result["decisions"][0]["runner_up_score"] == 0.88
    assert result["decisions"][0]["reason"] == "below_margin"
    assert select_sentence(proposal(text, group(0, 0.90, love), group(1, 0.88, rival)),
                           selector)["reason"] == "below_margin"
    assert select_sentence(proposal(text, group(0, 0.90, love), group(1, 0.83, rival)),
                           selector)["corrected_text"] == "anh yêu em mỏi ngày."


def test_conflicting_insertions_and_guard2_preserve_original():
    insertion = proposal(
        "em đọc sách.",
        group(0, 0.95, EditOp(0, 2, 2, "", " đang")),
        group(1, 0.90, EditOp(0, 2, 2, "", " vừa")),
    )
    assert select_sentence(insertion, FixedSelector())["corrected_text"] == "em đang đọc sách."
    original = "em rất hay đọc sách."
    row = proposal(original, group(0, 0.9, EditOp(0, 3, 7, "rất ", "")),
                   group(1, 0.9, EditOp(0, 7, 11, "hay ", "")))
    result = select_sentence(row, FixedSelector())
    assert result["reason"] == "guard2_keep"
    assert result["corrected_text"] == original
    assert result["edits"] == []


@pytest.mark.parametrize("status", ["too_long", "runtime_error", "no_complete_beam"])
def test_missing_source_keeps_sentence(status):
    row = proposal("em đoc sách", group(0, 0.98, EditOp(0, 3, 6, "đoc", "đọc")))
    row["source_status"]["protonx"] = status
    result = select_sentence(row, FixedSelector())
    assert result["reason"] == "source_fallback"
    assert result["corrected_text"] == row["text"]


def test_train_group_label_uses_partial_and_alternative_references():
    row = {"source": "vsec", "text": "tôy đoc", "target": "tôi đọc", "sent_idx": 0,
           "noise_slots": [{"pos": [0, 3], "gold": "tôi", "gold_alts": ["ta"]},
                           {"pos": [4, 7], "gold": "đọc"}]}
    edits, aligned, ambiguous = pair_edits(row)
    row.update(edits=[edit_record(edit) for edit in edits], aligned_slots=aligned,
               alignment_ambiguous=ambiguous)
    assert group_label(row, group(0, 0.0, EditOp(0, 0, 3, "tôy", "ta"))) == 1
    assert group_label(row, group(1, 0.0, EditOp(0, 0, 3, "tôy", "ta"),
                                  EditOp(0, 4, 7, "đoc", "đốt"))) == 0
    assert group_label({**row, "target": row["text"]},
                       group(0, 0.0, EditOp(0, 0, 3, "tôy", "ta"))) == 0


def test_mvp_http_verbatim_offsets_and_dependency_groups(monkeypatch):
    text = "😀 Câu gốc.  em  đoc sach mỗi ngày.  "
    original = "em  đoc sach mỗi ngày."
    offset = text.index(original)

    class StubBuilder:
        def build(self, value):
            assert value == text
            return [proposal("😀 Câu gốc.", span=(0, 10)),
                    proposal(original, group(0, 0.95, EditOp(0, 4, 7, "đoc", "đọc"),
                                             EditOp(0, 8, 12, "sach", "sách")),
                             span=(offset, offset + len(original)))]

    monkeypatch.setattr(dispatcher, "_vi_edit_mvp", ViEditMvpCorrector(StubBuilder(), FixedSelector()))
    response = TestClient(app).post("/api/check", json={"text": text, "lang": "vi", "vi_mode": "edit_logistic"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["corrected_text"] == "😀 Câu gốc.  em  đọc sách mỗi ngày.  "
    assert result["meta"]["selector"] == "edit_logistic"
    assert result["meta"]["calibrated"] is False
    assert result["issues"][0]["span"] == [offset + 4, offset + 7]
    assert result["meta"]["sentence_decisions"][1]["issue_groups"] == [
        [item["id"] for item in result["issues"]]]


def test_mvp_http_missing_artifact(monkeypatch, tmp_path):
    monkeypatch.setattr(dispatcher, "_vi_edit_mvp", None)
    monkeypatch.setenv("MRCHECK_EDIT_MVP_MODEL_DIR", str(tmp_path))
    response = TestClient(app).post("/api/check", json={"text": "em đọc sách.", "lang": "vi", "vi_mode": "edit_logistic"})
    assert response.status_code == 503


@pytest.mark.parametrize("clue,verdict,reason", [
    ("Tôi múc một thìa pha với nước ấm.", 4.0, "accepted"),
    ("Tôi chấm ngòi bút rồi ký tên.", -4.0, "keep"),
    ("Tôi cất mọi thứ lên kệ.", 0.5, "low_margin"),
    ("Tôi cất mọi thứ lên kệ.", None, "input_budget"),
    ("Tôi cất mọi thứ lên kệ.", float("nan"), "invalid_score"),
    ("Tôi cất mọi thứ lên kệ.", RuntimeError("unavailable"), "judge_error"),
])
def test_qwen_http_reviews_one_near_threshold_edit(monkeypatch, clue, verdict, reason):
    sentence = "😀 Tôi mơ lọ mực trên kệ."
    end = len(sentence)
    text = f" {sentence}\r\n{clue}  Em đọc sach.  "
    clue_start = end + 3
    last = "Em đọc sach."
    last_start = text.index(last)
    rows = [
        proposal(sentence, group(0, 0.83, EditOp(0, 12, 15, "mực", "mật")),
                 group(1, 0.97, EditOp(0, 6, 8, "mơ", "mở")), span=(1, end + 1)),
        proposal(clue, span=(clue_start, clue_start + len(clue))),
        proposal(last, group(0, 0.82, EditOp(0, 7, 11, "sach", "sách")),
                 span=(last_start, last_start + len(last))),
    ]
    calls = []

    def judge(choice, budget):
        calls.append((choice, budget))
        if isinstance(verdict, RuntimeError):
            raise verdict
        return verdict

    corrector = ViEditMvpCorrector(SimpleNamespace(build=lambda _: rows), FixedSelector(), judge=judge)
    monkeypatch.setattr(dispatcher, "_vi_edit_mvp", corrector)
    response = TestClient(app).post("/api/check", json={"text": text, "lang": "vi"})
    assert response.status_code == 200, response.text
    result = response.json()
    keep = sentence.replace("mơ", "mở")
    repair = keep.replace("mực", "mật")
    assert calls == [(EditChoice(keep, repair, "", clue), 512)], result["meta"]
    assert result["corrected_text"] == text.replace(sentence, repair if reason == "accepted" else keep)
    assert result["meta"]["qwen_review"]["reason"] == reason
    assert result["meta"]["selector"] == "edit_qwen"
    if reason == "accepted":
        issue = result["issues"][1]
        assert issue["span"] == [13, 16]
        assert issue["wrong"] == "mực"
        assert "Qwen" in issue["reason"]
        assert result["meta"]["sentence_decisions"][0]["issue_groups"] == [
            [result["issues"][0]["id"]], [issue["id"]],
        ]


def test_qwen_does_not_read_across_blank_line():
    first, last = "Tôi mở lọ mực.", "Tôi pha với nước ấm."
    text = first + "\r\n \r\n" + last
    rows = [proposal(first, group(0, 0.83, EditOp(0, 10, 13, "mực", "mật"))),
            proposal(last, span=(len(text) - len(last), len(text)))]
    corrector = ViEditMvpCorrector(SimpleNamespace(build=lambda _: rows), FixedSelector(),
                                  judge=lambda *_: pytest.fail("Unexpected Qwen call"))
    issues, meta = corrector.correct_paragraph(text, with_qwen=True)
    assert issues == []
    assert meta["qwen_review"] == {"reason": "not_eligible", "judge_requested": False}


def test_qwen_charges_one_forward_and_skips_over_budget():
    class Tokenizer:
        chat_template = "test_template"

        def encode(self, label, *, add_special_tokens):
            assert not add_special_tokens
            return {"A": [1], "B": [2]}[label]

        def apply_chat_template(self, messages, **options):
            assert "lọ mật" in messages[-1]["content"]
            assert not options["enable_thinking"]
            return [4, 5, 6]

    class Model:
        calls = 0

        def eval(self):
            return self

        def __call__(self, *, input_ids, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[4, 5, 6]]
            assert logits_to_keep == 1 and not use_cache
            self.calls += 1
            return SimpleNamespace(logits=torch.tensor([[[0.0, -0.25, 1.5]]]))

    model = Model()
    judge = QwenEditJudge(model, Tokenizer(), LMConfig())
    choice = EditChoice("lọ mực", "lọ mật", "", "Pha nước ấm.")
    assert judge(choice, 2) is None
    assert model.calls == 0
    assert judge(choice, 3) == pytest.approx(1.75)
    assert model.calls == 1


def test_qwen_serving_applies_frozen_policy_and_checks_provenance(monkeypatch, tmp_path):
    selector_path = tmp_path / "selector.json"
    selector_path.write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    calibration_path = tmp_path / "qwen.json"
    config = LMConfig()
    policy = QwenEditPolicy(threshold_band=0.20, min_logit_gap=0.50)
    artifact = {"split": "wiki_calibration", "smoke": False, "selector_sha256": file_sha256(selector_path),
                "policy": asdict(policy), "model": config.model, "revision": config.revision, "dtype": config.dtype,
                "prompt_sha256": "expected-prompt", "model_files_sha256": {"config.json": "expected-model"}}
    calibration_path.write_text(json.dumps(artifact), encoding="utf-8")
    monkeypatch.setenv("MRCHECK_EDIT_MVP_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("MRCHECK_EDIT_QWEN_CALIBRATION", str(calibration_path))
    selector = SimpleNamespace(schema=api_edit.SCHEMA, calibrated=True, verify_provenance=lambda _: None)
    monkeypatch.setattr(api_edit.LogisticSelector, "load", lambda _: selector)
    monkeypatch.setattr(api_edit, "EditProposalBuilder", lambda **_: SimpleNamespace(provenance={}))

    class Judge:
        prompt_sha256 = artifact["prompt_sha256"]
        model_files_sha256 = artifact["model_files_sha256"]

        def __call__(self, choice, max_input_tokens):
            return 0.75

    monkeypatch.setattr(QwenEditJudge, "load", lambda _: Judge())
    corrector = ViEditMvpCorrector()
    corrector.load()
    assert corrector.qwen_policy == policy
    assert corrector._judge(EditChoice("A", "B", "", "context"), 512) == 0.75

    selector_path.write_text('{"changed":true}', encoding="utf-8")
    mismatch = ViEditMvpCorrector()
    mismatch.load()
    with pytest.raises(ValueError, match="calibration is unavailable"):
        mismatch.warmup_qwen()


@pytest.mark.parametrize("option,word,status,changes", [
    (1, "chợ", "complete", 1),
    (2, "chơ", "complete", 1),
    (0, "chơi", "complete", 0),
    (3, "chơi", "fallback", 0),
    (None, "chơi", "fallback", 0),
])
def test_hosted_context_http_reconsiders_conflicting_edit_and_preserves_other_edits(
        monkeypatch, option, word, status, changes):
    sentence = "😀 Hôm qua tôi thich đi chơ."
    clue = "Tôi mua hoa quả."
    text = f" {sentence}\r\n  {clue} "
    start = sentence.index("chơ")
    fixed = sentence.index("thich")
    rows = [proposal(sentence, group(0, 0.94, EditOp(0, start, start + 3, "chơ", "chơi")),
                     group(1, 0.88, EditOp(0, start, start + 3, "chơ", "chợ")),
                     group(2, 0.99, EditOp(0, fixed, fixed + 5, "thich", "thích")),
                     span=(1, len(sentence) + 1)),
            proposal(clue, span=(text.index(clue), text.index(clue) + len(clue)))]
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(json.loads(payload["contents"][0]["parts"][0]["text"]))
        assert request.headers["x-goog-api-key"] == "test-key"
        if option is None:
            return httpx.Response(429)
        return _hosted_response([{"task_id": "s0", "option_id": option}])

    monkeypatch.setattr("api.vi_spelling_context.review_with_llm", lambda *args: review_with_llm(
        *args, config=GrammarConfig(api_key="test-key"), transport=httpx.MockTransport(handler)))
    corrector = ViEditMvpCorrector(SimpleNamespace(build=lambda _: rows), FixedSelector())
    monkeypatch.setattr(dispatcher, "_vi_edit_mvp", corrector)
    response = TestClient(app).post("/api/check", json={"text": text, "lang": "vi", "vi_mode": "edit_llm_context"})
    assert response.status_code == 200, response.text
    result = response.json()
    corrected = sentence.replace("thich", "thích")
    assert len(calls) == 1
    task = calls[0]["tasks"][0]
    assert task["context_after"] == clue
    assert [item["sentence"] for item in task["options"]] == [corrected.replace("chơ", alt)
                                                               for alt in ("chơi", "chợ", "chơ")]
    assert result["corrected_text"] == text.replace(sentence, corrected.replace("chơ", word))
    assert result["meta"]["selector"] == "edit_llm_context"
    assert result["meta"]["calibrated"] is False
    assert result["meta"]["llm_review"]["status"] == status
    assert result["meta"]["llm_review"]["changed"] == changes
    assert result["meta"]["sentence_decisions"][0]["issue_groups"] == [[i["id"]] for i in result["issues"]]
    if word != "chơ":
        assert result["issues"][1]["span"] == [start + 1, start + 4]


def _hosted_response(decisions):
    return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": json.dumps({"decisions": decisions})}],
    }}]})


def test_hosted_context_batches_two_disagreements_and_rejects_duplicate_choices():
    first, second = "Tôi đi chơ.", "Bạn cũng đi chơ."
    text = first + "  " + second
    rows = []
    for sentence in (first, second):
        start = sentence.index("chơ")
        best = group(0, 0.99, EditOp(0, start, start + 3, "chơ", "chợ"))
        challenger = group(1, 0.24, EditOp(0, start, start + 3, "chơ", "chơi"))
        challenger["ranks"] = {"mlm": 0, "rule": 0}
        offset = text.index(sentence)
        rows.append(proposal(sentence, best, challenger, span=(offset, offset + len(sentence))))
    selected = [select_sentence(row, FixedSelector()) for row in rows]
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        tasks = json.loads(payload["contents"][0]["parts"][0]["text"])["tasks"]
        calls.append(tasks)
        return _hosted_response([{"task_id": "s0", "option_id": 1},
                                 {"task_id": "s1", "option_id": 1},
                                 {"task_id": "s1", "option_id": 0}])

    result = review_with_llm(text, rows, selected, config=GrammarConfig(api_key="test-key"),
                             transport=httpx.MockTransport(handler))
    assert len(calls) == 1
    assert [item["task_id"] for item in calls[0]] == ["s0", "s1"]
    assert [option["sentence"] for option in calls[0][0]["options"]][:2] == ["Tôi đi chợ.", "Tôi đi chơi."]
    assert [item["corrected_text"] for item in selected] == ["Tôi đi chơi.", "Bạn cũng đi chợ."]
    assert result["status"] == "partial"
    assert result["changed"] == 1
    assert result["failure_reasons"] == {"invalid_or_missing_choice": 1}


def test_hosted_context_without_configuration_keeps_logistic():
    sentence, clue = "Hôm qua tôi đi chơ.", "Tôi mua hoa quả."
    text = f"{sentence} {clue}"
    start = sentence.index("chơ")
    rows = [proposal(sentence, group(0, 0.88, EditOp(0, start, start + 3, "chơ", "chợ"))),
            proposal(clue, span=(len(sentence) + 1, len(text)))]
    selected = [select_sentence(row, FixedSelector()) for row in rows]
    result = review_with_llm(text, rows, selected, config=GrammarConfig(),
                             transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected provider call")))
    assert result["reason"] == "missing_key"
    assert result["requests"] == 0
    assert selected[0]["corrected_text"] == "Hôm qua tôi đi chợ."


def test_context_rerank_keeps_dependent_groups_and_skips_blank_line():
    first, clue = "Tôi thich đi chơ.", "Tôi mua hoa quả."
    typo = first.index("chơ")
    fixed = first.index("thich")
    selected_edit = EditOp(0, typo, typo + 3, "chơ", "chơi")
    alternative = EditOp(0, typo, typo + 3, "chơ", "chợ")
    for separator, edits in [(" ", (selected_edit, EditOp(0, fixed, fixed + 5, "thich", "thích"))),
                             ("\r\n \r\n", (selected_edit,))]:
        text = first + separator + clue
        rows = [proposal(first, group(0, 0.94, *edits), group(1, 0.88, alternative)),
                proposal(clue, span=(len(first) + len(separator), len(text)))]
        selected = [select_sentence(row, FixedSelector()) for row in rows]
        trace = review_context(text, rows, selected, lambda *_: pytest.fail("Unexpected Qwen call"),
                               QwenEditPolicy())
        assert trace == {"reason": "not_eligible", "judge_requested": False}
        assert "chơi" in selected[0]["corrected_text"]


def test_context_rerank_preserves_detector_evidence_and_retains_a_low_scored_challenger():
    first, clue = "Hôm qua tôi đi chơ.", "Tôi hẹn bạn đi dạo."
    text = f"{first} {clue}"
    start = first.index("chơ")
    best = group(0, 0.88, EditOp(0, start, start + 3, "chơ", "chợ"))
    challenger = group(1, 0.24, EditOp(0, start, start + 3, "chơ", "chơi"))
    for item in (best, challenger):
        features = [0.0] * len(BASE_FEATURES)
        features[0] = item["features"][0]
        features[BASE_FEATURES.index("p_span")] = 0.95
        item["features"] = features
    rows = [proposal(first, best, challenger), proposal(clue, span=(len(first) + 1, len(text)))]
    selected = [select_sentence(row, FixedSelector()) for row in rows]
    assert selected[0]["corrected_text"] == "Hôm qua tôi đi chợ."

    def judge(choice, _):
        assert choice.sentences == ("Hôm qua tôi đi chợ.", "Hôm qua tôi đi chơi.")
        return [0.0, 2.0]

    trace = review_context(text, rows, selected, judge, QwenEditPolicy())
    assert trace["action"] == "replace"
    assert selected[0]["corrected_text"] == "Hôm qua tôi đi chơi."


def test_context_reranker_scores_three_labels_in_one_forward():
    class Tokenizer:
        chat_template = "test_template"

        def encode(self, label, *, add_special_tokens):
            assert not add_special_tokens
            return [ord(label) - ord("A")]

        def apply_chat_template(self, messages, **options):
            assert not options["enable_thinking"]
            assert json.loads(messages[-1]["content"])["phuong_an"]["C"] == "đi chợ"
            return [3, 4, 5]

    def forward(**options):
        calls.append(options)
        return SimpleNamespace(logits=torch.tensor([[[0.0, -1.0, 2.5]]]))

    calls = []
    model = SimpleNamespace(eval=lambda: forward)
    ranker = QwenContextReranker(model, Tokenizer(), LMConfig(), {})
    choice = ContextChoice(("đi chơi", "đi chơ", "đi chợ"), "", "Tôi mua hoa quả.")
    assert ranker(choice, 2) is None
    assert ranker(choice, 3) == [0.0, -1.0, 2.5]
    assert len(calls) == 1 and calls[0]["logits_to_keep"] == 1
