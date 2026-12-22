"""Test contract API không cần torch: token-diff span, nhận diện ngôn ngữ, schema.

Các test chỉ import module thuần (`api.text_diff`, `api.language_detection`,
`api.schemas`) để chạy được trên CI không có model.
"""

import pytest

from api.language_detection import detect_language
from api.schemas import CATEGORY_LABELS, CheckRequest, CheckResponse, IssueItem
from api.text_diff import DiffReasons, apply_issues, diff_issues, tokenize_with_offsets

REASONS = DiffReasons(replace="replace", delete="delete", insert="insert")


def _diff(source: str, target: str, base: int = 0, category: str = "grammar"):
    rows = tokenize_with_offsets(source)
    before = [row[0] for row in rows]
    offsets = [(row[1], row[2]) for row in rows]
    after = [row[0] for row in tokenize_with_offsets(target)]
    return diff_issues(
        before,
        after,
        offsets,
        base=base,
        sentence_index=0,
        sentence_end=len(source),
        default_category=category,
        reasons=REASONS,
        id_prefix="t",
    )


def test_diff_replace_span_and_rebuild():
    issues = _diff("Yesterday I go to school.", "Yesterday I went to school.")

    assert len(issues) == 1
    issue = issues[0]
    assert issue["wrong"] == "go"
    assert issue["right"] == "went"
    assert issue["span"] == (12, 14)
    assert issue["category"] == "grammar"

    rebuilt = apply_issues("Yesterday I go to school.", issues)
    assert rebuilt == "Yesterday I went to school."


def test_diff_replace_span_shifts_with_sentence_base():
    issues = _diff("Yesterday I go to school.", "Yesterday I went to school.", base=100)

    assert issues[0]["span"] == (112, 114)


def test_diff_delete_and_insert_keep_neighbors():
    delete_issues = _diff("I saw the the movie.", "I saw the movie.")
    assert delete_issues == [
        {
            "id": "t-0-0",
            "category": "grammar",
            "sentence_index": 0,
            "wrong": "the",
            "right": "",
            "reason": "delete",
            "span": (10, 13),
        }
    ]
    assert apply_issues("I saw the the movie.", delete_issues) == "I saw the movie."

    insert_issues = _diff("I saw movie.", "I saw a movie.")
    assert insert_issues[0]["wrong"] == ""
    assert insert_issues[0]["right"] == "a"
    assert insert_issues[0]["reason"] == "insert"
    assert insert_issues[0]["span"] == (6, 6)
    assert apply_issues("I saw movie.", insert_issues) == "I saw a movie."


def test_diff_replaces_duplicate_run_in_one_opcode():
    issues = _diff("I saw the the movie.", "I saw a movie.")

    assert len(issues) == 1
    assert issues[0]["wrong"] == "the the"
    assert issues[0]["right"] == "a"
    assert issues[0]["reason"] == "replace"
    assert issues[0]["span"] == (6, 13)

    assert apply_issues("I saw the the movie.", issues) == "I saw a movie."


def test_diff_insert_at_sentence_end_uses_empty_span():
    issues = _diff("Tôi đi học", "Tôi đi học .")

    assert len(issues) == 1
    start, end = issues[0]["span"]
    assert start == end == len("Tôi đi học")
    assert issues[0]["right"] == "."
    assert issues[0]["reason"] == "insert"

    rebuilt = apply_issues("Tôi đi học", issues)
    assert rebuilt == "Tôi đi học ."


def test_diff_long_replace_keeps_grammar_category():
    source = "alpha beta gamma delta epsilon zeta end"
    target = "one two end"
    issues = _diff(source, target)

    assert len(issues) == 1
    assert issues[0]["category"] == "grammar"
    assert issues[0]["wrong"] == "alpha beta gamma delta epsilon zeta"
    assert issues[0]["right"] == "one two"

    assert apply_issues(source, issues) == target


def test_apply_issues_keeps_text_without_issues():
    assert apply_issues("Văn bản sạch.", []) == "Văn bản sạch."


def test_apply_issues_rejects_overlapping_spans():
    overlapping = [
        {"wrong": "a", "right": "x", "span": (0, 3)},
        {"wrong": "b", "right": "y", "span": (1, 2)},
    ]
    with pytest.raises(ValueError, match="chồng lấn"):
        apply_issues("abc", overlapping)


def test_apply_issues_shifted_span_targets_right_slice():
    issues = _diff("một ghi chú ngắn", "một ghi chú dài")
    shifted = [{**issue, "span": (issue["span"][0] + 4, issue["span"][1] + 4)} for issue in issues]

    rebuilt = apply_issues("... một ghi chú ngắn ...", shifted)
    assert rebuilt == "... một ghi chú dài ..."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Cuối tuần này mình cần sữa lại bài.", "vi"),
        ("Tôi muốn xắp xếp lịch học.", "vi"),
        ("Yesterday I go to the office early.", "en"),
        ("Hello there, this is a test.", "en"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_issue_item_fills_category_label():
    item = IssueItem(
        id="vi-0-0",
        category="spelling",
        sentence_index=0,
        wrong="sữa",
        right="sửa",
        reason="đề xuất",
        span=(10, 13),
    )
    assert item.category_label == CATEGORY_LABELS["spelling"]


def test_issue_item_rejects_inverted_span():
    with pytest.raises(ValueError, match="span"):
        IssueItem(
            id="vi-0-0",
            category="spelling",
            sentence_index=0,
            wrong="sữa",
            right="sửa",
            reason="đề xuất",
            span=(13, 10),
        )


def test_check_request_rejects_blank_and_oversize():
    with pytest.raises(ValueError):
        CheckRequest(text="   ")
    with pytest.raises(ValueError):
        CheckRequest(text="a" * 6001)


def test_check_request_defaults_to_final_vietnamese_selector():
    assert CheckRequest(text="Tôi đọc sách.").vi_mode == "edit_qwen"


@pytest.mark.parametrize("category", ["spelling", "grammar"])
def test_issue_exposes_category_without_certainty_tier(category):
    issue = IssueItem(id="t", category=category, sentence_index=0,
                     wrong="x", right="s", reason="Suggestion", span=(0, 1))
    assert issue.category_label == CATEGORY_LABELS[category]
    assert "tier" not in issue.model_dump()


def test_issue_rejects_structure_as_a_separate_category():
    with pytest.raises(ValueError, match="category"):
        IssueItem(id="t", category="structure", sentence_index=0,
                  wrong="x", right="s", reason="Suggestion", span=(0, 1))


def test_check_response_serializes_counts_by_category():
    issues = [IssueItem(id=f"t-{index}", category=category, sentence_index=0,
                       wrong="x", right="s", reason="Suggestion", span=(index, index + 1))
              for index, category in enumerate(["spelling", "grammar", "grammar", "grammar"])]
    response = CheckResponse(lang="vi", lang_label="Tiếng Việt", original_text="xxxx",
                             corrected_text="ssss", word_count=1, issues=issues,
                             meta={"model": "stub", "gen_source": "stub", "elapsed_ms": 0, "n_sentences": 1})
    payload = response.model_dump()
    assert payload["issue_counts"] == {"all": 4, "spelling": 1, "grammar": 3}
    assert len(payload["issues"]) == 4
