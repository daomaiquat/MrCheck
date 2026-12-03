import json

import pytest

from en.data.paragraph_builder import ParagraphBuilder


@pytest.fixture
def builder():
    return ParagraphBuilder()


def test_load_jsonl(tmp_path, builder):
    path = tmp_path / "sample.json"
    records = [
        {"text": "Hello.", "edits": []},
        {"text": "World.", "edits": []},
    ]

    path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    result = builder.load_jsonl(path)

    assert len(result) == 2
    assert result[0]["text"] == "Hello."


def test_load_jsonl_invalid_json(tmp_path, builder):
    path = tmp_path / "invalid.json"
    path.write_text('{"text": "Hello"}\ninvalid', encoding="utf-8")

    with pytest.raises(ValueError):
        builder.load_jsonl(path)


def test_load_jsonl_missing_field(tmp_path, builder):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"text": "Hello"}), encoding="utf-8")

    with pytest.raises(ValueError):
        builder.load_jsonl(path)


def test_replace_edit(builder):
    result = builder.apply_edits(
        "I has a book.",
        [[0, [[2, 5, "have"]]]],
    )

    assert result == "I have a book."


def test_insert_edit(builder):
    result = builder.apply_edits(
        "I want study.",
        [[0, [[7, 7, "to "]]]],
    )

    assert result == "I want to study."


def test_delete_edit(builder):
    result = builder.apply_edits(
        "I really like it.",
        [[0, [[2, 9, ""]]]],
    )

    assert result == "I like it."


def test_ignore_null_correction(builder):
    result = builder.apply_edits(
        "I has a book.",
        [[0, [[2, 5, None]]]],
    )

    assert result == "I has a book."


def test_ignore_other_annotator(builder):
    result = builder.apply_edits(
        "I has a book.",
        [
            [0, [[2, 5, "have"]]],
            [1, [[2, 5, "had"]]],
        ],
        annotator_id=0,
    )

    assert result == "I have a book."


def test_multiple_edits(builder):
    result = builder.apply_edits(
        "I has book",
        [[0, [[2, 5, "have"], [6, 6, "a "]]]],
    )

    assert result == "I have a book"


def test_invalid_offset(builder):
    with pytest.raises(ValueError):
        builder.apply_edits(
            "Hello",
            [[0, [[0, 10, "Hi"]]]],
        )


def test_overlapping_edits(builder):
    with pytest.raises(ValueError):
        builder.apply_edits(
            "abcdef",
            [[0, [[1, 4, "X"], [2, 5, "Y"]]]],
        )


def test_split_paragraphs(builder):
    text = "First paragraph.\nStill first.\n\nSecond paragraph."
    spans = builder.split_paragraphs(text)

    assert [text[start:end] for start, end in spans] == [
        "First paragraph.\nStill first.",
        "Second paragraph.",
    ]


def test_split_paragraphs_multiple_blank_lines(builder):
    text = "First.\n\n\nSecond."
    spans = builder.split_paragraphs(text)

    assert [text[start:end] for start, end in spans] == [
        "First.",
        "Second.",
    ]


def test_split_paragraphs_empty(builder):
    assert builder.split_paragraphs("") == []


def test_split_paragraphs_whitespace_only(builder):
    assert builder.split_paragraphs(" \n\n  \n") == []


def test_split_paragraphs_single_paragraph(builder):
    text = "One paragraph.\nStill one paragraph."
    spans = builder.split_paragraphs(text)

    assert len(spans) == 1
    assert text[spans[0][0]:spans[0][1]] == text


def test_boundary_edit_between_paragraphs(builder):
    text = "First paragraph.\n\nSecond paragraph."
    boundary = text.index("\n\n")

    edits = [[0, [[boundary, boundary + 2, " "]]]]

    assert builder.find_boundary_edits(text, edits) == {0, 1}


def test_boundary_insertion(builder):
    text = "First paragraph.\n\nSecond paragraph."
    boundary = text.index("\n\n") + 1

    edits = [[0, [[boundary, boundary, "new text"]]]]

    assert builder.find_boundary_edits(text, edits) == {0, 1}


def test_edit_inside_paragraph(builder):
    text = "First paragraph.\n\nSecond paragraph."

    edits = [[0, [[6, 15, "sentence"]]]]

    assert builder.find_boundary_edits(text, edits) == set()


def test_ignore_null_boundary_edit(builder):
    text = "First paragraph.\n\nSecond paragraph."
    boundary = text.index("\n\n")

    edits = [[0, [[boundary, boundary + 2, None]]]]

    assert builder.find_boundary_edits(text, edits) == set()


def test_ignore_other_annotator_boundary_edit(builder):
    text = "First paragraph.\n\nSecond paragraph."
    boundary = text.index("\n\n")

    edits = [[1, [[boundary, boundary + 2, " "]]]]

    assert builder.find_boundary_edits(text, edits, 0) == set()


def test_no_boundary_with_single_paragraph(builder):
    text = "Only one paragraph."
    edits = [[0, [[0, 4, "Just"]]]]

    assert builder.find_boundary_edits(text, edits) == set()


def test_build_record(builder):
    record = {
        "id": "sample-1",
        "userid": "user-1",
        "cefr": "B1",
        "text": "I has a book.",
        "edits": [[0, [[2, 5, "have"]]]],
    }

    result = builder.build_record(record)

    assert result["essay_id"] == "sample-1"
    assert len(result["paragraphs"]) == 1
    assert result["paragraphs"][0]["source"] == "I has a book."
    assert result["paragraphs"][0]["gold"] == "I have a book."
    assert result["paragraphs"][0]["excluded"] is False


def test_build_record_multiple_paragraphs(builder):
    record = {
        "id": "sample-2",
        "text": "First paragraph.\n\nSecond paragraph.",
        "edits": [[0, [[6, 15, "sentence"]]]],
    }

    result = builder.build_record(record)

    assert len(result["paragraphs"]) == 2
    assert result["excluded_count"] == 0


def test_build_record_boundary_edit(builder):
    text = "First paragraph.\n\nSecond paragraph."
    boundary = text.index("\n\n")

    record = {
        "id": "sample-3",
        "text": text,
        "edits": [[0, [[boundary, boundary + 2, " "]]]],
    }

    result = builder.build_record(record)

    assert result["excluded_count"] == 2
    assert all(p["excluded"] for p in result["paragraphs"])



def test_build_dataset(tmp_path):
    import json

    from en.data.paragraph_builder import ParagraphBuilder

    data = [
        {
            "id": "essay-1",
            "userid": "user-1",
            "cefr": "A2",
            "text": "I has a book.",
            "edits": [[0, [[2, 5, "have"]]]],
        },
        {
            "id": "essay-2",
            "userid": "user-2",
            "cefr": "B1",
            "text": "She like music.",
            "edits": [[0, [[4, 8, "likes"]]]],
        },
    ]

    path = tmp_path / "sample.dev.json"
    path.write_text(
        "\n".join(json.dumps(item) for item in data),
        encoding="utf-8",
    )

    builder = ParagraphBuilder()
    result = builder.build_dataset([path])

    assert len(result["paragraphs"]) == 2
    assert result["stats"]["essays"] == 2
    assert result["stats"]["paragraphs"] == 2
    assert result["stats"]["matched"] == 2
    assert result["stats"]["mismatched"] == 0
    assert result["stats"]["excluded"] == 0
    assert result["stats"]["alignment_rate"] == 1.0


def test_build_dataset_multiple_files(tmp_path):
    import json

    from en.data.paragraph_builder import ParagraphBuilder

    paths = []

    for index in range(2):
        path = tmp_path / f"{index}.json"
        record = {
            "id": f"essay-{index}",
            "userid": "user",
            "cefr": "A2",
            "text": "I like music.",
            "edits": [],
        }
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)

    result = ParagraphBuilder().build_dataset(paths)

    assert result["stats"]["essays"] == 2
    assert result["stats"]["paragraphs"] == 2
    assert len(result["file_stats"]) == 2


def test_build_dataset_empty_files():
    from en.data.paragraph_builder import ParagraphBuilder

    result = ParagraphBuilder().build_dataset([])

    assert result["paragraphs"] == []
    assert result["file_stats"] == []
    assert result["stats"]["essays"] == 0
    assert result["stats"]["paragraphs"] == 0
    assert result["stats"]["alignment_rate"] == 0.0
