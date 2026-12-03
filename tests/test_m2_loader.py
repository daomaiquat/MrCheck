import pytest

from en.data.m2_loader import M2Loader


def test_parse_single_sentence():
    content = (
        "S Tim Cook are the CEO of Apple Inc.\n"
        "A 2 3|||R:VERB:SVA|||is|||REQUIRED|||-NONE-|||0\n"
    )

    examples = M2Loader().parse(content)

    assert len(examples) == 1
    assert examples[0].source == "Tim Cook are the CEO of Apple Inc."
    assert len(examples[0].edits) == 1

    edit = examples[0].edits[0]
    assert edit.start == 2
    assert edit.end == 3
    assert edit.error_type == "R:VERB:SVA"
    assert edit.correction == "is"
    assert edit.required == "REQUIRED"
    assert edit.comment == "-NONE-"
    assert edit.annotator_id == "0"


def test_parse_multiple_edits():
    content = (
        "S She go to school yesterday .\n"
        "A 1 2|||R:VERB|||went|||REQUIRED|||-NONE-|||0\n"
        "A 4 5|||R:OTHER|||.|||REQUIRED|||-NONE-|||0\n"
    )

    examples = M2Loader().parse(content)

    assert len(examples) == 1
    assert len(examples[0].edits) == 2
    assert examples[0].edits[0].correction == "went"
    assert examples[0].edits[1].correction == "."


def test_parse_multiple_sentences():
    content = (
        "S First sentence .\n"
        "A 1 2|||R:OTHER|||!|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S Second sentence .\n"
        "A 0 1|||R:OTHER|||Another|||REQUIRED|||-NONE-|||1\n"
    )

    examples = M2Loader().parse(content)

    assert len(examples) == 2
    assert examples[0].source == "First sentence ."
    assert examples[1].source == "Second sentence ."


def test_parse_multiple_annotators():
    content = (
        "S She go home .\n"
        "A 1 2|||R:VERB|||goes|||REQUIRED|||-NONE-|||0\n"
        "A 1 2|||R:VERB|||went|||REQUIRED|||-NONE-|||1\n"
    )

    examples = M2Loader().parse(content)

    assert len(examples[0].edits) == 2
    assert examples[0].edits[0].annotator_id == "0"
    assert examples[0].edits[1].annotator_id == "1"


def test_parse_empty_content():
    assert M2Loader().parse("") == []


def test_annotation_before_sentence():
    content = "A 0 1|||R:OTHER|||Hello|||REQUIRED|||-NONE-|||0"

    with pytest.raises(ValueError):
        M2Loader().parse(content)


def test_invalid_annotation_format():
    content = (
        "S Hello world .\n"
        "A 0 1|||R:OTHER|||Hi\n"
    )

    with pytest.raises(ValueError):
        M2Loader().parse(content)


def test_invalid_annotation_span():
    content = (
        "S Hello world .\n"
        "A x 1|||R:OTHER|||Hi|||REQUIRED|||-NONE-|||0\n"
    )

    with pytest.raises(ValueError):
        M2Loader().parse(content)


def test_invalid_negative_span():
    content = (
        "S Hello world .\n"
        "A -1 1|||R:OTHER|||Hi|||REQUIRED|||-NONE-|||0\n"
    )

    with pytest.raises(ValueError):
        M2Loader().parse(content)


def test_reject_non_string():
    with pytest.raises(TypeError):
        M2Loader().parse(123)

def test_parse_noop_annotation():
    content = (
        "S This sentence is correct .\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"
    )

    examples = M2Loader().parse(content)

    assert len(examples) == 1
    assert len(examples[0].edits) == 1

    edit = examples[0].edits[0]
    assert edit.start == -1
    assert edit.end == -1
    assert edit.error_type == "noop"
    assert edit.correction == "-NONE-"        