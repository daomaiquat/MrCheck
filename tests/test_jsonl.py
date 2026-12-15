import json

import pytest

from common.jsonl import read_jsonl, write_jsonl
from common.schema import CandidateRecord, NoiseSlot, ParagraphRecord


@pytest.fixture
def paragraphs():
    return [
        ParagraphRecord(
            para_id="p1",
            lang="en",
            text="I have a cat.",
            split="tune",
            origin="wi_locness",
            sent_spans=[(0, 13)],
        ),
        ParagraphRecord(
            para_id="p2",
            lang="vi",
            text="Xin chào.",
            split="final",
            origin="custom",
            sent_spans=[(0, 9)],
            noise_slots=[
                NoiseSlot(pos=[4, 8], type="spell", level="vsec", template="replace",
                          gold="chào", gold_alts=["chào", ""]),
                NoiseSlot(pos=[8, 8], type="spell", level="vsec", template="insert", gold="!"),
            ],
        ),
    ]


def test_write_and_read_jsonl(tmp_path, paragraphs):
    path = tmp_path / "nested" / "paragraphs.jsonl"

    write_jsonl(paragraphs, path)
    loaded = read_jsonl(path, ParagraphRecord)

    assert loaded == paragraphs
    en_row, vi_row = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert en_row["noise_slots"] == []
    first_slot, second_slot = vi_row["noise_slots"]
    assert first_slot["pos"] == [4, 8]
    assert first_slot["gold_alts"] == ["chào", ""]
    assert second_slot["pos"] == [8, 8]
    assert "gold_alts" not in second_slot


def test_write_jsonl_creates_parent_directory(tmp_path, paragraphs):
    path = tmp_path / "a" / "b" / "data.jsonl"

    write_jsonl(paragraphs, path)

    assert path.exists()


def test_write_jsonl_one_record_per_line(tmp_path, paragraphs):
    path = tmp_path / "data.jsonl"

    write_jsonl(paragraphs, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(isinstance(json.loads(line), dict) for line in lines)


def test_read_jsonl_skips_blank_lines(tmp_path, paragraphs):
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(record.model_dump_json() for record in paragraphs[:1])
        + "\n\n",
        encoding="utf-8",
    )

    loaded = read_jsonl(path, ParagraphRecord)

    assert loaded == paragraphs[:1]


def test_read_empty_jsonl(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    assert read_jsonl(path, ParagraphRecord) == []


def test_read_invalid_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        '{"para_id":"p1","lang":"en","text":"Hello.",'
        '"split":"tune","origin":"test","sent_spans":[[0,6]]}\n'
        '{invalid}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(path, ParagraphRecord)


def test_read_invalid_schema(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        '{"para_id": "p1", "lang": "fr"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        read_jsonl(path, ParagraphRecord)


def test_write_and_read_candidate_records(tmp_path):
    records = [
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="I has a cat.",
            candidate_text="I have a cat.",
            gen_source="t5",
            beam_rank=0,
            logp_tok=-2.5,
        )
    ]
    path = tmp_path / "candidates.jsonl"

    write_jsonl(records, path)
    loaded = read_jsonl(path, CandidateRecord)

    assert loaded == records


def test_read_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "missing.jsonl", ParagraphRecord)


def test_write_empty_jsonl(tmp_path):
    path = tmp_path / "empty.jsonl"

    write_jsonl([], path)

    assert path.exists()
    assert path.read_text(encoding="utf-8") == ""
