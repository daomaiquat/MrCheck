"""Tests cho Bước 0 — wrapper GECToR tái lập số SELECT đã khóa.

Wrapper là tagger mức token: ứng viên phải là join token nguyên văn của decoder
khóa. Regression giữ đúng ca: chuẩn hóa đầu ra I.4.3 (gộp khoảng trắng trước
dấu câu) đã từng làm méo token và phá số 482/290/1185.
"""

import json
from pathlib import Path

import pytest

import vi.candidate_generators.gector_generator as gector_generator
from common.manifest import file_sha256
from vi.evaluation.verify_gector_wrapper import (EXPECTED, build_paragraphs,
                                                  ensure_decoder,
                                                  wrapper_predictions)


def _write_lock(tmp_path: Path, files: dict[str, bytes]) -> Path:
    checkpoint = tmp_path / "keep_0p5"
    checkpoint.mkdir()
    for name, payload in files.items():
        (checkpoint / name).write_bytes(payload)
    lock = {
        "checkpoint_files_sha256": {name: file_sha256(checkpoint / name)
                                   for name in files if name != "decoder.json"},
        "gector_tune": {"thresholds": {"mode": "non_keep", "detect": 0.2,
                                       "tag": 0.1, "mask_zero_samples": False}},
        "max_rounds": 5,
    }
    lock_path = tmp_path / "selection_lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    (checkpoint / "manifest.json").write_text(json.dumps({"config": {"max_len": 128}}), encoding="utf-8")
    return checkpoint


def test_ensure_decoder_materializes_lock_and_refuses_drift(tmp_path):
    files = {name: b"fixture" for name in
             ("model.pt", "tokenizer_config.json", "vocab.txt", "bpe.codes", "added_tokens.json")}
    checkpoint = _write_lock(tmp_path, files)
    decoder = ensure_decoder(checkpoint, tmp_path / "selection_lock.json")
    assert decoder["max_input_subwords"] == 128 and decoder["punct_mode"] == "keep"
    assert (checkpoint / "decoder.json").exists()
    # idempotent
    assert ensure_decoder(checkpoint, tmp_path / "selection_lock.json") == decoder
    # ensure_decoder không rà lại hash khi decoder.json đã có — việc đó thuộc
    # read_decoder của wrapper (đầu ra sẽ được wrapper dùng thật)
    (checkpoint / "vocab.txt").write_bytes(b"changed")
    assert ensure_decoder(checkpoint, tmp_path / "selection_lock.json") == decoder
    from vi.candidate_generators.gector_generator import read_decoder
    with pytest.raises(ValueError, match="hash mismatch"):
        read_decoder(checkpoint)


def test_build_paragraphs_wraps_each_select_row(tmp_path):
    rows = [{
        "para_id": "vsec_00001", "source": "vsec", "template": "syllable", "sent_idx": 0,
        "text": "Câu có một lỗi chính tã. Câu thứ hai sạch.",
        "target": "Câu có một lỗi chính tả. Câu thứ hai sạch.",
        "noise_slots": [{"pos": [21, 24], "type": "spell", "level": "vsec",
                         "template": "syllable", "gold": "tả", "gold_alts": None}],
    }]
    path = build_paragraphs(rows, tmp_path)
    from common.jsonl import read_jsonl
    from common.schema import ParagraphRecord
    paragraph = read_jsonl(path, ParagraphRecord)[0]
    assert paragraph.split == "tune" and paragraph.lang == "vi" and paragraph.origin == "vsec"
    assert len(paragraph.sent_spans) == 2
    assert paragraph.noise_slots[0].gold == "tả" and paragraph.noise_slots[0].gold_alts is None
    # wrapper đòi sent_spans trùng splitter — build_paragraphs phải đáp ứng
    from common.sentence_splitter import split_sentences_with_spans
    assert paragraph.sent_spans == [tuple(s) for s in split_sentences_with_spans(paragraph.text)]


def test_wrapper_predictions_merges_candidates_and_keeps_original(tmp_path):
    from common.jsonl import write_jsonl
    from common.schema import CandidateRecord
    text = "Câu thứ nhất cần sửa. Câu thứ hai sạch."
    from common.sentence_splitter import split_sentences_with_spans
    spans = split_sentences_with_spans(text)
    rows = [{"para_id": "p1", "source": "vsec", "text": text, "target": text,
             "noise_slots": []}]
    export = tmp_path / "export"
    export.mkdir()
    write_jsonl([CandidateRecord(para_id="p1", sent_id=0,
                                 source_text=text[:spans[0][1]],
                                 candidate_text="Câu thứ nhất đã sửa.",
                                 gen_source="gector_keep_0p5_e8", beam_rank=0)],
                export / "candidates.jsonl")
    (prediction,) = wrapper_predictions(rows, export)
    assert prediction == "Câu thứ nhất đã sửa. Câu thứ hai sạch."


def test_expected_numbers_match_the_locked_select_contract():
    assert EXPECTED == {"tp": 482, "fp": 290, "fn": 1185}


def test_wrapper_exports_verbatim_token_join_not_output_normalization():
    """Regression Bước 0: ứng viên GECToR = join token nguyên văn.

    normalize_generated (I.4.3) gộp "dấu câu rời" vào token trước, làm tokenize
    lệch decoder khóa — wrapper không được áp nó cho tagger mức token.
    """
    source = (Path(gector_generator.__file__)).read_text(encoding="utf-8")
    assert "from common.text_normalizer import" not in source
    assert '" ".join(after)' in source
