"""Unit tests for TV1 Week-1 deliverables: vi/data/* and vi/ner_extractor.py."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from vi.data import (
    NoiseSlot,
    ParagraphRecord,
    apply_span_replacements,
    build_paragraph_record,
    normalize_nfc,
    read_paragraphs_jsonl,
    split_sentences_with_spans,
    write_paragraphs_jsonl,
)
from vi.data.grammar_noise import (
    HOLDOUT_GRAMMAR_TEMPLATES,
    SEEN_GRAMMAR_TEMPLATES,
    build_grammar_dataset,
    inject_grammar_noise,
    load_vgec_forge_jsonl,
)
from vi.data.ngram_overlap import ReferenceNGramIndex, filter_overlapping_records
from vi.data.vilexnorm_loader import extract_lexnorm_slots, load_vilexnorm_split
from vi.data.vsec_loader import align_vsec_annotations, load_vsec_entries
from vi.data.wiki_noise import (
    CleanArticleParagraph,
    build_wiki_spelling_dataset,
    inject_spelling_noise,
    split_by_article,
)
from vi.ner_extractor import (
    extract_entities,
    multiset_signature,
    normalize_entity_value,
    preserves_entities,
)


def test_splitter_edge_cases():
    text = (
        'Tại TP.HCM, dân số đạt 1.000 người... rồi tăng vọt! '
        'Ông nói: "Giá tăng 3.14%." Sau đó dừng lại...\n'
        'Câu cuối thiếu dấu kết thúc'
    )
    spans = split_sentences_with_spans(text)
    sents = [text[s:e] for s, e in spans]
    assert len(sents) == 4
    assert sents[0] == "Tại TP.HCM, dân số đạt 1.000 người... rồi tăng vọt!"
    assert sents[1] == 'Ông nói: "Giá tăng 3.14%."'
    assert sents[2] == "Sau đó dừng lại..."
    assert sents[3] == "Câu cuối thiếu dấu kết thúc"
    assert split_sentences_with_spans("") == []
    assert split_sentences_with_spans("   \n  ") == []


def test_splitter_repeated_sentence_offsets():
    text = "Hôm nay trời đẹp. Hôm nay trời đẹp."
    spans = split_sentences_with_spans(text)
    assert spans == [[0, 17], [18, 35]]


def test_apply_span_replacements_exact_roundtrip():
    clean = "Sinh viên đang học lập trình và phân tích dữ liệu tại Hà Nội."
    edits = [
        (0, 4, "Sjnh", "spell", "C", "adjacent"),
        (32, 36, "phan", "spell", "A", "drop_tone"),
    ]
    noisy, slots = apply_span_replacements(clean, edits)
    assert len(slots) == 2
    for slot in slots:
        slot.validate(noisy)
    # Reconstruct from right to left
    reconstructed = noisy
    for slot in sorted(slots, key=lambda x: x.pos[0], reverse=True):
        s, e = slot.pos
        reconstructed = reconstructed[:s] + slot.gold + reconstructed[e:]
    assert reconstructed == clean


def test_vsec_nfc_realignment_and_stratified_split(tmp_path: Path):
    # NFD decomposed text should normalize to NFC and align accurately
    nfd_text = unicodedata.normalize("NFD", "Môi trường xanh, sạch, đẹp.")
    nfd_syl1 = unicodedata.normalize("NFD", "Môi")
    nfd_syl2 = unicodedata.normalize("NFD", "truờng")  # intentionally misspelled
    anns = [
        {"id": 1, "current_syllable": nfd_syl1, "is_correct": True, "alternative_syllables": []},
        {"id": 2, "current_syllable": nfd_syl2, "is_correct": False, "alternative_syllables": ["trường"]},
        {"id": 3, "current_syllable": "xanh,", "is_correct": True, "alternative_syllables": []},
    ]
    # Note: replace "trường" with "truờng" in source text to match realistic VSEC error sentence
    src_nfd = unicodedata.normalize("NFD", "Môi truờng xanh, sạch, đẹp.")
    text_nfc, slots, multi = align_vsec_annotations(src_nfd, anns)
    assert text_nfc == normalize_nfc(src_nfd)
    assert len(slots) == 1
    s, e = slots[0].pos
    assert text_nfc[s:e] == normalize_nfc("truờng")
    assert slots[0].gold == "trường"
    assert multi[0].alternatives == ["trường"]

    # Export / stratified split check
    jsonl_path = tmp_path / "vsec.jsonl"
    rows = []
    for i in range(6):
        rows.append(
            json.dumps(
                {
                    "text": f"Câu số {i} có loi chính tả.",
                    "annotations": [
                        {"id": 1, "current_syllable": "Câu", "is_correct": True, "alternative_syllables": []},
                        {"id": 2, "current_syllable": "số", "is_correct": True, "alternative_syllables": []},
                        {"id": 3, "current_syllable": str(i), "is_correct": True, "alternative_syllables": []},
                        {"id": 4, "current_syllable": "có", "is_correct": True, "alternative_syllables": []},
                        {"id": 5, "current_syllable": "loi", "is_correct": False, "alternative_syllables": ["lỗi"]},
                    ],
                },
                ensure_ascii=False,
            )
        )
    jsonl_path.write_text("\n".join(rows), encoding="utf-8")
    entries = load_vsec_entries(jsonl_path, tune_ratio=0.5, seed=7)
    assert sum(1 for e in entries if e.record.split == "tune") == 3
    assert sum(1 for e in entries if e.record.split == "final") == 3


def test_vilexnorm_loader_and_diff(tmp_path: Path):
    csv_path = tmp_path / "dev.csv"
    csv_path.write_text(
        ",original,normalized\n"
        '0,"Hôm nay ko đi hc đc.","Hôm nay không đi học được."\n',
        encoding="utf-8",
    )
    entries = load_vilexnorm_split(csv_path, split="tune")
    assert len(entries) == 1
    rec = entries[0].record
    assert rec.split == "tune"
    assert len(rec.noise_slots) >= 1
    slots = extract_lexnorm_slots("ko đc", "không được")
    assert len(slots) == 1 and slots[0].gold == "không được"

    # Pure insertion must still produce non-empty span (pos[0] < pos[1])
    ins_slots = extract_lexnorm_slots("đã nư em á", "đã cái nư em á")
    assert len(ins_slots) == 1
    assert ins_slots[0].pos[0] < ins_slots[0].pos[1]
    assert ins_slots[0].gold == "đã cái"


def test_wiki_noise_levels_and_article_split():
    articles = [
        CleanArticleParagraph(
            article_id="art_1",
            title="Bài 1",
            text="Mọi người không thể bỏ qua việc phát triển giáo dục tại Việt Nam. Thời gian qua rất nhiều học sinh đã đạt thành tích cao.",
        ),
        CleanArticleParagraph(
            article_id="art_1",
            title="Bài 1",
            text="Công việc nghiên cứu cần sự kiên nhẫn và chính xác. Ngoài ra gia đình luôn là chỗ dựa vững chắc cho sinh viên.",
        ),
        CleanArticleParagraph(
            article_id="art_2",
            title="Bài 2",
            text="Thành phố Hồ Chí Minh phát triển nhanh chóng trong những năm gần đây. Nhiều tuyến đường mới được xây dựng phục vụ người dân.",
        ),
    ]
    splits = split_by_article(articles, ratios={"train": 0.0, "tune": 0.5, "final": 0.5}, seed=42)
    tune_arts = {a.article_id for a in splits["tune"]}
    final_arts = {a.article_id for a in splits["final"]}
    assert tune_arts.isdisjoint(final_arts)

    for lvl in ("A", "B", "C"):
        noisy, slots = inject_spelling_noise(articles[0].text, level=lvl, seed=42)
        assert noisy != articles[0].text
        assert len(slots) >= 1
        for slot in slots:
            slot.validate(noisy)

    ds = build_wiki_spelling_dataset(splits["tune"], split="tune", seed=42)
    assert any(r.origin == "wiki_clean" and r.noise_slots == [] for r in ds)
    assert any(r.origin == "wiki_spell_B" for r in ds)


def test_grammar_noise_holdout_enforcement_and_vgec_adapter(tmp_path: Path):
    clean = (
        "Tôi mua một chiếc bàn gỗ nhỏ ở cửa hàng. "
        "Vì trời mưa, nên đường rất trơn. "
        "Anh ấy đã hoàn thành bài tập. "
        "Sự kiện diễn ra vào ngày hôm qua tại Hà Nội."
    )
    # Blocking hold-out templates in tune/train
    with pytest.raises(ValueError, match="Hold-out"):
        inject_grammar_noise(clean, templates=("G4",), split="tune")
    with pytest.raises(ValueError, match="Hold-out"):
        inject_grammar_noise(clean, templates=("G5",), split="train")

    # "Tuy nhiên," must not trigger G2/G5 "Tuy <clause>" rules
    tuy_nhien_text = "Tuy nhiên, đặc điểm này ngày càng rõ rệt hơn."
    noisy_tn, slots_tn = inject_grammar_noise(tuy_nhien_text, templates=("G2", "G5"), split="final")
    assert noisy_tn == tuy_nhien_text and slots_tn == []

    noisy_tune, slots_tune = inject_grammar_noise(clean, templates=SEEN_GRAMMAR_TEMPLATES, split="tune", max_edits=3)
    assert all(s.template in SEEN_GRAMMAR_TEMPLATES for s in slots_tune)
    assert len(slots_tune) >= 2

    noisy_hold, slots_hold = inject_grammar_noise(clean, templates=HOLDOUT_GRAMMAR_TEMPLATES, split="final", max_edits=3)
    assert all(s.template in HOLDOUT_GRAMMAR_TEMPLATES for s in slots_hold)
    assert len(slots_hold) >= 2

    art = [CleanArticleParagraph("a1", "Test", clean)]
    final_ds = build_grammar_dataset(art, split="final")
    origins = {r.origin for r in final_ds}
    assert "wiki_grammar_seen" in origins
    assert "wiki_grammar_holdout" in origins

    # Test vgec-forge adapter
    forge_path = tmp_path / "vgec.jsonl"
    forge_path.write_text(
        json.dumps(
            {
                "ID": 120001,
                "Input": "Anh ấy ngồi trước một chiếc gỗ bàn để làm bài tập.",
                "Output": {
                    "Error_Type_Id": 2,
                    "Fixed Sentence": ["Anh ấy ngồi trước một chiếc bàn gỗ để làm bài tập."],
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    forge_recs = load_vgec_forge_jsonl(forge_path, split="tune")
    assert len(forge_recs) == 1
    assert len(forge_recs[0].noise_slots) == 1
    assert forge_recs[0].noise_slots[0].template == "vgec_label_2_phrase_structure"


def test_ngram_overlap_detection_and_filtering():
    idx = ReferenceNGramIndex(ngram_size=5, min_sent_tokens=5)
    idx.add_texts("bmd1905", ["Hệ thống giao thông công cộng tại thành phố phát triển rất nhanh trong thập kỷ qua."])
    idx.mark_unchecked("private_corpus", "not downloaded")

    rec_overlap = build_paragraph_record(
        "p_dup",
        "Hệ thống giao thông công cộng tại thành phố phát triển rất nhanh trong thập kỷ qua. Một câu mới khác.",
        split="final",
        origin="wiki_clean",
    )
    rec_clean = build_paragraph_record(
        "p_ok",
        "Nghiên cứu khoa học cơ bản cần được đầu tư dài hạn và bài bản.",
        split="final",
        origin="wiki_clean",
    )
    kept, report = filter_overlapping_records([rec_overlap, rec_clean], idx)
    assert [r.para_id for r in kept] == ["p_ok"]
    assert report.flagged_paragraphs == 1
    assert report.exact_match_paragraphs == 1
    assert "private_corpus (not downloaded)" in report.unchecked_sources


def test_ner_extractor_stub_and_multiset():
    assert normalize_entity_value("1.000", "NUM") == "1000"
    assert normalize_entity_value("năm 1970", "DATE") == "1970"
    assert normalize_entity_value("TP.HCM", "LOC") == "tphcm"

    ents = extract_entities("Tại TP.HCM năm 1970 có khoảng 1.000 học sinh tham dự.")
    norms = {e.normalized for e in ents}
    assert {"tphcm", "1970", "1000"} <= norms

    ok, reasons = preserves_entities("Tại TP.HCM có 1.000 người.", "Ở TPHCM có 1000 người.")
    assert ok and reasons == []

    bad, reasons_bad = preserves_entities("Tại TP.HCM có 1.000 người.", "Tại TP.HCM có 2.000 người.")
    assert not bad and reasons_bad

    # Grounded exception: edit distance <= 1 when target exists elsewhere in paragraph
    ok_exc, _ = preserves_entities(
        "Tôi gặp anh Minh tại sảnh.",
        "Tôi gặp anh Linh tại sảnh.",
        paragraph_entities=["Linh"],
    )
    assert ok_exc


def test_sample_paragraphs_fixture_if_present(tmp_path: Path):
    sample_path = Path(__file__).resolve().parent.parent / "data_vi" / "sample_paragraphs.jsonl"
    if sample_path.exists():
        records = read_paragraphs_jsonl(sample_path)
        assert len(records) >= 12
        # Ensure write/read roundtrip
        out = tmp_path / "copy.jsonl"
        assert write_paragraphs_jsonl(records, out) == len(records)
