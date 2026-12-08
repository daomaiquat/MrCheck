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
    build_grammar_dataset_scaled,
    build_finetune_corpus,
    build_finetune_pairs,
    inject_grammar_noise,
    inject_grammar_noise_deterministic,
    load_vgec_forge_jsonl,
    spelling_sentence_pairs,
)
from vi.data.ngram_overlap import ReferenceNGramIndex, filter_overlapping_records
from vi.data.vgec_loader import (
    VGECRecord,
    export_vgec_probe,
    load_vgec_records,
    score_vgec_probe,
    split_vgec_probe,
)
from vi.data.spelling_dataset import (
    build_spelling_dataset,
    rebuild_clean_text,
    split_vsec_gector,
)
from vi.data.gector_tags import (
    APPEND_PREFIX,
    DELETE,
    KEEP,
    MAX_ROUNDS,
    REPLACE_PREFIX,
    apply_labels,
    convert_records,
    label_round1,
    refine,
    tokenize,
)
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
        slot.validate_bounds(noisy)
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
            slot.validate_bounds(noisy)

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
    sample_path = Path(__file__).resolve().parent.parent / "data" / "vi" / "benchmarks" / "sample_paragraphs.jsonl"
    if sample_path.exists():
        records = read_paragraphs_jsonl(sample_path)
        assert len(records) >= 12
        # Ensure write/read roundtrip
        out = tmp_path / "copy.jsonl"
        assert write_paragraphs_jsonl(records, out) == len(records)


def test_vsec_deletion_slots_reconstruct_clean_text():
    # Empty-alternative annotations (deletion/merge errors) must produce
    # syllable_delete slots whose removal restores the clean sentence (Plan I.8).
    anns = [
        {"id": 1, "current_syllable": "Tuy", "is_correct": True, "alternative_syllables": []},
        {"id": 2, "current_syllable": "nh", "is_correct": False, "alternative_syllables": [""]},
        {"id": 3, "current_syllable": "iên,", "is_correct": False, "alternative_syllables": ["nhiên,"]},
    ]
    text_nfc, slots, _multi = align_vsec_annotations("Tuy nh iên, mục tiêu.", anns)
    dels = [s for s in slots if s.template == "syllable_delete"]
    subs = [s for s in slots if s.template == "syllable"]
    assert len(dels) == 1 and dels[0].gold == ""
    assert len(subs) == 1 and subs[0].gold == "nhiên,"
    out = text_nfc
    for slot in sorted(slots, key=lambda s: s.pos[0], reverse=True):
        out = out[: slot.pos[0]] + slot.gold + out[slot.pos[1] :]
    assert out == "Tuy nhiên, mục tiêu."


def test_vsec_multi_reference_gold_alts():
    anns = [
        {"id": 1, "current_syllable": "mau", "is_correct": False, "alternative_syllables": ["mua", "mẫu"]},
    ]
    text_nfc, slots, multi = align_vsec_annotations("mau", anns)
    assert slots[0].gold == "mua"
    assert slots[0].gold_alts == ["mua", "mẫu"]
    assert multi[0].alternatives == ["mua", "mẫu"]
    # single-reference slots keep gold_alts=None
    anns2 = [{"id": 1, "current_syllable": "loi", "is_correct": False, "alternative_syllables": ["lỗi"]}]
    _, slots2, _ = align_vsec_annotations("loi", anns2)
    assert slots2[0].gold_alts is None


def test_g6_family_seen_templates_injection_and_reconstruction():
    assert "G6a" in SEEN_GRAMMAR_TEMPLATES and "G6b" in SEEN_GRAMMAR_TEMPLATES
    assert "G6" not in SEEN_GRAMMAR_TEMPLATES
    clean = "Lĩnh vực này là xu hướng phát triển mạnh mẽ. Những kết quả đã cho thấy tiềm năng rõ ràng."
    noisy, slots = inject_grammar_noise_deterministic(clean, templates=SEEN_GRAMMAR_TEMPLATES, split="tune")
    assert slots and slots[0].template in ("G6a", "G6b")
    out = noisy
    for slot in sorted(slots, key=lambda s: s.pos[0], reverse=True):
        out = out[: slot.pos[0]] + slot.gold + out[slot.pos[1] :]
    assert out == clean
    # deterministic: two runs agree
    noisy2, slots2 = inject_grammar_noise_deterministic(clean, templates=SEEN_GRAMMAR_TEMPLATES, split="tune")
    assert noisy2 == noisy and [(s.pos, s.gold) for s in slots2] == [(s.pos, s.gold) for s in slots]


def test_g6b_conj_cho_nen_spacing_and_reconstruction():
    clean = "Trời đầu năm mưa nhiều, anh ấy đã đạt thành tích cao trong kỳ thi."
    recs = build_grammar_dataset_scaled(
        [CleanArticleParagraph("a", "T", clean)], split="tune", max_variants=2
    )
    g6b_recs = [r for r in recs if any(s.template == "G6b" for s in r.noise_slots)]
    assert g6b_recs, "G6b phải bắt được dấu phẩy nối hai mệnh đề"
    noisy_text = g6b_recs[0].text
    assert " cho nên " in noisy_text, "G6b phải có space hai bên 'cho nên', không dính chữ"
    for r in recs:
        out = r.text
        for slot in sorted(r.noise_slots, key=lambda s: s.pos[0], reverse=True):
            out = out[: slot.pos[0]] + slot.gold + out[slot.pos[1] :]
        assert out == normalize_nfc(clean)


def test_grammar_scaled_variants_holdout_and_finetune_pairs():
    arts = [
        CleanArticleParagraph(
            "a1",
            "Test",
            "Lĩnh vực này là xu hướng phát triển mạnh mẽ. Anh ấy đã hoàn thành bài tập được giao cho nhóm.",
        ),
        CleanArticleParagraph(
            "a2",
            "Test",
            "Vì trời mưa, nên đường rất trơn. Những học sinh đã đạt thành tích cao trong kỳ thi."),
    ]
    tune_recs = build_grammar_dataset_scaled(arts, split="tune", max_variants=2)
    assert tune_recs
    ids = [r.para_id for r in tune_recs]
    assert any(i.endswith("_gram_seen") for i in ids)
    assert any(i.endswith("_gram_seen_v2") for i in ids)
    assert all(r.origin == "wiki_grammar_seen" for r in tune_recs)
    assert all(s.template in SEEN_GRAMMAR_TEMPLATES for r in tune_recs for s in r.noise_slots)

    final_recs = build_grammar_dataset_scaled(arts, split="final", max_variants=2)
    origins = {r.origin for r in final_recs}
    assert "wiki_grammar_seen" in origins and "wiki_grammar_holdout" in origins
    assert all(s.template in HOLDOUT_GRAMMAR_TEMPLATES for r in final_recs if r.origin == "wiki_grammar_holdout" for s in r.noise_slots)

    pairs = build_finetune_pairs(arts, split="train", clean_every=3)
    assert pairs
    assert all(p["target"] and p["text"] for p in pairs)
    assert any(p["template"] != "clean" for p in pairs)
    with pytest.raises(ValueError):
        build_finetune_pairs(arts, split="tune")


def test_finetune_corpus_expansion_suffix_and_spelling_pairs():
    arts = [
        CleanArticleParagraph(
            "a1", "Test", "Lĩnh vực này là xu hướng phát triển mạnh mẽ. Anh ấy đã hoàn thành bài tập được giao cho nhóm."
        )
    ]
    expansion = [
        CleanArticleParagraph("x9", "Test", "Vì trời mưa, nên đường rất trơn. Những học sinh đã đạt thành tích cao trong kỳ thi.")
    ]
    spelling_records = [
        {
            "para_id": "a1_train_0000_clean",
            "origin": "wiki_clean",
            "text": "Lĩnh vực này là xu hướng phát triển mạnh mẽ. Anh ấy đã hoàn thành bài tập được giao cho nhóm.",
            "sent_spans": [[0, 48], [49, 90]],
        },
        {
            "para_id": "a1_train_0000_spell_A",
            "origin": "wiki_spell_A",
            "text": "Lĩnh vực này là xu hướng phát triển mạnh mẽ. Anh ấy đã hoành thành bài tập được giao cho nhóm.",
            "sent_spans": [[0, 48], [49, 90]],
        },
    ]

    spell_pairs = spelling_sentence_pairs(spelling_records)
    assert len(spell_pairs) == 1
    assert spell_pairs[0]["template"] == "spell_A"
    assert spell_pairs[0]["origin"] == "wiki_spelling_finetune"
    assert spell_pairs[0]["sent_idx"] == 1
    assert spell_pairs[0]["target"] != spell_pairs[0]["text"]

    corpus = build_finetune_corpus(arts, expansion, spelling_records)
    assert corpus
    assert any(str(p["para_id"]).endswith("_x") for p in corpus)
    exp_pairs = [p for p in corpus if str(p["para_id"]).endswith("_x")]
    assert all(str(p["para_id"]).startswith("x9_train_") for p in exp_pairs)
    locked_pairs = [p for p in corpus if p["origin"] == "wiki_grammar_finetune" and not str(p["para_id"]).endswith("_x")]
    spell_in_corpus = [p for p in corpus if p["origin"] == "wiki_spelling_finetune"]
    assert locked_pairs and exp_pairs and spell_in_corpus
    first_spell_idx = corpus.index(spell_in_corpus[0])
    last_exp_idx = max(corpus.index(p) for p in exp_pairs)
    assert first_spell_idx > last_exp_idx


def test_vgec_loader_probe_export_and_scoring(tmp_path: Path):
    src = tmp_path / "vgec.json"
    src.write_text(
        json.dumps(
            [
                {
                    "ID": 1,
                    "Input": "Với những gì là niềm tự hào.",
                    "Output": {
                        "Error_Type_Id": 3,
                        "Fixed Sentence": ["Những gì là niềm tự hào.", "Những gì là niềm tự hào của chúng ta."],
                    },
                },
                {"ID": 2, "Input": "Câu sạch hoàn toàn.", "Output": {"Error_Type_Id": 0, "Fixed Sentence": []}},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    records = load_vgec_records(src)
    assert len(records) == 2
    assert records[0].label == 3 and len(records[0].references) == 2
    assert records[1].is_clean
    n = export_vgec_probe(records, tmp_path / "probe.jsonl")
    assert n == 2
    score = score_vgec_probe(["Những gì là niềm tự hào.", "Câu sạch hoàn toàn."], records)
    assert score["fp_changed_rate"] == 0.0
    assert score["recall_overall"] == 1.0
    # FP: hệ thống sửa oan câu sạch (output khác input ở vị trí của record sạch)
    score_fp = score_vgec_probe(["Với những gì là niềm tự hào.", "Câu đã bị sửa oan."], records)
    assert score_fp["fp_changed_rate"] == 1.0
    assert score_fp["recall_overall"] == 0.0


def test_split_vgec_probe_stratified_deterministic_disjoint():
    records = [
        VGECRecord(
            record_id=i,
            text=f"Câu {i}.",
            label=i % 5,
            references=[] if i % 5 == 0 else [f"Sửa {i}."],
        )
        for i in range(40)
    ]
    decision, locked = split_vgec_probe(records, decision_ratio=0.5, seed=42)
    assert len(decision) + len(locked) == 40
    ids_d = {r.record_id for r in decision}
    ids_l = {r.record_id for r in locked}
    assert ids_d.isdisjoint(ids_l)
    assert ids_d | ids_l == {r.record_id for r in records}
    for label in range(5):
        n_all = sum(1 for r in records if r.label == label)
        n_d = sum(1 for r in decision if r.label == label)
        n_l = sum(1 for r in locked if r.label == label)
        assert n_d + n_l == n_all
        assert abs(n_d - n_l) <= 1, "phân chia stratified phải cân bằng theo nhãn"
    # deterministic: cùng seed cho cùng kết quả
    d2, l2 = split_vgec_probe(records, decision_ratio=0.5, seed=42)
    assert [r.record_id for r in d2] == [r.record_id for r in decision]
    assert [r.record_id for r in l2] == [r.record_id for r in locked]
    with pytest.raises(ValueError):
        split_vgec_probe(records, decision_ratio=1.5)


def test_finetune_corpus_cap_and_keep_prep_controls():
    arts = [
        CleanArticleParagraph(
            "a1",
            "T",
            "Với đôi tay khéo léo, người thợ đã tạo ra sản phẩm đẹp. Anh ấy đã hoàn thành bài tập được giao cho nhóm.",
        )
    ]
    corpus = build_finetune_corpus(arts)
    keep = [p for p in corpus if p["template"] == "keep_prep"]
    assert keep, "câu sạch bắt đầu bằng 'Với ' phải vào corpus như negative control"
    assert keep[0]["text"] == keep[0]["target"]
    assert keep[0]["text"].startswith("Với ")

    # downsample G6a: deterministic, giảm mạnh số cặp, tái lập y hệt
    many = [
        CleanArticleParagraph(
            f"a{i}",
            "T",
            f"Chủ thể {i} là một ví dụ đã được ghi nhận rộng rãi. Nghiên cứu đã chứng minh điều này rõ ràng.",
        )
        for i in range(30)
    ]
    pairs_all = build_finetune_pairs(many)
    pairs_capped = build_finetune_pairs(many, template_downsample={"G6a": 0.12})
    n_all = sum(1 for p in pairs_all if p["template"] == "G6a")
    n_capped = sum(1 for p in pairs_capped if p["template"] == "G6a")
    assert n_all > 10
    assert n_capped < n_all
    non_g6a_unchanged = [p for p in pairs_capped if not p["template"].startswith("G6a")]
    non_g6a_all = [p for p in pairs_all if not p["template"].startswith("G6a")]
    assert non_g6a_unchanged == non_g6a_all, "downsample chỉ được đụng các cặp G6a (per-edit + window)"
    again = build_finetune_pairs(many, template_downsample={"G6a": 0.12})
    assert [p for p in again if p["template"] == "G6a"] == [p for p in pairs_capped if p["template"] == "G6a"]


def test_rebuild_clean_text_replace_and_delete():
    text = "aa bb cc dd"
    slots = [
        {"pos": [0, 2], "gold": "zz", "template": "syllable"},
        {"pos": [6, 9], "gold": "", "template": "syllable_delete"},
    ]
    assert rebuild_clean_text(text, slots) == "zz bb dd"
    with pytest.raises(ValueError):
        rebuild_clean_text("aa bb", [{"pos": [0, 3], "gold": "x"}, {"pos": [2, 5], "gold": "y"}])


def test_split_vsec_gector_ratios_and_determinism():
    def rec(i, has_del=False, has_alts=False):
        template = "syllable_delete" if has_del else "syllable"
        gold = "" if has_del else "xy"
        slot = NoiseSlot(pos=[10, 12], type="spell", level="vsec", template=template, gold=gold, gold_alts=["x", "y"] if has_alts else None)
        return ParagraphRecord(para_id=f"vsec_{i:05d}", lang="vi", text="0123456789ab cd", split="tune", origin="vsec", sent_spans=[[0, 15]], noise_slots=[slot])

    # stratum lớn 34 record thường + stratum nhỏ 6 record (xóa + đa tham chiếu)
    records = [rec(i) for i in range(34)] + [rec(34 + j, has_del=True, has_alts=True) for j in range(6)]
    s1 = split_vsec_gector(records)
    s2 = split_vsec_gector(records)
    assert s1 == s2, "split phải deterministic"
    seen = [r.para_id for part in s1.values() for r in part]
    assert len(seen) == len(set(seen)) == 40, "mỗi record đúng 1 phần"

    plain = {f"vsec_{i:05d}" for i in range(34)}
    n_plain_train = sum(1 for r in s1["train"] if r.para_id in plain)
    n_plain_dev = sum(1 for r in s1["dev"] if r.para_id in plain)
    n_plain_select = sum(1 for r in s1["select"] if r.para_id in plain)
    # stratum 34 record: i%10<6 train (22), ==6 dev (3), >=7 select (9) — đúng 60/10/30
    assert (n_plain_train, n_plain_dev, n_plain_select) == (22, 3, 9)
    # stratum 6 record: cả 6 vào train (stratum nhỏ vẫn ưu tiên train)
    assert sum(1 for r in s1["train"] if r.para_id not in plain) == 6


@pytest.mark.parametrize("use_repo_layout", [False, True], ids=["standalone", "repo"])
def test_build_spelling_dataset_end_to_end(tmp_path, use_repo_layout):
    benchmarks = tmp_path / "benchmarks" if use_repo_layout else tmp_path
    training = tmp_path / "training" if use_repo_layout else tmp_path
    benchmarks.mkdir(exist_ok=True)
    # --- dữ liệu giả nhỏ: vsec tune/final, corpus spell+clean, vilexnorm csv
    vsec_records = []
    for i in range(30):
        text = f"xx{i:03d} qq ww"
        vsec_records.append(
            {"para_id": f"vsec_{i:05d}", "lang": "vi", "text": text, "split": "tune", "origin": "vsec",
             "sent_spans": [[0, len(text)]],
             "noise_slots": [{"pos": [0, 5], "type": "spell", "level": "vsec", "template": "syllable", "gold": f"yy{i:03d}"}]}
        )
    for i in range(30, 33):
        text = f"ff{i:03d} qq ww"
        vsec_records.append(
            {"para_id": f"vsec_{i:05d}", "lang": "vi", "text": text, "split": "final", "origin": "vsec",
             "sent_spans": [[0, len(text)]],
             "noise_slots": [{"pos": [0, 5], "type": "spell", "level": "vsec", "template": "syllable", "gold": f"yy{i:03d}"}]}
        )
    with open(benchmarks / "vsec_all.jsonl", "w", encoding="utf-8") as f:
        for r in vsec_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    corpus = []
    for i in range(10):
        corpus.append({"text": f"câu sai {i}", "target": f"câu đúng {i}", "template": "spell_A",
                       "para_id": f"wiki_t_train_000{i}_spell_A", "sent_idx": 0, "origin": "wiki_spelling_finetune"})
    for i in range(12):
        corpus.append({"text": f"câu sạch số {i}", "target": f"câu sạch số {i}", "template": "clean",
                       "para_id": f"wiki_t_train_000{i}_c", "sent_idx": 0, "origin": "wiki_grammar_finetune"})
    corpus_path = benchmarks / "wiki_grammar_finetune_train.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    vl_dir = tmp_path / "raw" / "vilexnorm"
    vl_dir.mkdir(parents=True)
    with open(vl_dir / "train.csv", "w", encoding="utf-8", newline="") as f:
        f.write(",original,normalized\n")
        for i in range(8):
            f.write(f"{i},thoai {i},thôi {i}\n")

    stats = build_spelling_dataset(tmp_path)

    spell_dir = training / "spelling_model"
    def load(name):
        with open(spell_dir / f"{name}.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    train, dev, select = load("train"), load("dev"), load("select")

    # select chỉ gồm VSEC và model chưa từng thấy trong train/dev
    assert all(r["source"] == "vsec" for r in select)
    ids = {(r["source"], r["para_id"]) for r in train + dev}
    assert not any((r["source"], r["para_id"]) in ids for r in select)

    # rời rạc giữa train và dev
    train_ids = {(r["source"], r["para_id"]) for r in train}
    assert not train_ids & {(r["source"], r["para_id"]) for r in dev}

    # VSEC FINAL không bao giờ lọt vào
    final_ids = {f"vsec_{i:05d}" for i in range(30, 33)}
    all_recs = train + dev + select
    assert not any(r["para_id"] in final_ids for r in all_recs)

    # tổng theo nguồn: spell 10, vilexnorm 8, vsec = 30 tune
    n_vsec = sum(1 for r in all_recs if r["source"] == "vsec")
    assert n_vsec == 30
    assert sum(1 for r in all_recs if r["source"] == "wiki_spell") == 10
    assert sum(1 for r in all_recs if r["source"] == "vilexnorm") == 8

    # cặp clean phải là identity; cặp lỗi phải khác target
    for r in all_recs:
        if r["source"] == "wiki_clean":
            assert r["text"] == r["target"]
        elif r["source"] == "vsec":
            assert r["text"] != r["target"]
            assert rebuild_clean_text(r["text"], r["noise_slots"]) == r["target"]

    # grammar_model = copy byte-đồng nhất corpus
    assert (training / "grammar_model" / "train.jsonl").read_bytes() == corpus_path.read_bytes()
    assert stats["spelling_train"]["total"] == len(train)

    # tái lập: build lần 2 ra file y hệt
    first = (spell_dir / "train.jsonl").read_bytes()
    build_spelling_dataset(tmp_path)
    assert (spell_dir / "train.jsonl").read_bytes() == first


# ---------------------------------------------------------------- GECToR tags

def test_gector_tokenize_keeps_every_character():
    text = "gia đình , góp phần vào việc gìn giữ môi trường sanh , sạch , đẹp."
    keep = tokenize(text, "keep")
    split = tokenize(text, "split")
    assert keep == text.split()
    # tách dấu câu không được mất hay đổi thứ tự ký tự nào
    assert "".join(keep) == "".join(split)
    assert tokenize("nhận.", "split") == ["nhận", "."]
    assert tokenize("(cascade)", "split") == ["(", "cascade", ")"]
    with pytest.raises(ValueError):
        tokenize(text, "bogus")


def test_gector_labels_rebuild_target_all_op_shapes():
    cases = [
        ("không có gì để sửa ở đây", "không có gì để sửa ở đây"),
        ("môi trường sanh sạch", "môi trường xanh sạch"),
        ("cả nước đã hội nhập rồi", "cả nước đã hội nhập"),
        ("cô ấy rất thông minh", "cô ấy rất thông minh và tốt bụng"),
        ("anh trườngnói rõ", "anh trường nói rõ"),
        ("họ bàn gỗ nhỏ", "họ bàn gỗ nhỏ"),
        ("đô gj làm ăn", "động làm ăn"),
    ]
    for src_text, dst_text in cases:
        src, dst = tokenize(src_text, "keep"), tokenize(dst_text, "keep")
        rounds, converged, n_rounds = refine(src, dst)
        assert converged, f"không dựng lại được: {src_text!r} -> {dst_text!r}"
        assert 1 <= n_rounds <= MAX_ROUNDS
        assert len(rounds) == n_rounds
        # áp lại từ đầu phải ra đúng target
        current = list(src)
        for labels in rounds:
            assert len(labels) == len(current)
            assert all(
                lab in (KEEP, DELETE) or lab.startswith((REPLACE_PREFIX, APPEND_PREFIX)) for lab in labels
            )
            current = apply_labels(current, labels)
        assert current == dst
    # câu sạch: toàn KEEP, một vòng
    labels, rounds = label_round1(["a", "b"], ["a", "b"])
    assert labels == [KEEP, KEEP] and rounds == 1


def test_gector_rejects_sentence_initial_insert():
    with pytest.raises(ValueError, match="PREPEND|câu nguồn rỗng"):
        label_round1([], ["mở"])
    with pytest.raises(ValueError, match="PREPEND"):
        label_round1(["a"], ["mở", "a"])


def test_gector_merge_and_split_conventions():
    # 1 -> 2: vòng 1 chỉ REPLACE (một nhãn một vị trí), vòng 2 APPEND
    labels, rounds = label_round1(["trườngnói"], ["trường", "nói"])
    assert labels == [REPLACE_PREFIX + "trường"] and rounds == 2
    # 2 -> 1: REPLACE token đầu + DELETE phần dư
    labels, rounds = label_round1(["T", "uy"], ["Tuy"])
    assert labels == [REPLACE_PREFIX + "Tuy", DELETE] and rounds == 1
    # chèn thuần giữa câu: APPEND vào token trước đó
    labels, rounds = label_round1(["thỏa"], ["thỏa", "mãn"])
    assert labels[0].startswith(APPEND_PREFIX) and rounds == 1


def test_gector_real_data_invariants():
    path = Path("data/vi/training/spelling_model/train.jsonl")
    if not path.exists():
        pytest.skip("chưa có data/vi/training/spelling_model/train.jsonl")
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f][:600]
    samples, vocab = convert_records(records, "keep")
    assert vocab

    # gom mẫu theo câu: mỗi vòng một mẫu, phải nối tiếp nhau và hội tụ về target
    by_para: dict[tuple[str, int], list[dict]] = {}
    for sample in samples:
        assert len(sample["tokens"]) == len(sample["labels"])
        assert sample["n_ops"] == sum(1 for lab in sample["labels"] if lab != KEEP)
        for lab in sample["labels"]:
            if lab.startswith((REPLACE_PREFIX, APPEND_PREFIX)):
                # label space đóng: vocab build từ chính train
                assert lab.split("_", 1)[1] in vocab
        by_para.setdefault((sample["para_id"], sample["sent_idx"]), []).append(sample)

    # sample_id phải unique: một paragraph chứa nhiều câu, khoá chỉ para_id là thiếu
    assert len({s["sample_id"] for s in samples}) == len(samples)

    targets = {(rec["para_id"], rec.get("sent_idx", 0)): tokenize(rec["target"], "keep") for rec in records}
    for key, group in by_para.items():
        group.sort(key=lambda s: s["round"])
        assert [s["round"] for s in group] == list(range(len(group)))
        assert {s["n_rounds"] for s in group} == {len(group)}
        state = list(group[0]["tokens"])
        for sample in group:
            assert sample["tokens"] == state, f"{key} vòng {sample['round']} không nối tiếp"
            state = apply_labels(state, sample["labels"])
        converged = group[0]["converged"]
        assert [s["is_final"] for s in group] == [False] * (len(group) - 1) + [converged]
        if converged:
            assert state == targets[key]

    # câu sạch: một vòng, toàn KEEP
    clean = [(rec["para_id"], rec.get("sent_idx", 0)) for rec in records if rec["source"] == "wiki_clean"]
    for key in clean:
        group = by_para[key]
        assert len(group) == 1
        assert set(group[0]["labels"]) == {KEEP}


def test_gector_output_jsonl_matches_target():
    """Kiểm tra file JSONL đã ghi, không chỉ hàm trong bộ nhớ."""
    tag_path = Path("data/vi/generated/spelling_tags/train.jsonl")
    pair_path = Path("data/vi/training/spelling_model/train.jsonl")
    if not tag_path.exists() or not pair_path.exists():
        pytest.skip("cần cặp câu gốc và bản tag keep đã xuất")

    pairs = {}
    with pair_path.open(encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            pairs[(pair["para_id"], pair.get("sent_idx", 0))] = pair

    by_sentence: dict[tuple[str, int], list[dict]] = {}
    with tag_path.open(encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            key = (sample["para_id"], sample["sent_idx"])
            by_sentence.setdefault(key, []).append(sample)

    assert pairs.keys() == by_sentence.keys()
    assert any(len(group) > 1 for group in by_sentence.values())
    for key, group in by_sentence.items():
        pair = pairs[key]
        state = tokenize(pair["text"], "keep")
        for index, sample in enumerate(group):
            assert sample["round"] == index
            assert sample["n_rounds"] == len(group)
            assert sample["tokens"] == state
            state = apply_labels(state, sample["labels"])
        assert group[-1]["converged"] == (state == tokenize(pair["target"], "keep"))
