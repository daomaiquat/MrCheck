"""Integration behavior for saved Vietnamese candidates, without model downloads."""
import json
from pathlib import Path
import unicodedata

import pytest

from common.jsonl import write_jsonl
from common.manifest import file_sha256
from common.schema import CandidateRecord, ParagraphRecord
from vi.pipeline import BaselineConfig, VietnamesePipeline, paragraph_from_text


def candidate(paragraph, text, sent_id=0, source="gector", rank=0):
    start, end = paragraph.sent_spans[sent_id]
    return CandidateRecord(para_id=paragraph.para_id, sent_id=sent_id,
        source_text=paragraph.text[start:end], candidate_text=text,
        gen_source=source, beam_rank=rank)


def test_two_sentence_demo_preserves_name_number_and_newline():
    p = paragraph_from_text("Lan mua 2 quyển sắch.\nLan giữ hóa đơn.", para_id="demo_two")
    r = VietnamesePipeline().process_paragraph(p, [candidate(p, "Lan mua 2 quyển sách.")], source="gector")
    assert r.corrected_text == "Lan mua 2 quyển sách.\nLan giữ hóa đơn."
    assert len(r.selection.selections) == 2
    assert r.selection.selections[1].reason == "kept_original"


@pytest.mark.parametrize("text", ["Lan mua 3 quyển sách.", "Hoa mua 2 quyển sách.",
    "Lan mua quyển sách.", "Lan Lan mua 2 quyển sách."])
def test_protected_name_number_and_repeated_name_rejected(text):
    p = paragraph_from_text("Lan mua 2 quyển sắch.")
    r = VietnamesePipeline().process_paragraph(p, [candidate(p, text)], source="gector")
    assert r.corrected_text == p.text
    assert r.selection.selections[0].n_filtered == 1


def test_number_date_multiplicity_and_normalization():
    p = paragraph_from_text("Lan mua 2 quyển sắch và 2 cây bút năm 1970.")
    bad = candidate(p, "Lan mua 2 quyển sách và cây bút năm 1970.")
    r = VietnamesePipeline().process_paragraph(p, [bad], source="gector")
    assert r.corrected_text == p.text
    p2 = paragraph_from_text("Lan mua 1.000 quyển sắch năm 1970.")
    r2 = VietnamesePipeline().process_paragraph(p2, [candidate(p2, "Lan mua 1000 quyển sách năm 1970.")], source="gector")
    assert r2.corrected_text == "Lan mua 1000 quyển sách năm 1970."
    p3 = paragraph_from_text("TP.HCM có nhiều sắch.")
    r3 = VietnamesePipeline().process_paragraph(p3, [candidate(p3, "TPHCM có nhiều sách.")], source="gector")
    assert r3.corrected_text == "TPHCM có nhiều sách."


def test_lowest_valid_rank_is_chosen_without_scores():
    p = paragraph_from_text("Lan mua 2 quyển sắch.")
    rows = [candidate(p, "Lan mua 2 cuốn sách.", rank=2),
            candidate(p, "Lan mua 3 quyển sách.", rank=0),
            candidate(p, "Lan mua 2 quyển sách.", rank=1)]
    r = VietnamesePipeline().process_paragraph(p, rows, source="gector")
    assert r.corrected_text == "Lan mua 2 quyển sách."
    assert r.selection.selections[0].n_filtered == 1


@pytest.mark.parametrize("bad", ["", " \t ", "Lan về. Lan đi.", "Lan mua 2 quyển sách"])
def test_empty_multisentence_and_absorbed_boundary_are_filtered(bad):
    p = paragraph_from_text("Lan mua 2 quyển sắch. Lan giữ hóa đơn.")
    r = VietnamesePipeline().process_paragraph(p, [candidate(p, bad)], source="gector")
    assert r.corrected_text == p.text


def test_repeated_sentences_keep_independent_positions_and_whitespace():
    p = paragraph_from_text("  Lan mua sắch.\r\n\tLan mua sắch.  ")
    r = VietnamesePipeline().process_paragraph(p, [candidate(p, "Lan mua sách.", sent_id=1)], source="gector")
    assert r.corrected_text == "  Lan mua sắch.\r\n\tLan mua sách.  "
    assert [s.sent_id for s in r.selection.selections] == [0, 1]


def test_dedup_and_source_diagnostics_before_pool_merge():
    p = paragraph_from_text("Lan mua sắch.")
    rows = [candidate(p, "Lan mua sách."), candidate(p, "Lan mua sách.", rank=1),
            candidate(p, "Lan mua sách.", source="other")]
    r = VietnamesePipeline().process_paragraph(p, rows, source="gector")
    other = VietnamesePipeline().process_paragraph(p, rows, source="other")
    assert len(r.candidate_pool[0]) == 2
    assert r.diagnostics["raw_duplicate_rows"] == 1
    assert r.diagnostics["raw_rows"] == 2
    assert other.diagnostics["raw_rows"] == 1


@pytest.mark.parametrize("change", [{"para_id": "unknown"}, {"sent_id": 10},
    {"source_text": "Lan mua sách."}, {"beam_rank": None}])
def test_identity_and_rank_mismatch_fail_closed(change):
    p = paragraph_from_text("Lan mua sắch.")
    row = candidate(p, "Lan mua sách.").model_copy(update=change)
    with pytest.raises(ValueError):
        VietnamesePipeline().process_paragraph(p, [row], source="gector")


def test_nfc_only_at_new_text_ingestion_and_empty_identity():
    raw = unicodedata.normalize("NFD", "Lan mua sách.")
    p = paragraph_from_text(raw)
    assert p.text == "Lan mua sách."
    saved = ParagraphRecord(para_id="saved", lang="vi", text=raw, split="tune",
                            origin="test", sent_spans=[(0, len(raw))])
    with pytest.raises(ValueError, match="NFC"):
        VietnamesePipeline().process_paragraph(saved, [], source="gector")
    for text in ("", " \r\n\t "):
        r = VietnamesePipeline().process_paragraph(paragraph_from_text(text), [], source="gector")
        assert r.corrected_text == text and not r.selection.selections


def test_file_pipeline_rejects_orphan_and_duplicate_para_ids(tmp_path):
    p = paragraph_from_text("Lan mua sắch.")
    paragraphs, candidates = tmp_path / "paragraphs.jsonl", tmp_path / "candidates.jsonl"
    write_jsonl([p, p], paragraphs)
    write_jsonl([], candidates)
    with pytest.raises(ValueError, match="Duplicate"):
        VietnamesePipeline().process_files(paragraphs, candidates, source="gector")
    write_jsonl([p], paragraphs)
    write_jsonl([candidate(p, "Lan mua sách.").model_copy(update={"para_id": "orphan"})], candidates)
    with pytest.raises(ValueError, match="unknown"):
        VietnamesePipeline().process_files(paragraphs, candidates, source="gector")


def test_baseline_report_binds_provenance_and_preserves_raw_sources(tmp_path):
    from vi.evaluation.paragraph_baseline import run_baseline
    p = paragraph_from_text("Lan mua sắch.")
    paragraphs, candidates = tmp_path / "paragraphs.jsonl", tmp_path / "candidates.jsonl"
    write_jsonl([p], paragraphs)
    write_jsonl([candidate(p, "Lan mua sách."), candidate(p, "Lan mua sách.", source="other")], candidates)
    provenance = tmp_path / "generation.json"
    provenance.write_text(json.dumps({"files_sha256": {p.name: file_sha256(p) for p in (paragraphs, candidates)}}), encoding="utf-8")
    result = run_baseline(paragraphs, candidates, tmp_path / "run", generation_manifest=provenance)
    assert result["raw_cross_source_shared_texts"] == 1
    assert set(result["sources"]) == {"gector", "other"}
    assert result["sources"]["gector"]["overall"]["totals"]["raw_rows"] == 1
    with pytest.raises(FileExistsError):
        run_baseline(paragraphs, candidates, tmp_path / "run", generation_manifest=provenance)
    provenance.write_text('{"files_sha256": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        run_baseline(paragraphs, candidates, tmp_path / "bad", generation_manifest=provenance)


def test_new_pipeline_cannot_score_final(tmp_path):
    from vi.evaluation.paragraph_baseline import run_baseline
    p = paragraph_from_text("Lan mua sắch.", split="final")
    write_jsonl([p], tmp_path / "paragraphs.jsonl")
    write_jsonl([candidate(p, "Lan mua sách.")], tmp_path / "candidates.jsonl")
    with pytest.raises(ValueError, match="TUNE"):
        run_baseline(tmp_path / "paragraphs.jsonl", tmp_path / "candidates.jsonl", tmp_path / "final")


def test_gold_slot_coverage_before_and_after_guards():
    from common.schema import NoiseSlot
    from vi.evaluation.paragraph_baseline import _gold_coverage
    p = paragraph_from_text("Lan mua 2 quyển sắch.")
    start = p.text.index("sắch")
    p.noise_slots = [NoiseSlot(pos=[start, start + 4], type="spell", level="A", template="typo", gold="sách")]
    result = VietnamesePipeline().process_paragraph(p, [candidate(p, "Lan mua 3 quyển sách.")], source="gector")
    coverage = _gold_coverage([result])
    assert coverage["gold_slots"] == coverage["covered_before_multiset"] == 1
    assert coverage["covered_after_multiset"] == 0


def test_checkpoint_hash_validation_before_model_load(tmp_path):
    from vi.candidate_generators.gector_generator import read_decoder
    names = ["model.pt", "tokenizer_config.json", "vocab.txt", "bpe.codes", "added_tokens.json"]
    for name in names:
        (tmp_path / name).write_bytes(b"fixture")
    lock = {"checkpoint_files_sha256": {n: file_sha256(tmp_path / n) for n in names},
            "thresholds": {"mask_zero_samples": False}, "max_rounds": 5}
    (tmp_path / "decoder.json").write_text(json.dumps(lock), encoding="utf-8")
    assert read_decoder(tmp_path) == lock
    (tmp_path / "vocab.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_decoder(tmp_path)


def test_tune_list_is_frozen_before_inference(tmp_path):
    from scripts.prepare_vi_paragraph_tune import prepare
    rows = [paragraph_from_text("Lan đọc sách.", para_id=f"p{i}", origin="wiki_clean") for i in range(8)]
    rows += [paragraph_from_text("Lan đọc sách.", para_id="final", split="final", origin="wiki_clean")]
    write_jsonl(rows, tmp_path / "all.jsonl")
    first = prepare(tmp_path / "all.jsonl", tmp_path / "one", per_origin=3)
    second = prepare(tmp_path / "all.jsonl", tmp_path / "two", per_origin=3)
    assert first == second
    assert len(first["para_ids"]) == 3 and "final" not in first["para_ids"]
    with pytest.raises(FileExistsError):
        prepare(tmp_path / "all.jsonl", tmp_path / "one")


def test_all_unchanged_export_retains_every_original(tmp_path):
    from vi.evaluation.paragraph_baseline import run_baseline
    p = paragraph_from_text("Lan đọc sách. Lan cất sách.")
    inputs = tmp_path / "paragraphs.jsonl", tmp_path / "candidates.jsonl"
    write_jsonl([p], inputs[0])
    write_jsonl([], inputs[1])
    manifest = tmp_path / "generation.json"
    manifest.write_text(json.dumps({"config": {"gen_source": "gector"},
        "files_sha256": {path.name: file_sha256(path) for path in inputs}}), encoding="utf-8")
    result = run_baseline(*inputs, tmp_path / "out", generation_manifest=manifest)
    metrics = result["sources"]["gector"]["overall"]
    assert metrics["sentences"] == 2
    assert metrics["totals"]["selected_changes"] == 0
    assert metrics["raw_candidate_position_coverage"] == 0


def test_committed_two_sentence_fixture_is_utf8_and_repairs_exactly():
    root = Path(__file__).resolve().parents[1] / "data_vi/fixtures/cpu_paragraph_handoff"
    result = VietnamesePipeline().process_files(root / "paragraphs.jsonl", root / "candidates.jsonl", source="contract_fixture")
    assert len(result[0].selection.selections) == 2
    assert result[0].corrected_text == "Lan mua 2 quyển sách.\nLan giữ hóa đơn."
