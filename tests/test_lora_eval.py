"""Unit tests for Week-2 LoRA training helpers and zero-shot vs LoRA evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vi.data import NoiseSlot, ParagraphRecord
from vi.data.vgec_loader import VGECRecord
from vi.evaluation.lora_vs_zeroshot import (
    assert_not_final_or_locked,
    compute_edit_counts,
    evaluate_clean_paragraphs,
    evaluate_tune_paragraphs,
    evaluate_vgec_decision,
    load_tune_paragraph_cases,
    nearest_reference,
    select_manual_audit_samples,
    wilson_ci,
)
from vi.finetune.train_lora import (
    collate_seq2seq_batch,
    load_finetune_pairs,
    verify_target_modules,
)


def test_load_finetune_pairs_blocks_holdout_and_final(tmp_path: Path):
    ok_path = tmp_path / "train.jsonl"
    ok_path.write_text(
        json.dumps({"text": "Anh ấy đã đi rồi.", "target": "Anh ấy đã đi.", "template": "G3", "origin": "wiki_grammar_finetune"}) + "\n"
        + json.dumps({"text": "Câu sạch.", "target": "Câu sạch.", "template": "clean", "origin": "wiki_grammar_finetune"}) + "\n",
        encoding="utf-8",
    )
    pairs = load_finetune_pairs(ok_path)
    assert len(pairs) == 2

    bad_tmpl = tmp_path / "bad_tmpl.jsonl"
    bad_tmpl.write_text(
        json.dumps({"text": "Ở ngày hôm qua.", "target": "Vào ngày hôm qua.", "template": "G4", "origin": "wiki"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hold-out template"):
        load_finetune_pairs(bad_tmpl)

    bad_final = tmp_path / "bad_final.jsonl"
    bad_final.write_text(
        json.dumps({"text": "A", "target": "A", "split": "final", "origin": "wiki_clean"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="FINAL/hold-out"):
        load_finetune_pairs(bad_final)


def test_verify_target_modules_and_collate_padding():
    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)
            self.v_proj = torch.nn.Linear(4, 4)

    model = TinyBlock()
    leaves = verify_target_modules(model, ["q_proj", "v_proj"])
    assert leaves == ["q_proj", "v_proj"]
    with pytest.raises(ValueError, match="not found"):
        verify_target_modules(model, ["q_proj", "missing_proj"])

    batch = collate_seq2seq_batch(
        [
            {"input_ids": [0, 10, 2], "attention_mask": [1, 1, 1], "labels": [0, 10, 2]},
            {"input_ids": [0, 11, 12, 2], "attention_mask": [1, 1, 1, 1], "labels": [0, 11, 12, 2]},
        ],
        pad_token_id=1,
    )
    assert batch["input_ids"][0].tolist() == [0, 10, 2, 1]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0]
    assert batch["labels"][1].tolist() == [0, 11, 12, 2]
    assert batch["labels"][0].tolist() == [0, 10, 2, -100]


def test_guardrails_block_final_and_locked_paths():
    with pytest.raises(ValueError, match="FINAL/locked"):
        assert_not_final_or_locked("data_vi/paragraphs_final.jsonl")
    with pytest.raises(ValueError, match="FINAL/locked"):
        assert_not_final_or_locked("data_vi/vgec_probe_locked.jsonl")
    assert_not_final_or_locked("data_vi/wiki_grammar_tune.jsonl")

    bad_rec = ParagraphRecord(
        para_id="p_hold",
        lang="vi",
        text="Tôi sinh ra ở năm 2000.",
        split="tune",
        origin="wiki_grammar_seen",
        sent_spans=[[0, 23]],
        noise_slots=[NoiseSlot(pos=[12, 14], type="grammar", level="grammar", template="G4", gold="vào")],
    )
    with pytest.raises(ValueError, match="Hold-out template"):
        load_tune_paragraph_cases([bad_rec], forbid_holdout=True)


def test_nearest_reference_tie_break_and_wilson_ci():
    # Equal token edit distance (1 token diff each) -> must pick first reference
    chosen = nearest_reference("Tôi đi đến trường.", ["Tôi đã đến trường.", "Tôi sẽ đến trường."])
    assert chosen == "Tôi đã đến trường."

    # Smaller distance wins
    chosen2 = nearest_reference("Anh ấy học giỏi lắm.", ["Cô ấy học giỏi.", "Anh ấy học giỏi."])
    assert chosen2 == "Anh ấy học giỏi."

    low, high = wilson_ci(64, 128)
    assert 0.40 < low < 0.50 < high < 0.60
    assert wilson_ci(0, 0) is None


def test_evaluate_tune_all_vs_non_overlap_and_invariant_fallback():
    from common.sentence_splitter import split_sentences_with_spans

    t1 = "Anh ấy đã làm xong rồi. Câu hai hoàn toàn sạch."
    t2 = "Vì trời mưa nhưng đường trơn. Câu sau bình thường."
    # Two 2-sentence TUNE paragraphs: one flagged for overlap, one clean non-overlap
    rec_overlap = ParagraphRecord(
        para_id="p_ov",
        lang="vi",
        text=t1,
        split="tune",
        origin="wiki_grammar_seen",
        sent_spans=split_sentences_with_spans(t1),
        noise_slots=[NoiseSlot(pos=[10, 22], type="grammar", level="grammar", template="G3", gold="làm xong")],
    )
    rec_clean_ov = ParagraphRecord(
        para_id="p_nonov",
        lang="vi",
        text=t2,
        split="tune",
        origin="wiki_grammar_seen",
        sent_spans=split_sentences_with_spans(t2),
        noise_slots=[NoiseSlot(pos=[12, 17], type="grammar", level="grammar", template="G2", gold="nên")],
    )
    records, cases = load_tune_paragraph_cases([rec_overlap, rec_clean_ov], flagged_ids={"p_ov"})
    assert len(cases) == 4
    # Predictions: fix p_ov cleanly, keep p_nonov sentence 0 unchanged, and break p_nonov sentence 1 by splitting into 2 sentences
    preds = [
        "Anh ấy đã làm xong.",
        "Câu hai hoàn toàn sạch.",
        "Vì trời mưa nhưng đường trơn.",
        "Câu sau. Bình thường.",
    ]
    res = evaluate_tune_paragraphs(records, cases, preds)
    assert res["sentence_invariant_fallbacks"] == 1
    assert res["all"]["error_sentences"]["n"] == 2
    assert res["all"]["error_sentences"]["exact_gold"] == 1
    assert res["non_overlap"]["error_sentences"]["n"] == 1
    assert res["non_overlap"]["error_sentences"]["exact_gold"] == 0
    assert set(res["all"]["by_template"].keys()) == {"G2", "G3"}
    assert set(res["non_overlap"]["by_template"].keys()) == {"G2"}

    # Paragraph-level boundary absorption case: replacing "Tốt." with "Tốt" (no period)
    # is valid in isolation, but gets absorbed by the next sentence in the paragraph!
    t_absorb = "Tốt. Anh ấy đã đi."
    rec_absorb = ParagraphRecord(
        para_id="p_abs",
        lang="vi",
        text=t_absorb,
        split="tune",
        origin="wiki_grammar_seen",
        sent_spans=split_sentences_with_spans(t_absorb),
        noise_slots=[],
    )
    recs_abs, cases_abs = load_tune_paragraph_cases([rec_absorb])
    res_abs = evaluate_tune_paragraphs(recs_abs, cases_abs, ["Tốt", "Anh ấy đã đi."])
    assert res_abs["sentence_invariant_fallbacks"] == 1
    assert res_abs["all"]["clean_sentences_in_tune"]["broken"] == 0


def test_evaluate_vgec_and_clean_and_manual_audit():
    vgec_recs = [
        VGECRecord(record_id=1, text="Câu sạch số một.", label=0, references=[]),
        VGECRecord(record_id=2, text="Câu sạch số hai.", label=0, references=[]),
        VGECRecord(record_id=3, text="Anh ấy đi rồi đến.", label=1, references=["Anh ấy đến.", "Anh ấy đi đến."]),
        VGECRecord(record_id=4, text="Nên nghỉ vì mệt.", label=2, references=["Vì mệt nên nghỉ."]),
    ]
    # Zero-shot keeps everything unchanged -> precision is None (undefined), FP=0
    zs_vgec = evaluate_vgec_decision(vgec_recs, [r.text for r in vgec_recs])
    assert zs_vgec["clean_label_0"]["fp_changed_rate"] == 0.0
    assert zs_vgec["errors_overall"]["edit_precision"] is None

    # LoRA fixes rec 3 via ref 2 and breaks clean rec 1
    lora_preds = ["Câu sạch số một bị đổi.", "Câu sạch số hai.", "Anh ấy đi đến.", "Nên nghỉ vì mệt."]
    lora_vgec = evaluate_vgec_decision(vgec_recs, lora_preds)
    assert lora_vgec["clean_label_0"]["changed"] == 1
    assert lora_vgec["errors_overall"]["exact_gold"] == 1
    assert lora_vgec["errors_overall"]["edit_precision"] == 1.0
    assert "1" in lora_vgec["errors_by_label"] and "2" in lora_vgec["errors_by_label"]

    clean_rec = ParagraphRecord(
        para_id="wc_1",
        lang="vi",
        text="Đây là câu đúng. Câu thứ hai cũng đúng.",
        split="tune",
        origin="wiki_clean",
        sent_spans=[[0, 16], [17, 39]],
        noise_slots=[],
    )
    clean_res = evaluate_clean_paragraphs(
        [clean_rec], ["Đây là câu đúng.", "Câu thứ hai bị sửa."], flagged_ids=set()
    )
    assert clean_res["all"]["paragraphs_changed"] == 1
    assert clean_res["all"]["sentences_changed"] == 1

    # Synthetic 40-item pool for manual audit sampling >= 30
    tune_items = [
        {
            "para_id": f"p_{i}",
            "sent_id": 0,
            "source": f"Nguồn {i}",
            "gold": f"Đích {i}",
            "prediction": f"Sửa {i}",
            "templates": ("G1",) if i % 2 == 0 else ("G2",),
            "unchanged": False,
        }
        for i in range(35)
    ]
    samples, stats = select_manual_audit_samples(
        tune_items=tune_items,
        vgec_error_items=lora_vgec["error_items"],
        vgec_clean_items=lora_vgec["clean_items"],
        wiki_clean_sent_items=clean_res["sentence_items"],
        min_samples=30,
        seed=42,
    )
    assert stats["total_clean_fp"] == 2
    assert stats["included_clean_fp"] == 2
    assert len(samples) >= 30
    assert all(s["manual_verdict"] == "" and s["manual_note"] == "" for s in samples)
    tp, fp, fn = compute_edit_counts("a b c", "a d c", "a d c")
    assert (tp, fp, fn) == (1, 0, 0)
