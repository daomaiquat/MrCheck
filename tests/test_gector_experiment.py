"""Regression tests for the follow-up calibration and one-shot evaluation."""

from types import SimpleNamespace

import pytest
import torch

from vi.evaluation.calibrate_gector import BatchedTagger, Thresholds
from vi.evaluation.gector_experiment import claim_final, choose_decoder, final, top5, write_json
from vi.evaluation.slot_metrics import VsecScorer


def test_zero_sample_tags_are_masked_only_in_requested_decode():
    class ToyModel(torch.nn.Module):
        def forward(self, *_):
            return torch.tensor([[[0.0, 3.0]]]), torch.tensor([[[0.0, 1.0, 3.0]]])

    def collate(_):
        return {
            "input_ids": torch.zeros((1, 1), dtype=torch.long),
            "attention_mask": torch.ones((1, 1), dtype=torch.long),
            "first_idx": torch.zeros((1, 1), dtype=torch.long),
            "n_included": [1],
        }

    tagger = BatchedTagger(
        ToyModel(), collate, ["KEEP", "REPLACE_right", "REPLACE_ghost"],
        torch.device("cpu"), batch_size=1, observed_tags={"REPLACE_right"},
    )
    assert tagger.decode([("bad",)], Thresholds("non_keep", 0.5, 0.5), 1) == [("ghost",)]
    assert tagger.decode([("bad",)], Thresholds("non_keep", 0.5, 0.5, True), 1) == [("right",)]


def test_go_gate_requires_clean_control_and_baseline():
    baseline = {"select": {"f1": 0.4}, "wiki_clean_dev": {"n_sentences": 43, "n_changed": 1}}
    report = {
        "diagnostics": {"gold_in_vocab": 100, "gold_top5_non_keep": 60},
        "iterative_finalists": [
            {"select": {"f1": 0.5, "precision": 0.6}, "wiki_clean_dev": {"n_sentences": 43, "n_changed": 3}},
            {"select": {"f1": 0.3, "precision": 0.8}, "wiki_clean_dev": {"n_sentences": 43, "n_changed": 0}},
            {"select": {"f1": 0.4, "precision": 0.7}, "wiki_clean_dev": {"n_sentences": 43, "n_changed": 1}},
        ],
    }
    assert top5(report) == 0.60
    assert choose_decoder(report, baseline) == report["iterative_finalists"][2]
    baseline["select"]["f1"] = 0.45
    assert choose_decoder(report, baseline) is None


def test_final_rejects_no_go_before_opening_data(tmp_path):
    write_json(tmp_path / "selection_lock.json", {"decision": "no_go"})
    with pytest.raises(SystemExit, match="passing selection lock"):
        final(SimpleNamespace(experiment_dir=tmp_path, final_data=tmp_path / "missing.jsonl"))


def test_final_claim_is_exclusive(tmp_path):
    result = tmp_path / "vsec_final_metrics.json"
    claim_final(result, "test-lock")
    with pytest.raises(SystemExit, match="already been started"):
        claim_final(result, "different-lock")


def test_vsec_scorer_reports_seen_slot_recall_without_mixing_false_positives():
    rows = [{
        "para_id": "example", "text": "aa bb cc", "target": "a b cc",
        "noise_slots": [{"pos": [0, 2], "gold": "a"}, {"pos": [3, 5], "gold": "b", "gold_alts": ["be"]}],
    }]
    metrics = VsecScorer(rows).score([["a", "bb", "wrong"]], seen_pairs={(("aa",), ("a",))})
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 1)
    assert metrics["recall_by_seen_pair"]["seen"] == {"gold_slots": 1, "tp": 1, "recall": 1.0}
    assert metrics["recall_by_seen_pair"]["unseen"] == {"gold_slots": 1, "tp": 0, "recall": 0.0}
