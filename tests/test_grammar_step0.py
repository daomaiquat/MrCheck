from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from vi.evaluation.grammar_edits import rejection_reasons
from vi.evaluation.grammar_step0 import ScoredPredictor, oracle_coverage, select_text
from vi.finetune.train_lora import load_finetune_pairs


class StepZeroTest(unittest.TestCase):
    def test_sorted_batches_keep_candidates_on_their_own_input(self):
        class Batch(dict):
            def to(self, device):
                return self

        class Tokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": [list(range(len(text))) for text in texts]}

            def pad(self, batch, **kwargs):
                return Batch(batch)

            def batch_decode(self, output, **kwargs):
                return output

        predictor = ScoredPredictor.__new__(ScoredPredictor)
        predictor.tokenizer = Tokenizer()
        predictor.model = SimpleNamespace(generate=lambda **kwargs: [
            "B đi.", "B nghỉ.", "Anh A ngày mai đi.", "Anh A ngày mai nghỉ.",
        ])
        predictor.torch = SimpleNamespace(inference_mode=nullcontext)
        predictor.device = "cpu"
        predictor.batch_size = 2
        predictor.num_beams = predictor.top_k = 2
        predictor.length_penalty = 1.0
        predictor.max_new_tokens = 30
        predictor._target_scores = lambda batch, owners, targets: [-1, -0.5, -0.6, -2, -0.5, -3]
        rows = predictor.score_many(["Anh A ngày mai đã đi.", "B đã đi."], 0.5)
        self.assertEqual([candidate["text"] for candidate in rows[0]["candidates"]],
                         ["Anh A ngày mai đi.", "Anh A ngày mai nghỉ."])
        self.assertEqual(select_text(rows[0], 0.5), "Anh A ngày mai đi.")
        self.assertEqual(select_text(rows[1], 0.5), "B đã đi.")
        records = [
            SimpleNamespace(is_clean=False, label=1, references=["Khác.", "Anh A ngày mai đi."]),
            SimpleNamespace(is_clean=True, label=0, references=[]),
        ]
        self.assertEqual(oracle_coverage(records, rows)["overall"]["exact_in_top_k"], 1)

    def test_protected_content_and_valid_function_word(self):
        for source, target in (
            ("Xoay 180° sang trái.", "Xoay sang trái."),
            ("Hồ thủy điện đã đầy.", "Hồ điện đã đầy."),
            ("Bộ Thủy sản làm việc.", "Bộ sản làm việc."),
            ("Kết quả thỏa đáng.", "Kết quả đáng."),
        ):
            self.assertTrue(rejection_reasons(source, target, 1.0))
        self.assertFalse(rejection_reasons("Anh ấy đã đi đi rồi.", "Anh ấy đã đi đi.", 0.15))
        self.assertFalse(rejection_reasons("Hôm qua tuy nhiên tôi nghỉ.", "Hôm qua tôi nghỉ.", 1.0))

    def test_train_guard_rejects_paths_and_template_variants(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("vgec_probe_locked.jsonl", "vgec_probe_decision.jsonl", "paragraphs_final.jsonl"):
                with self.assertRaises(ValueError):
                    load_finetune_pairs(folder / name)
            train = folder / "train.jsonl"
            train.write_text(json.dumps({"text": "A", "target": "A", "template": "G4_window"}))
            with self.assertRaisesRegex(ValueError, "hold-out template"):
                load_finetune_pairs(train)
            train.write_text(json.dumps({"text": "A", "target": "A", "template": "G6a_window"}))
            self.assertEqual(len(load_finetune_pairs(train)), 1)


if __name__ == "__main__":
    unittest.main()
