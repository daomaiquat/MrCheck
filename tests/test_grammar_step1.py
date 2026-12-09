import unittest

from vi.data.grammar_noise_v2 import corruptions, hard_negative
from vi.finetune.prepare_grammar_v2 import build_v2
from vi.finetune.train_lora import TrainPair


class GrammarNoiseV2Test(unittest.TestCase):
    def test_single_changes_cover_all_four_labels(self):
        gold = "Cây cầu mới đã được xây dựng năm 1995."
        candidates = {template: (label, noisy) for label, template, noisy in corruptions(gold)}
        self.assertEqual(candidates["v2_extra_aspect"], (1, "Cây cầu mới đã đã được xây dựng năm 1995."))
        self.assertEqual(candidates["v2_voice_order"], (2, "Cây cầu mới được đã xây dựng năm 1995."))
        self.assertEqual(candidates["v2_subject_as_adjunct"], (3, "Qua cây cầu mới đã được xây dựng năm 1995."))
        self.assertEqual(candidates["v2_extra_subject_comma"], (4, "Cây cầu mới, đã được xây dựng năm 1995."))

    def test_optional_punctuation_is_not_generated_as_an_error(self):
        golds = (
            "Tuy nhiên, các bước như sau: chuẩn bị, kiểm tra và bàn giao.",
            "Lịch diễn đã đổi, nhưng họ vẫn tới đúng giờ.",
        )
        disabled = {
            "v2_missing_opening_comma", "v2_missing_clause_comma", "v2_missing_list_colon",
        }
        for gold in golds:
            self.assertFalse(disabled & {template for _, template, _ in corruptions(gold)})

    def test_missing_closer_is_still_generated(self):
        gold = "Góc này (theo tài liệu) đo được 180°."
        candidates = {template: noisy for _, template, noisy in corruptions(gold)}
        self.assertEqual(candidates["v2_missing_closer"], gold.replace(")", "", 1))
        self.assertTrue(hard_negative(gold))

    def test_audit_rejects_the_entire_target_group(self):
        good = "Cây cầu mới đã được xây dựng năm 1995."
        bad = "Ojca Pio) đã được hoàn thành ở Strzeszyn Grecki vào năm 2011."
        pairs = [
            TrainPair(good, good, "clean", "wiki_grammar_finetune"),
            TrainPair(bad, bad, "clean", "wiki_grammar_finetune"),
            TrainPair("Ojca Pio) đã hoàn thành.", bad, "G6b", "wiki_grammar_finetune"),
            TrainPair("Ojca Pio) hoàn thàn.", bad, "spell_A", "wiki_spelling_finetune"),
        ]
        # Enough other good targets to fill the clean quota used by the real builder.
        for i in range(8):
            text = f"Khách tới thăm viện bảo tàng năm {2000 + i}."
            pairs.append(TrainPair(text, text, "clean", "wiki_grammar_finetune"))
        rows, stats = build_v2(pairs)
        self.assertEqual(stats["audit_excluded_input_rows"], 3)
        self.assertNotIn(bad, {row["target"] for row in rows})


if __name__ == "__main__":
    unittest.main()
