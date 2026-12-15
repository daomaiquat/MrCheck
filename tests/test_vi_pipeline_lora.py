import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from common.manifest import file_sha256
from vi.candidate_generators.bartpho_generator import ADAPTER_FILES, BartphoGrammarGenerator
from vi.pipeline import VietnamesePipeline


def proposed(text, margin, rejected=()):
    return {"text": text, "margin": margin, "score": -1.0 + margin, "rejected": rejected}


class FakePredictor:
    def __init__(self, proposals, **config):
        self.proposals = proposals
        self.config = config
        self.scale = None

    def set_scale(self, value):
        self.scale = value

    def score_many(self, texts, ratio, *, progress):
        self.ratio = ratio
        return [
            {"source": text, "source_score": -1.0, "candidates": self.proposals.get(text, [])}
            for text in texts
        ]


class VietnameseLoraPipelineTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.handoff = Path(folder) / "step2_handoff.json"
        self.adapter = self.handoff.parent / "adapter"
        self.adapter.mkdir()
        for name in ADAPTER_FILES:
            (self.adapter / name).write_text(name, encoding="utf-8")
        model, revision = "bmd1905/vietnamese-correction-v2", "a3d342348d39d87622aa58aabd07de38ade8c17b"
        self.handoff.write_text(json.dumps({
            "schema_version": 1, "stage": "step2", "status": "decision_gates_passed",
            "base_model": {"id": model, "revision": revision},
            "adapter": {
                "path": "adapter",
                "sha256": {name: file_sha256(self.adapter / name) for name in ADAPTER_FILES},
            },
            "candidate_selection": {
                "model_path": model, "revision": revision, "scale": 1.0, "margin_threshold": 0.0,
                "keep_original_fallback": True, "top_k": 5, "num_beams": 5,
                "length_penalty": 1.0, "max_new_tokens": 128, "max_edit_ratio": 0.15,
            },
        }), encoding="utf-8")

    def generator(self, proposals):
        with patch(
            "vi.candidate_generators.bartpho_generator.ScoredPredictor",
            side_effect=lambda **kwargs: FakePredictor(proposals, **kwargs),
        ):
            return BartphoGrammarGenerator(self.handoff, local_files_only=True)

    def test_keeps_clean_and_uses_best_valid_edit(self):
        clean = "Tôi đã đi học."
        noisy = "Em đã đã nộp bài."
        good = "Em đã nộp bài."
        gen = self.generator({
            clean: [proposed("Tôi đi học.", 0.0)],
            noisy: [proposed("Em nộp.", 0.8, ["content_word_deleted"]),
                    proposed("Em nộp bài.", 0.1), proposed(good, 0.3), proposed(good, 0.2)],
        })
        result = VietnamesePipeline(gen).process_paragraph(f"  {clean}\n\n{noisy}  ")
        self.assertEqual(result["corrected_text"], f"  {clean}\n\n{good}  ")
        self.assertEqual([x["gen_source"] for x in result["selections"]], ["original", "vi_lora_v2"])
        self.assertEqual(result["selections"][1]["eligible_alternatives"], 2)
        self.assertEqual(gen.predictor.config["top_k"], 5)
        self.assertEqual(gen.predictor.config["adapter_path"], self.adapter)
        self.assertEqual(gen.predictor.scale, 1.0)
        self.assertEqual(gen.predictor.ratio, 0.15)

    def test_rejects_content_rewrite_and_preserves_boundaries(self):
        source = "Mũi vu hồi táo bạo của tổ chiến đấu đã tạo ra bước ngoặt."
        rewrite = "Mỗi vụ hồi táo bạo của tổ chiến đấu đã tạo ra bước ngoặt."
        second = "Em đã đã nộp bài."
        good = "Em đã nộp bài."
        gen = self.generator({
            source: [proposed(rewrite, 0.9)],
            second: [proposed("Em nộp bài. Rồi về.", 0.8), proposed(good, 0.3)],
        })
        result = VietnamesePipeline(gen).process_paragraph(f"{source} {second}")
        self.assertEqual(result["corrected_text"], f"{source} {good}")
        self.assertEqual(result["selections"][0]["pipeline_rejections"][0]["reason"], "content_span_rewrite")
        self.assertEqual(result["selections"][1]["pipeline_rejections"][0]["reason"], "sentence_boundaries")

    def test_empty_paragraph_is_preserved(self):
        result = VietnamesePipeline(self.generator({})).process_paragraph(" \n ")
        self.assertEqual(result["corrected_text"], " \n ")
        self.assertEqual(result["selections"], [])

    def test_checksum_failure_precedes_model_load(self):
        (self.adapter / "adapter_model.safetensors").write_bytes(b"modified")
        with patch("vi.candidate_generators.bartpho_generator.ScoredPredictor") as predictor:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                BartphoGrammarGenerator(self.handoff)
        predictor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
