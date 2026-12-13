import unittest
from common.schema import CandidateRecord
from vi.pipeline import VietnamesePipeline
from vi.semantic_trial import semantic_risk, subject_candidate


class Stub:
    max_edit_ratio = 0.3

    def __init__(self, *outputs):
        self.outputs = outputs

    def candidate_pool(self, paragraph):
        return {0: [CandidateRecord(
            para_id=paragraph.para_id, sent_id=0, source_text=paragraph.text,
            candidate_text=text, gen_source="model" if i else "original", logp_tok=-float(i),
        ) for i, text in enumerate((paragraph.text,) + self.outputs)]}


class Trial(unittest.TestCase):
    def test_subject_and_default(self):
        for s in ("Từ thực tế giảng dạy cho thấy cần đổi mới.",
                  "Bằng sự cố gắng của đội ngũ kỹ sư đã giúp giảm chi phí.",
                  "Trong tình hình xã hội hiện nay đòi hỏi sự kiên nhẫn."):
            self.assertEqual(VietnamesePipeline(Stub()).process_paragraph(s)["corrected_text"], s)
            t = s.split(" ", 1)[1]
            result = VietnamesePipeline(Stub(), semantic_trial=True).process_paragraph(s)
            self.assertEqual(result["corrected_text"], t[0].upper() + t[1:])

    def test_clean(self):
        for s in ("Từ thực tế sản xuất, tôi thấy cần thay đổi.",
                  "Trong tình hình kinh tế hiện nay doanh nghiệp đòi hỏi vốn.",
                  "Bằng sự nỗ lực của đội ngũ giáo viên, trường đã đạt chuẩn.",
                  "Với Lan, đây là cơ hội tốt.", "Qua Tết, nhóm sẽ gặp lại."):
            self.assertIsNone(subject_candidate(s, 0.3))

    def test_guard(self):
        for a,b in (("Kho còn đủ hộp.", "Không còn đủ hộp."),
                    ("Bộ phận kho nhận hàng.", "Bộ phận không nhận hàng."),
                    ("Giao cho ca đêm.", "Giao cho cả đêm."),
                    ("Nam thi hỏng.", "Nam thất hỏng."),
                    ("Khi ho cò gáy.", "Khi ho còn gáy.")):
            self.assertTrue(semantic_risk(a,b))
            trial = VietnamesePipeline(Stub(b, "Khác."), semantic_trial=True)
            self.assertEqual(trial.process_paragraph(a)["corrected_text"], a)

    def test_valid_changes(self):
        for a,b in (("Tôi kho đồng ý.", "Tôi không đồng ý."),
                    ("Mưa ca đêm.", "Mưa cả đêm."),
                    ("Khi ho cò gáy.", "Khỉ ho cò gáy.")):
            self.assertIsNone(semantic_risk(a,b))


class Terms(unittest.TestCase):
    def test_opt_in(self):
        src = "Tôi đã tính số token."
        bad = "Tôi đã tính số toán."
        for enabled, expected in ((False, bad), (True, src)):
            pipe = VietnamesePipeline(Stub(bad), semantic_trial=True, protect_terms=enabled)
            self.assertEqual(pipe.process_paragraph(src)["corrected_text"], expected)

    def test_context(self):
        from vi.semantic_trial import term_risk
        for a, b in (("Thủy năng", "tiềm năng"), ("thủy quyển", "khí quyển"),
                     ("token, token", "token, toán"), ("bị giam trong", "bị giảm trong")):
            self.assertTrue(term_risk(a, b))
        for a, b in (("giam giá", "giảm giá"), ("Token đựoc dùng", "token được dùng"),
                     ("tồn taị thuần túy", "tồn tại thuần túy")):
            self.assertIsNone(term_risk(a, b))
