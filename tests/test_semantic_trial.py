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


class Structure(unittest.TestCase):
    def apply_trial(self, text, *outputs):
        pipe = VietnamesePipeline(Stub(*outputs), semantic_trial=True,
                                  protect_terms=True, structure_trial=True)
        return pipe.process_paragraph(text)["corrected_text"]

    def test_new_examples(self):
        pairs = [
            ("Thập niên 1980 đã diễn ra nhiều sự kiện.", "Trong thập niên 1980 đã diễn ra nhiều sự kiện."),
            ("Về sự kiện đó đã khiến họ lo lắng.", "Sự kiện đó đã khiến họ lo lắng."),
            ("Với những gì họ đã đạt được là minh chứng rõ ràng.", "Những gì họ đã đạt được là minh chứng rõ ràng."),
            ("Chính họ là cũng có thể làm việc này.", "Chính họ cũng có thể làm việc này."),
            ("Hai sân được phân cách một hàng rào thấp.", "Hai sân được phân cách bằng một hàng rào thấp."),
            ("Tuy trời lạnh, nên An vẫn đi học.", "Tuy trời lạnh, An vẫn đi học."),
            ("Họ không chỉ dạy học nên còn hỗ trợ học sinh.", "Họ không chỉ dạy học mà còn hỗ trợ học sinh."),
        ]
        for src, expected in pairs:
            with self.subTest(src=src):
                self.assertEqual(self.apply_trial(src), expected)

    def test_controls(self):
        for s in ("Thế kỷ XX đã chứng kiến nhiều biến động.",
                  "Về vấn đề này, chúng tôi đã làm cho họ hiểu.",
                  "Với những gì họ đã đạt được, tôi rất vui.",
                  "Chính họ cũng có thể làm được.",
                  "Hai sân được ngăn cách bằng một hàng rào.",
                  "Tuy trời lạnh, An vẫn đi học.",
                  "Họ không chỉ dạy học mà còn hỗ trợ học sinh.",
                  "“Chính họ là cũng có thể làm được.”",
                  "Chính họ là cũng có thể làm được sao?"):
            self.assertEqual(self.apply_trial(s), s)

    def test_model_priority_and_default(self):
        src = "Về sự việc đó đã khiến họ lo lắng."
        pred = "Về sự việc đó, họ lo lắng."
        self.assertEqual(self.apply_trial(src, pred), pred)
        self.assertEqual(VietnamesePipeline(Stub(), semantic_trial=True, protect_terms=True)
                         .process_paragraph(src)["corrected_text"], src)


class Syntax(unittest.TestCase):
    def run_case(self, src, words, *predictions):
        from types import SimpleNamespace as NS

        def parser(text):
            self.assertEqual(text, src)
            return NS(sentences=[NS(words=[
                NS(id=i, text=t, upos=p, head=h, deprel=d)
                for i, (t, p, h, d) in enumerate(words, 1)])])

        return VietnamesePipeline(Stub(*predictions), semantic_trial=True,
                                  protect_terms=True, structure_trial=True,
                                  syntax_parser=parser).process_paragraph(src)["corrected_text"]

    def test_copula(self):
        src = "Chính Lan là cũng có thể đi."
        words = [("Chính","PART",2,"discourse"), ("Lan","PROPN",6,"nsubj"),
                 ("là","AUX",6,"cop"), ("cũng","ADV",6,"advmod"),
                 ("có thể","AUX",6,"aux"), ("đi","VERB",0,"root"), (".","PUNCT",6,"punct")]
        self.assertEqual(self.run_case(src, words), "Chính Lan cũng có thể đi.")
        self.assertEqual(self.run_case(src, words[:-1]), src)

    def test_protect_advice(self):
        src = "Tuy còn sớm, nên nhớ tàu vẫn chạy."
        words = [("Tuy","SCONJ",3,"mark"), ("còn","ADV",3,"advmod"),
                 ("sớm","ADJ",6,"advcl"), (",","PUNCT",6,"punct"),
                 ("nên","AUX",6,"aux"), ("nhớ","VERB",0,"root"),
                 ("tàu","NOUN",9,"nsubj"), ("vẫn","ADV",9,"advmod"),
                 ("chạy","VERB",6,"ccomp"), (".","PUNCT",6,"punct")]
        self.assertEqual(self.run_case(src, words), src)

    def test_priority(self):
        src = "Chính Lan là cũng có thể đi."
        self.assertEqual(self.run_case(src, None, "Chính Lan có thể đi."), "Chính Lan có thể đi.")
        self.assertEqual(self.run_case("Đoàn vẫn đi.", None), "Đoàn vẫn đi.")
