import unittest
from unittest.mock import patch
from common.sentence_splitter import split_sentences_with_spans
from vi.semantic_v6 import SemanticV6, replay


class Echo:
    def process_paragraph(self, text, para_id):
        rows = [dict(source=text[a:b], chosen=text[a:b], gen_source="original",
                     eligible_alternatives=0) for a, b in split_sentences_with_spans(text)]
        return dict(para_id=para_id, corrected_text=text, selections=rows)


class Offline(unittest.TestCase):
    def apply(self, text):
        result = SemanticV6(Echo()).process_paragraph(text)
        self.assertEqual(result["corrected_text"], replay(text, text)[0])
        return result["corrected_text"]

    def test_controls(self):
        for s in ["Chính điều tôi lo là cũng có thể xảy ra mất điện.",
                  "Tuy trời mưa, nên nhớ rằng xe vẫn chạy.",
                  "Bao giờ tôi cũng đến sớm.",
                  "Vì sao họ về là câu hỏi khó.",
                  "Dưới mái hiên người mẹ đã giúp con.",
                  "Trong quá trình thử nghiệm thiết bị đã giúp giảm chi phí.",
                  "Trong quá trình làm việc nhóm đã giúp tôi.",
                  "Qua cuộc họp Lan đã chứng minh điều đó.",
                  "Đề nghị các đội cần cẩu đến sớm.",
                  "Nguồn đã ghi. Truy cập ngày 12 tháng 8 năm 2020..",
                  "Họ đã quyên góp sách. Để giúp học sinh.",
                  "Cô nói “Vì sao xe dừng.”"]:
            with self.subTest(s=s):
                self.assertEqual(self.apply(s), s)

    def test_repairs(self):
        for a, b in [
            ("Đề nghị các bạn cần gửi báo cáo.", "Đề nghị các bạn gửi báo cáo."),
            ("Vì sao xe dừng.", "Vì sao xe dừng?"),
            ("Mặc dù giá vé tăng, nên lượng khách vẫn ổn định.",
             "Mặc dù giá vé tăng, lượng khách vẫn ổn định."),
            ("Trong quá trình thử nghiệm đã cho thấy kết quả tốt.",
             "Quá trình thử nghiệm đã cho thấy kết quả tốt.")]:
            with self.subTest(s=a):
                self.assertEqual(self.apply(a), b)

    def test_priority(self):
        self.assertEqual(replay("Vì sao xe dừng.", "Vì sao xe đã dừng?")[0], "Vì sao xe đã dừng?")

    def test_offline_and_offsets(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError):
            s = "Có 12 xe.  Vì sao 3 xe dừng."
            r = SemanticV6(Echo()).process_paragraph(s)
            self.assertEqual(r["corrected_text"], s[:-1]+"?")
            self.assertEqual(r["selections"][0]["gen_source"], "original")
            self.assertEqual(r["selections"][1]["gen_source"], "vi_v6_direct_question")
