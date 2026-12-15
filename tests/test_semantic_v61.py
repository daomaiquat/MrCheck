import unittest
from vi.semantic_v61 import SemanticV61, suggest


class Echo:
    def process_paragraph(self, text, para_id):
        return dict(corrected_text=text, selections=[dict(source=text, chosen=text,
                                                          eligible_alternatives=0)])


class Local(unittest.TestCase):
    def test_cause(self):
        s = "Nguyên nhân đình trệ là do việc thiếu vốn."
        self.assertEqual(suggest(s, s)[0], "Nguyên nhân đình trệ là việc thiếu vốn.")

    def test_subject(self):
        s = "Nhìn những hàng cây gợi lên ký ức tuổi thơ."
        r = SemanticV61(Echo()).process_paragraph(s)
        self.assertEqual(r["corrected_text"], "Những hàng cây gợi lên ký ức tuổi thơ.")
        self.assertEqual(r["selections"][0]["chosen"], r["corrected_text"])

    def test_controls(self):
        for s in ["Nguyên nhân có thể là do sự cố điện.",
                  "Nguyên nhân vụ việc là do ai gây ra?",
                  "Nhìn những bức tranh, tôi nhớ quê nhà.",
                  "Nhìn những tấm ảnh tôi đã gợi cho em kỷ niệm.",
                  "Những hàng cây gợi lên ký ức tuổi thơ.",
                  "Nguyên nhân mất điện là sự cố đường dây.",
                  "“Nguyên nhân đình trệ là do việc thiếu vốn.”"]:
            with self.subTest(s=s):
                self.assertEqual(suggest(s, s)[0], s)

    def test_viewing_as_subject(self):
        for s in ["Nhìn những tấm ảnh gợi lên ký ức đau buồn là điều Lan luôn tránh.",
                  "Nhìn các biểu đồ gợi lên nhiều câu hỏi là một bài tập hữu ích.",
                  "Nhìn những tấm ảnh gợi lên nỗi nhớ quê có thể khiến Nam xúc động.",
                  "Nhìn các bức tranh gợi lên tuổi thơ giúp Hà thư giãn."]:
            with self.subTest(s=s):
                self.assertEqual(suggest(s, s)[0], s)

    def test_keep_v6(self):
        s = "Nguyên nhân đình trệ là do việc thiếu vốn."
        self.assertEqual(suggest(s, "Đã sửa.")[0], "Đã sửa.")


class Shift(unittest.TestCase):
    def test_shift_pipeline(self):
        class Mistake(Echo):
            def process_paragraph(self, text, para_id):
                r = super().process_paragraph(text, para_id)
                r["corrected_text"] = r["selections"][0]["chosen"] = text.replace("ca đêm", "cả đêm")
                return r
        s = "Tôi chưa nhận được 12 chiếc đèn của ca đêm."
        r = SemanticV61(Mistake()).process_paragraph(s)
        self.assertEqual(r["corrected_text"], s)
        self.assertEqual(r["selections"][0]["chosen"], s)
        self.assertEqual(r["selections"][0]["gen_source"], "vi_v61_shift")

    def test_duration(self):
        s = "Trời mưa ca đêm nên đường ngập."
        b = s.replace("ca đêm", "cả đêm")
        self.assertEqual(suggest(s, b)[0], b)

    def test_mixed(self):
        s = "Nhân viên ca đêm đã đã thức cả đêm."
        b = "Nhân viên cả đêm đã thức cả đêm."
        self.assertEqual(suggest(s, b)[0], "Nhân viên ca đêm đã thức cả đêm.")

    def test_real_duration(self):
        s = "Cơn mưa của cả đêm qua đã tạnh."
        self.assertEqual(suggest(s, s)[0], s)
