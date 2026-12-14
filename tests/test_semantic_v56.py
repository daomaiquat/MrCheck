import unittest
from common.sentence_splitter import split_sentences_with_spans
from vi.semantic_v56 import SemanticV56, choose, safe_parts


class Echo:
    def process_paragraph(self, text, para_id):
        rows = [dict(source=text[a:b],chosen=text[a:b],gen_source="original",
                     eligible_alternatives=0) for a,b in split_sentences_with_spans(text)]
        return dict(para_id=para_id, corrected_text=text, selections=rows)


class Trial(unittest.TestCase):
    def test_fallback(self):
        def down(stage,text):
            raise TimeoutError()
        text = "Vì sao xe dừng."
        self.assertEqual(SemanticV56(Echo(),down).process_paragraph(text), Echo().process_paragraph(text,"inference"))

    def test_reject_merge(self):
        text = "Họ đã quyên góp sách. Để giúp học sinh."
        self.assertIsNone(safe_parts(text,text.replace(". Để"," để")))
        self.assertEqual(SemanticV56(Echo()).process_paragraph(text)["corrected_text"],text)

    def test_malformed(self):
        self.assertEqual(choose("Xin chào.","Xin chào.",lambda *_: ["invalid"])[1], "invalid_options")

    def test_offsets(self):
        s = "Xe dừng.  Vì sao xe dừng."
        def choices(stage,text):
            return None if stage=="context" else (text[:-1]+"?",text)
        out=SemanticV56(Echo(),choices).process_paragraph(s)
        self.assertEqual(out["corrected_text"],s[:-1]+"?")
        self.assertEqual(out["selections"][-1]["chosen"],"Vì sao xe dừng?")

    def test_no_remote_for_v4_change(self):
        self.assertEqual(choose("Câu gốc.","Đã sửa.",lambda *_: self.fail())[0],"Đã sửa.")

    def test_no_api(self):
        s="Chuyến xe sẽ sẽ tới trường."
        self.assertEqual(SemanticV56(Echo()).process_paragraph(s)["corrected_text"],"Chuyến xe sẽ tới trường.")

    def test_quantity(self):
        s="Đề nghị các bạn cần giữ 5 chỗ."
        self.assertEqual(choose(s,s,lambda *_: (s,"Đề nghị các bạn giữ 6 chỗ."))[0],s)
