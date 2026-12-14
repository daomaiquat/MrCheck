import json
import unittest
from unittest.mock import Mock, MagicMock
from urllib.error import HTTPError
from vi.semantic_v56 import choose
from vi.v56_gemini import GeminiProvider, MODEL, possible


class TestGemini(unittest.TestCase):
    text="Vì sao xe chưa đến."

    def setUp(self):
        self.api=GeminiProvider("x"*32,max_calls=1)
        self.api._opener=Mock()

    def reply(self,text):
        r=MagicMock()
        r.__enter__.return_value.read.return_value=json.dumps({
            "modelVersion":MODEL,"candidates":[{"finishReason":"STOP",
            "content":{"parts":[{"text":text}]}}]}).encode()
        self.api._opener.open.return_value=r

    def test_cache(self):
        self.reply(json.dumps(dict(a=self.text[:-1]+"?",b="")))
        for _ in range(2):
            self.assertEqual(choose(self.text,self.text,self.api)[0],self.text[:-1]+"?")
        self.assertEqual(self.api._opener.open.call_count,1)

    def test_timeout(self):
        self.api._opener.open.side_effect=TimeoutError()
        self.assertEqual(choose(self.text,self.text,self.api)[0],self.text)

    def test_http(self):
        for code in (403,429,503):
            self.api.remaining=1
            self.api._opener.open.side_effect=HTTPError("url",code,"test",{},None)
            self.assertEqual(choose(self.text,self.text,self.api)[1],"provider_error")
            self.assertEqual(self.api.last_status,f"HTTP {code}")

    def test_limit(self):
        self.api.remaining=0
        self.assertEqual(choose(self.text,self.text,self.api)[0],self.text)
        self.api._opener.open.assert_not_called()

    def test_skip(self):
        s="Lan chưa nhận 12 hộp."
        self.assertEqual(choose(s,s,self.api)[0],s)
        self.api._opener.open.assert_not_called()

    def test_duplicate(self):
        self.reply('{"a":"one","a":"two","b":""}')
        self.assertEqual(choose(self.text,self.text,self.api)[1],"provider_error")

    def test_context(self):
        self.assertTrue(possible("context","Tuy trời mưa, nên đoàn vẫn đi."))

    def test_bad_suggestion(self):
        self.reply(json.dumps(dict(a="Vì sao xe đã đến?",b="")))
        self.assertEqual(choose(self.text,self.text,self.api)[0],self.text)
