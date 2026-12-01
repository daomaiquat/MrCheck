# -*- coding: utf-8 -*-
"""
common/sentence_splitter.py — Tách câu trả về OFFSET (plan I.4.1)

split_spans(text) -> [(start, end), ...]
  - text[start:end] là nguyên văn câu (không gồm khoảng trắng đầu/cuối).
  - Khoảng trắng / xuống dòng GIỮA các span không thuộc câu nào -> ghép lại giữ nguyên byte.
  - Không dùng hàm thư viện chỉ trả chuỗi rồi căn lại bằng find (plan I.4.1).

Ranh giới câu: dấu kết câu (. ! ? …, có thể kèm ngoặc/nháy đóng) + khoảng trắng, hoặc xuống dòng,
hoặc dấu chấm dính liền chữ hoa khi người viết quên dấu cách ("sport.My" — lỗi rất hay gặp ở bài người học).
Ca biên đã xử lý (có kiểm thử): dấu ba chấm, viết tắt (Mr., Dr., e.g., TP.HCM, v.v.),
tên viết tắt (J. K.), số thập phân (3.5), câu trong ngoặc kép (kể cả trích dẫn giữa câu),
xuống dòng giữa đoạn,
câu cuối thiếu dấu kết thúc.
"""
from __future__ import annotations

import re
from typing import List, Tuple

Span = Tuple[int, int]

_BOUNDARY = re.compile(
    r"[.!?…]+[\"'”’»)\]]*(?=\s)"              # dấu kết câu + khoảng trắng
    r"|(?<=[a-z]{2})[.!?](?=[A-Z][a-z])")      # thiếu dấu cách: "sport.My favorite" (không đụng U.S.A, TP.HCM)
_ABBREVIATIONS = {
    # tiếng Anh
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k",
    "fig", "approx", "dept", "inc", "ltd", "a.m", "p.m", "no",
    # tiếng Việt
    "tp", "ths", "th.s", "ts", "pgs", "gs", "bs", "v.v", "tr", "q",
}
# Vừa là viết tắt vừa có thể kết câu: chỉ tách khi chữ sau viết hoa
_MAY_END = {"etc", "v.v", "inc", "ltd", "a.m", "p.m", "u.s", "u.k", "no"}


def _is_abbreviation(text: str, punct_start: int, punct_end: int, next_char: str) -> bool:
    if text[punct_start:punct_end] != ".":
        return False
    m = re.search(r"[\w.]+$", text[:punct_start])
    if not m:
        return False
    word = m.group(0)
    if len(word) == 1 and word.isalpha() and word.isupper() and word != "I":
        return True                                   # J. K. Rowling
    core = word.lower().rstrip(".")
    if core in _ABBREVIATIONS:
        return not (core in _MAY_END and next_char.isupper())
    if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word):
        return True                                   # J.R.R. Tolkien, U.S.A. (luôn coi là viết tắt)
    return False


def split_spans(text: str) -> List[Span]:
    spans: List[Span] = []
    for line in re.finditer(r"[^\n]+", text):                 # xuống dòng luôn là ranh giới
        ls, le = line.start(), line.end()
        seg_start = ls
        for m in _BOUNDARY.finditer(text, ls, le):
            nxt = re.search(r"\S", text[m.end():le])
            next_char = nxt.group(0) if nxt else ""
            # điểm chấm của câu là ký tự '.' đầu tiên trong cụm dấu (bỏ ngoặc đóng)
            punct = re.match(r"[.!?…]+", text[m.start():m.end()])
            if _is_abbreviation(text, m.start(), m.start() + punct.end(), next_char):
                continue
            # Câu hỏi/câu trích trong ngoặc giữa câu: 'asked "why?" and left' -> không tách
            if m.end() - m.start() > punct.end() and next_char.islower():
                continue
            _add(text, seg_start, m.end(), spans)
            seg_start = m.end()
        _add(text, seg_start, le, spans)
    return spans


def _add(text: str, start: int, end: int, spans: List[Span]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start, end))


def split_sentences(text: str) -> List[str]:
    return [text[s:e] for s, e in split_spans(text)]
