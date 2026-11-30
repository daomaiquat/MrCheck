# -*- coding: utf-8 -*-
"""
common/candidate_pool.py — Hợp nhất pool ứng viên cho một câu (plan I.5.1–I.5.2, I.4.3)

- Chuẩn hóa ĐẦU RA mô hình (không đụng câu gốc): khoảng trắng thừa, khoảng trắng trước dấu câu.
  Hai chuẩn hóa còn lại của plan I.4.3 (bỏ dấu chấm cuối do mô hình tự thêm, giữ kiểu viết hoa
  đầu câu như câu gốc) để TẮT mặc định — bật/tắt chọn trên TUNE, ghi vào manifest.
- Lọc: rỗng, trùng nhau, trùng câu gốc, làm thay đổi số câu.
- Luôn thêm câu gốc vào pool (gen_source = "original", beam_rank = None) — câu gốc luôn hợp lệ.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?%)\]}])")
_BOUNDARY = re.compile(r"[.!?…]+[\"'”’)\]]*\s+[\"'“‘(\[]?[A-Z]")


@dataclass
class Candidate:
    candidate_text: str
    gen_source: str                  # tên checkpoint, hoặc "original" / "canonical"
    beam_rank: Optional[int] = None
    seq_logp: Optional[float] = None
    logp_tok: Optional[float] = None
    pll_tok: Optional[float] = None

    def to_row(self, para_id: str, sent_id: str, source_text: str) -> dict:
        """Một dòng candidates.jsonl đúng schema I.3."""
        return {"para_id": para_id, "sent_id": sent_id, "source_text": source_text, **asdict(self)}


@dataclass
class PoolStats:
    dropped_empty: int = 0
    dropped_duplicate: int = 0
    dropped_same_as_source: int = 0
    dropped_sentence_count: int = 0
    top1_unchanged: Dict[str, bool] = field(default_factory=dict)   # theo nguồn sinh


def normalize_output(text: str, source: str, drop_added_final_period: bool = False,
                     match_initial_case: bool = False) -> str:
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", _SPACES.sub(" ", text).strip())
    if drop_added_final_period and text.endswith(".") and not source.rstrip().endswith((".", "!", "?", "…")):
        text = text[:-1].rstrip()
    if match_initial_case and text and source and source[0].isalpha() and text[0].isalpha():
        text = (text[0].lower() if source[0].islower() else text[0].upper()) + text[1:]
    return text


def sentence_count(text: str) -> int:
    return 1 + len(_BOUNDARY.findall(text))


def build_pool(source: str, generated: Dict[str, Sequence[str]], **norm_kwargs) -> tuple:
    """generated: {gen_source: [ứng viên theo thứ hạng beam]}. Trả về (pool, PoolStats)."""
    stats = PoolStats()
    pool = [Candidate(source, "original")]
    seen = {_SPACES.sub(" ", source).strip()}
    n_src = sentence_count(source)
    for gen_source, cands in generated.items():
        for rank, raw in enumerate(cands):
            text = normalize_output(raw, source, **norm_kwargs)
            if rank == 0:
                stats.top1_unchanged[gen_source] = text == _SPACES.sub(" ", source).strip()
            if not text:
                stats.dropped_empty += 1
            elif text == _SPACES.sub(" ", source).strip():
                stats.dropped_same_as_source += 1
            elif text in seen:
                stats.dropped_duplicate += 1
            elif sentence_count(text) != n_src:
                stats.dropped_sentence_count += 1
            else:
                seen.add(text)
                pool.append(Candidate(text, gen_source, beam_rank=rank))
    return pool, stats
