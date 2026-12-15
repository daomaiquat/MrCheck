# -*- coding: utf-8 -*-
"""
common/margin_selection.py — Tầng chọn ứng viên (plan I.6), phiên bản cấp câu cho run C

Với mỗi câu (pool = câu gốc + ứng viên mô hình):
  1. Lọc cứng ở cấp ứng viên: multiset số liệu phải giữ nguyên (plan I.6 "bảo toàn số liệu").
     Phiên bản này chỉ so SỐ (regex, chuẩn hóa "1,000" = "1000"); tên riêng/NER để bản sau.
  2. Xếp hạng ứng viên mô hình bằng tổ hợp z-score TRONG POOL của câu đó (plan I.5.5):
         z_tổng(c) = w_logp · z(logp_tok) + w_pll · z(pll_tok) + w_edit · z(−số_token_sửa)
     Đặc trưng thứ ba ưu tiên bản sửa ít chữ (BEA chấm theo kiểu sửa tối thiểu; plan I.6 cũng
     ưu tiên "bản ít chỉnh sửa hơn" khi hòa). Hòa điểm -> beam cao hơn.
  3. Margin trên tổ hợp THÔ (plan I.6):
         margin = [w_logp·logp_tok + w_pll·pll_tok − w_edit·số_token_sửa](ứng viên tốt nhất) − [...](câu gốc)
     margin ≥ τ -> nhận ứng viên, ngược lại giữ câu gốc. Câu gốc luôn hợp lệ.
     Ghi chú: hiệu chỉnh offset logP(s|s) theo nguồn (plan I.5.3) là một hằng số cộng vào điểm
     câu gốc, nên khi chỉ có MỘT nguồn sinh thì nó tương đương dời τ — τ dò trên TUNE đã hấp thụ.
     Khi thêm nguồn thứ hai (GECToR) mới cần offset riêng từng nguồn.

Ở cấp câu với λ = 0 (chưa dùng gain câu kề) và không ép ngân sách, DP cấp đoạn của plan I.6
tách thành chọn độc lập từng câu — chính là hàm `select()` dưới đây.
Trọng số và τ KHÔNG hard-code ở đây (plan I.9): truyền qua SelectionConfig, lưu trong manifest.
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_TOK = re.compile(r"\w+|[^\w\s]")
_THOUSANDS = re.compile(r"^\d{1,3}(,\d{3})+$")


@dataclass
class SelectionConfig:
    w_logp: float = 1.0
    w_pll: float = 0.0
    w_edit: float = 0.0
    tau: float = float("-inf")          # -inf: luôn nhận ứng viên tốt nhất nếu có
    use_multiset: bool = True
    keep_beam0_only: bool = False       # True: không rerank, chỉ quyết định beam 0 hay câu gốc
    eps: float = 1e-6

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tau"] = None if math.isinf(self.tau) else self.tau
        return d


def numbers_multiset(text: str) -> Counter:
    out = Counter()
    for m in _NUM.findall(text):
        out[m.replace(",", "") if _THOUSANDS.match(m) else m] += 1
    return out


def edit_size(source: str, candidate: str) -> int:
    """Số token bị đổi (xóa/thêm/thay) giữa câu gốc và ứng viên, căn bằng difflib."""
    a, b = _TOK.findall(source), _TOK.findall(candidate)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in
               difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")


def zscores(values: Sequence[float], eps: float = 1e-6) -> List[float]:
    n = len(values)
    if n == 0:
        return []
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    if std < eps:                         # mọi ứng viên bằng nhau -> để hòa, beam rank quyết định
        return [0.0] * n
    return [(v - mean) / std for v in values]


def best_and_margin(pool: Sequence[dict], cfg: SelectionConfig) -> Tuple[Optional[int], float, int]:
    """(chỉ số ứng viên mô hình tốt nhất hoặc None, margin thô so với câu gốc, số ứng viên bị lọc)."""
    orig = next(j for j, c in enumerate(pool) if c["gen_source"] == "original")
    src_nums = numbers_multiset(pool[orig]["candidate_text"]) if cfg.use_multiset else None
    model = [j for j, c in enumerate(pool) if c["gen_source"] != "original"]
    if cfg.keep_beam0_only:
        model = [j for j in model if pool[j]["beam_rank"] == 0]
    valid = [j for j in model
             if not cfg.use_multiset or numbers_multiset(pool[j]["candidate_text"]) == src_nums]
    n_filtered = len(model) - len(valid)
    if not valid:
        return None, float("-inf"), n_filtered

    logp = [c.get("logp_tok") or 0.0 for c in pool]
    pll = [c.get("pll_tok") or 0.0 for c in pool]
    src = pool[orig]["candidate_text"]
    neg_edit = [-float(c["n_edit"]) if c.get("n_edit") is not None else -float(edit_size(src, c["candidate_text"]))
                for c in pool]
    zl, zp, ze = zscores(logp, cfg.eps), zscores(pll, cfg.eps), zscores(neg_edit, cfg.eps)
    zc = [cfg.w_logp * a + cfg.w_pll * b + cfg.w_edit * e for a, b, e in zip(zl, zp, ze)]
    best = max(valid, key=lambda j: (zc[j], -(pool[j]["beam_rank"] or 0)))

    def raw(j: int) -> float:
        return cfg.w_logp * logp[j] + cfg.w_pll * pll[j] + cfg.w_edit * neg_edit[j]

    return best, raw(best) - raw(orig), n_filtered


def select(pool: Sequence[dict], cfg: SelectionConfig) -> Tuple[int, str, int]:
    """Trả về (chỉ số được chọn, lý do, số ứng viên bị lọc) — khớp trường selection.jsonl (I.3)."""
    orig = next(j for j, c in enumerate(pool) if c["gen_source"] == "original")
    best, margin, n_filtered = best_and_margin(pool, cfg)
    if best is None:
        return orig, "no_valid_candidate", n_filtered
    if margin >= cfg.tau:
        return best, "accepted", n_filtered
    return orig, "kept_original_margin", n_filtered
