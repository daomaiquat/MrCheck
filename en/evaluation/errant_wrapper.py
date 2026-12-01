# -*- coding: utf-8 -*-
"""
en/evaluation/errant_wrapper.py — Chấm điểm bằng ERRANT (plan E.3.1, E.3.5, I.8)

Luồng chấm một hệ thống
-----------------------
    câu gốc (token M2)  ─┐
                         ├─ ERRANT annotate ─> hyp.m2 ─┐
    câu hệ thống sửa   ──┘                             ├─ errant_compare ─> TP/FP/FN/P/R/F0.5
                                    ref.m2 (gold) ─────┘

- Câu gốc LUÔN lấy từ bản token của M2 (`<split>.src.tok.txt`), không tách token lại.
- Câu hệ thống sửa là văn bản thường -> ERRANT tự tách token bằng spaCy (tokenise=True).
- Báo cáo hai mặt như plan I.1: SỬA (span-based correction, mặc định) và PHÁT HIỆN (`-ds`).
- Điểm chính thức lấy từ chính lệnh `errant_compare` (gọi qua subprocess);
  `score_m2()` viết lại bằng Python thuần chỉ để ĐỐI CHIẾU — hai bên phải ra cùng số.

Kiểm tra nhanh (chạy một lần sau khi cài):
    python -m en.evaluation.errant_wrapper --sanity --split tune

Chấm một file kết quả (mỗi dòng một câu, đúng thứ tự `<split>.src.txt`):
    python -m en.evaluation.errant_wrapper --hyp runs/en/t5_top1.tune.txt --split tune --name t5_top1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from en.data.m2_loader import DEFAULT_OUT as DATA_DIR
from en.data.m2_loader import SKIP_TYPES, M2Sentence, detokenize, parse_m2

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "runs" / "en" / "eval"
NOOP_LINE = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"

_annotator = None


def get_annotator():
    """Nạp ERRANT một lần (mất vài giây vì nạp spaCy)."""
    global _annotator
    if _annotator is None:
        import errant
        _annotator = errant.load("en")
    return _annotator


# ============================================================================
# 1. Sinh hyp.m2 từ câu hệ thống sửa
# ============================================================================
def hyp_to_m2(orig_tok: Sequence[str], hyp: Sequence[str], hyp_tokenized: bool = False,
              annotator=None, progress: bool = True, src_text: Optional[Sequence[str]] = None) -> str:
    """Trả về nội dung file M2 của hệ thống. orig_tok: câu gốc dạng token (cách nhau dấu cách).
    src_text (tùy chọn): câu gốc dạng văn bản thường. Câu hệ thống trùng câu gốc thì dùng luôn bản
    token gốc -> chắc chắn 0 edit (tránh edit giả do tách token lại, vd "e-mail" vs "e - mail")."""
    if len(orig_tok) != len(hyp):
        raise ValueError(f"số câu lệch: gốc {len(orig_tok)}, hệ thống {len(hyp)}")
    annotator = annotator or get_annotator()
    if src_text is not None and not hyp_tokenized:
        hyp = [o if " ".join(h.split()) == " ".join(t.split()) else h
               for o, h, t in zip(orig_tok, hyp, src_text)]
        tok_flags = [" ".join(h.split()) == " ".join(o.split()) for o, h in zip(orig_tok, hyp)]
    else:
        tok_flags = [hyp_tokenized] * len(hyp)
    rows = zip(orig_tok, hyp, tok_flags)
    if progress:
        try:
            from tqdm import tqdm
            rows = tqdm(rows, total=len(hyp), desc="ERRANT annotate", leave=False)
        except ImportError:
            pass
    blocks = []
    for o, h, is_tok in rows:
        orig = annotator.parse(o.strip(), tokenise=False)
        cor = annotator.parse(h.strip(), tokenise=not is_tok)
        edits = annotator.annotate(orig, cor)
        lines = ["S " + o.strip()] + ([e.to_m2(0) for e in edits] or [NOOP_LINE])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n\n"


# ============================================================================
# 2. Chấm điểm chính thức qua errant_compare
# ============================================================================
_HEADER = re.compile(r"^TP\tFP\tFN\tPrec\tRec\tF[\d.]+$")


def parse_compare_output(text: str) -> Dict[str, object]:
    """Đọc bảng in ra của errant_compare -> {'TP','FP','FN','P','R','F0.5', 'categories'?}."""
    lines = text.splitlines()
    result: Dict[str, object] = {}
    for i, ln in enumerate(lines):
        if _HEADER.match(ln.strip()) and i + 1 < len(lines):
            tp, fp, fn, p, r, f = lines[i + 1].split("\t")
            result = {"TP": int(tp), "FP": int(fp), "FN": int(fn),
                      "P": float(p), "R": float(r), "F0.5": float(f)}
    if not result:
        raise RuntimeError("không đọc được kết quả errant_compare:\n" + text[-800:])
    cats = {}
    in_cats = False
    for ln in lines:
        if ln.startswith("Category"):
            in_cats = True
            continue
        if in_cats:
            parts = ln.split()
            if len(parts) != 7 or ln.startswith("="):
                in_cats = False
                continue
            cats[parts[0]] = {"TP": int(parts[1]), "FP": int(parts[2]), "FN": int(parts[3]),
                              "P": float(parts[4]), "R": float(parts[5]), "F0.5": float(parts[6])}
    if cats:
        result["categories"] = cats
    return result


def errant_compare(hyp_m2: Path, ref_m2: Path, detection: bool = False,
                   cat: Optional[int] = None) -> Dict[str, object]:
    """Gọi errant_compare bằng đúng Python đang chạy (không phụ thuộc PATH, chạy được trên Windows)."""
    args = ["-hyp", str(hyp_m2), "-ref", str(ref_m2)]
    if detection:
        args.append("-ds")
    if cat:
        args += ["-cat", str(cat)]
    code = "import sys; from errant.commands.compare_m2 import main; sys.argv=['errant_compare']+sys.argv[1:]; main()"
    # ERRANT mở file bằng open() không ghi encoding: trên Windows mặc định là cp1252 -> ép UTF-8.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, "-c", code, *args], capture_output=True,
                          text=True, encoding="utf-8", env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"errant_compare lỗi:\n{proc.stderr[-1500:]}")
    return parse_compare_output(proc.stdout)


# ============================================================================
# 3. Bản Python thuần để đối chiếu (một người chấm — đúng với W&I dev)
# ============================================================================
def _prf(tp: int, fp: int, fn: int, beta: float = 0.5) -> Tuple[float, float, float]:
    """Giống computeFScore của ERRANT: không có dự đoán -> P = 1.0; không có lỗi -> R = 1.0."""
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def _edit_set(s: M2Sentence, coder: int, detection: bool) -> set:
    out = set()
    for e in s.edits:
        if e.coder != coder or e.type == "noop":
            continue
        if detection:
            out.add((e.start, e.end))                 # phát hiện: chỉ cần đúng vị trí (kể cả UNK)
        elif e.type not in SKIP_TYPES:
            out.add((e.start, e.end, e.correction))   # sửa: đúng vị trí + đúng nội dung
    return out


def score_m2(hyp: Sequence[M2Sentence], ref: Sequence[M2Sentence], detection: bool = False) -> Dict[str, float]:
    if len(hyp) != len(ref):
        raise ValueError(f"số câu lệch: hyp {len(hyp)}, ref {len(ref)}")
    tp = fp = fn = 0
    for i, (h, r) in enumerate(zip(hyp, ref)):
        if h.tokens != r.tokens:
            raise ValueError(f"câu #{i} không cùng câu gốc: {h.source_tok[:50]!r} / {r.source_tok[:50]!r}")
        coders = sorted({e.coder for e in r.edits}) or [0]
        hs = _edit_set(h, 0, detection)
        best = None
        for c in coders:   # nhiều người chấm: lấy người cho kết quả tốt nhất ở câu này
            rs = _edit_set(r, c, detection)
            cand = (len(hs & rs), len(hs - rs), len(rs - hs))
            if best is None or (cand[0], -cand[1] - cand[2]) > (best[0], -best[1] - best[2]):
                best = cand
        tp, fp, fn = tp + best[0], fp + best[1], fn + best[2]
    p, r_, f = _prf(tp, fp, fn)
    return {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r_, "F0.5": f}


# ============================================================================
# 4. Một hàm chấm trọn gói
# ============================================================================
def read_lines(path: Path) -> List[str]:
    return Path(path).read_text(encoding="utf-8").splitlines()


def per_item_counts(hyp_m2: Path, ref_m2: Path, detection: bool = False) -> List[Tuple[int, int, int]]:
    """(TP, FP, FN) từng câu/đoạn — dùng cho bootstrap."""
    out = []
    for h, r in zip(parse_m2(hyp_m2), parse_m2(ref_m2)):
        hs, rs = _edit_set(h, 0, detection), _edit_set(r, 0, detection)
        out.append((len(hs & rs), len(hs - rs), len(rs - hs)))
    return out


def evaluate(hyp: Sequence[str], split: str = "tune", name: str = "system",
             hyp_tokenized: bool = False, data_dir: Path = DATA_DIR, out_dir: Path = EVAL_DIR,
             cat: Optional[int] = None, check: bool = True, unit: str = "") -> Dict[str, object]:
    """Chấm danh sách câu hệ thống (đúng thứ tự `<split><unit>.src.txt`). Ghi hyp.m2 + kết quả JSON.
    unit = "" (mức câu, đơn vị M2) hoặc ".para" (mức đoạn, file do paragraph_builder tạo)."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_m2 = data_dir / f"{split}{unit}.m2"
    orig_tok = read_lines(data_dir / f"{split}{unit}.src.tok.txt")
    hyp_m2 = out_dir / f"{name}.{split}{unit}.hyp.m2"
    src_text = read_lines(data_dir / f"{split}{unit}.src.txt")
    hyp_m2.write_text(hyp_to_m2(orig_tok, list(hyp), hyp_tokenized, src_text=src_text), encoding="utf-8")

    result: Dict[str, object] = {"name": name, "split": split, "unit": unit or "sentence",
                                 "n_sentences": len(orig_tok), "hyp_m2": str(hyp_m2), "ref_m2": str(ref_m2),
                                 "correction": errant_compare(hyp_m2, ref_m2, cat=cat),
                                 "detection": errant_compare(hyp_m2, ref_m2, detection=True)}
    if check:  # đối chiếu với bản Python thuần: lệch nghĩa là có lỗi trong pipeline chấm
        hyp_s, ref_s = parse_m2(hyp_m2), parse_m2(ref_m2)
        for mode, det in (("correction", False), ("detection", True)):
            mine = score_m2(hyp_s, ref_s, detection=det)
            official = result[mode]
            same = all(mine[k] == official[k] for k in ("TP", "FP", "FN"))
            result[f"{mode}_crosscheck"] = "khớp" if same else f"LỆCH: python={mine}"
    (out_dir / f"{name}.{split}{unit}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    return result


def format_row(label: str, res: Dict[str, object]) -> str:
    c, d = res["correction"], res["detection"]
    return (f"{label:<34}{c['TP']:>6}{c['FP']:>6}{c['FN']:>6}{c['P']:>8.4f}{c['R']:>8.4f}{c['F0.5']:>8.4f}"
            f"   {d['P']:>7.4f}{d['R']:>7.4f}{d['F0.5']:>7.4f}   {res.get('correction_crosscheck', '')}")


HEADER = (f"{'':<34}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F0.5':>8}"
          f"   {'dP':>7}{'dR':>7}{'dF0.5':>7}   đối chiếu")


# ============================================================================
# 5. Kiểm tra sức khỏe pipeline chấm
# ============================================================================
def sanity(split: str = "tune", data_dir: Path = DATA_DIR) -> List[Tuple[str, Dict[str, object]]]:
    """4 phép thử, chạy trên chính dữ liệu gold:
    1. ref vs ref                       -> phải đúng 1.0 (kiểm cách đọc/ghi M2 + parse kết quả)
    2. gold token, ERRANT tự gán edit    -> trần do ERRANT căn edit khác người chấm (thường < 1.0)
    3. gold văn bản thường (detok->spaCy) -> trần thật của pipeline mô hình; 2 trừ 3 = thiệt hại do detok
    4. giữ nguyên câu gốc (run A)        -> TP = 0, P = 1.0, R = 0, F0.5 = 0
    """
    data_dir = Path(data_dir)
    ref = parse_m2(data_dir / f"{split}.m2")
    out = []

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    same = EVAL_DIR / f"sanity_ref.{split}.hyp.m2"
    same.write_text((data_dir / f"{split}.m2").read_text(encoding="utf-8"), encoding="utf-8")
    ref_m2 = data_dir / f"{split}.m2"
    r1 = {"correction": errant_compare(same, ref_m2), "detection": errant_compare(same, ref_m2, detection=True)}
    r1["correction_crosscheck"] = "khớp" if score_m2(ref, ref)["TP"] == r1["correction"]["TP"] else "LỆCH"
    out.append(("1. ref vs ref (phải = 1.0)", r1))

    gold_tok = [" ".join(s.gold_tokens()) for s in ref]
    out.append(("2. gold token (trần căn edit)", evaluate(gold_tok, split, "sanity_gold_tok", hyp_tokenized=True, data_dir=data_dir)))
    gold_txt = [detokenize(s.gold_tokens()) for s in ref]
    out.append(("3. gold văn bản (trần pipeline)", evaluate(gold_txt, split, "sanity_gold_detok", data_dir=data_dir)))
    out.append(("4. giữ nguyên câu gốc (run A)", evaluate([s.source_tok for s in ref], split, "sanity_copy", hyp_tokenized=True, data_dir=data_dir)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Chấm GEC tiếng Anh bằng ERRANT")
    ap.add_argument("--split", default="tune", choices=["tune", "final"])
    ap.add_argument("--sanity", action="store_true", help="chạy 4 phép thử pipeline chấm")
    ap.add_argument("--hyp", type=Path, help="file câu hệ thống sửa, mỗi dòng một câu")
    ap.add_argument("--hyp-tokenized", action="store_true", help="file hyp đã tách token sẵn")
    ap.add_argument("--name", default="system")
    ap.add_argument("--cat", type=int, choices=[1, 2, 3], help="in điểm theo loại lỗi ERRANT")
    args = ap.parse_args(argv)

    if args.split == "final":
        print("⚠️  Đang chấm FINAL. Plan I.8: chỉ chạy FINAL MỘT lần với cấu hình đã khóa.")
    if args.sanity:
        print(HEADER)
        for label, res in sanity(args.split):
            print(format_row(label, res))
    elif args.hyp:
        res = evaluate(read_lines(args.hyp), args.split, args.name, args.hyp_tokenized, cat=args.cat)
        print(HEADER)
        print(format_row(args.name, res))
        for k, v in sorted(res["correction"].get("categories", {}).items(), key=lambda kv: -kv[1]["FN"])[:25]:
            print(f"  {k:<16} TP={v['TP']:<5} FP={v['FP']:<5} FN={v['FN']:<5} F0.5={v['F0.5']}")
    else:
        ap.error("cần --sanity hoặc --hyp")


if __name__ == "__main__":
    main()
