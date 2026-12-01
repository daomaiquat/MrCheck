# -*- coding: utf-8 -*-
"""
en/data/paragraph_builder.py — Dựng bộ đánh giá MỨC ĐOẠN từ json/*.dev.json (plan E.3.2, E.3.4)

1. Chuẩn hóa dấu câu như json_to_m2.py, cắt bài thành đoạn theo đúng định nghĩa của json_to_m2.py
   (mỗi chuỗi ký tự liên tục không chứa "\\n" là một đoạn) — để khớp với cách sinh file M2.
2. Gộp khoảng trắng thừa trong đoạn và dời offset edit tương ứng.
3. Áp edit của người chấm (offset ký tự) TỪ CUỐI VỀ ĐẦU; bỏ edit correction = null (chỉ phát hiện);
   "" = xóa. Đoạn có edit chạm ranh giới đoạn, edit chèn xuống dòng, hoặc edit chồng lấn -> LOẠI,
   có đếm và báo tỷ lệ.
4. Chia TUNE/FINAL theo đúng chia bài của m2_loader (cùng bài -> cùng split).
5. Tách câu bằng common/sentence_splitter (offset) và đo:
     - số đoạn mà đoạn gốc và đoạn gold tách ra số câu khác nhau (độ tin cậy bộ đoạn)
     - tỷ lệ câu M2 khớp nguyên văn một câu của bộ tách (plan E.3.4; lệch > 2% phải xem lại)
6. Xuất runs/en/data/:
     paragraphs.jsonl          schema I.3: para_id, lang, text, split, origin, sent_spans
     paragraphs.gold.jsonl     para_id, gold_text, n_edits, n_detection_only
     para_stats.json
   và với --refs (cần ERRANT): <split>.para.m2 / .para.src.tok.txt / .para.src.txt
   Tham chiếu mức đoạn sinh bằng ERRANT từ cặp (đoạn gốc, đoạn gold) — giống errant_parallel —
   nên cùng một cách gán edit với câu trả lời của hệ thống.

Chạy:
    python -m en.data.paragraph_builder --refs
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from common.sentence_splitter import split_spans
from en.data.m2_loader import (_NORM_TABLE, DEFAULT_JSON_DIR, DEFAULT_OUT, SUBSETS, load_dev,
                               read_jsonl)


@dataclass
class Paragraph:
    para_id: str
    essay_id: str
    subset: str
    text: str
    gold: Optional[str] = None
    split: Optional[str] = None
    n_edits: int = 0
    n_detection_only: int = 0
    drop_reason: Optional[str] = None
    spans: List[Tuple[int, int]] = field(default_factory=list)


def collapse_ws(text: str) -> Tuple[str, List[int]]:
    """Gộp mọi chuỗi khoảng trắng thành 1 dấu cách, bỏ đầu/cuối.
    Trả về (văn bản mới, bảng ánh xạ chỉ số cũ -> mới, dài len(text)+1)."""
    out: List[str] = []
    mapping: List[int] = []
    prev_space = True                      # True ở đầu -> bỏ khoảng trắng đầu
    for ch in text:
        mapping.append(len(out))
        if ch.isspace():
            if not prev_space:
                out.append(" ")
            prev_space = True
        else:
            out.append(ch)
            prev_space = False
    mapping.append(len(out))
    new = "".join(out)
    if new.endswith(" "):
        new = new[:-1]
        mapping = [min(m, len(new)) for m in mapping]
    return new, mapping


def apply_char_edits(text: str, edits: Sequence[Tuple[int, int, str]]) -> str:
    """Áp edit offset ký tự từ cuối về đầu. Lỗi nếu chồng lấn."""
    out = text
    last_start = len(text) + 1
    for s, e, cor in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        if e > last_start:
            raise ValueError("edit chồng lấn")
        out = out[:s] + cor + out[e:]
        last_start = s
    return out


def build_paragraphs(json_dir: Path = DEFAULT_JSON_DIR, subsets: Sequence[str] = SUBSETS,
                     coder: int = 0) -> List[Paragraph]:
    paras: List[Paragraph] = []
    for sub in subsets:
        for rec in read_jsonl(Path(json_dir) / f"{sub}.dev.json"):
            text = rec["text"].translate(_NORM_TABLE)
            edits = next((e for c, e in rec["edits"] if c == coder), [])
            for k, m in enumerate(re.finditer(r"[^\n]+", text)):
                ps, pe = m.start(), m.end()
                raw = m.group(0)
                clean, mp = collapse_ws(raw)
                p = Paragraph(f"{rec['id']}-p{k:02d}", str(rec["id"]), sub, clean)
                if not clean:
                    continue
                inner: List[Tuple[int, int, str]] = []
                for s, e, cor in edits:
                    inside = ps <= s and e <= pe
                    if not inside:
                        if s < pe and e > ps:          # chồng lên đoạn nhưng không nằm gọn trong đoạn
                            p.drop_reason = "edit chạm ranh giới đoạn"
                        continue
                    if cor is None:
                        p.n_detection_only += 1
                        continue
                    cor = cor.translate(_NORM_TABLE)
                    if "\n" in cor:
                        p.drop_reason = "edit chèn xuống dòng"
                    inner.append((mp[s - ps], mp[e - ps], cor))
                p.n_edits = len(inner)
                if p.drop_reason is None:
                    try:
                        p.gold = collapse_ws(apply_char_edits(clean, inner))[0]
                    except ValueError:
                        p.drop_reason = "edit chồng lấn"
                paras.append(p)
    return paras


def _stream(s: str) -> str:
    return re.sub(r"\s+", "", s)


def compute_stats(paras: List[Paragraph], m2_sentences) -> dict:
    kept = [p for p in paras if p.drop_reason is None]
    for p in paras:
        p.spans = split_spans(p.text)
    mismatch = sum(len(p.spans) != len(split_spans(p.gold)) for p in kept)
    # Bộ tách câu so với đơn vị câu của M2 (plan E.3.4)
    ours = Counter(_stream(p.text[s:e]) for p in paras for s, e in p.spans)
    m2 = Counter(_stream("".join(s.tokens)) for s in m2_sentences)
    matched = sum((ours & m2).values())
    stats = {
        "essays": len({p.essay_id for p in paras}),
        "paragraphs": len(paras),
        "kept": len(kept),
        "dropped": dict(Counter(p.drop_reason for p in paras if p.drop_reason)),
        "dropped_ratio": round(1 - len(kept) / max(1, len(paras)), 4),
        "kept_by_split": dict(Counter(p.split for p in kept)),
        "sentences_in_kept": sum(len(p.spans) for p in kept),
        "orig_vs_gold_sentence_count_mismatch": mismatch,
        "orig_vs_gold_mismatch_ratio": round(mismatch / max(1, len(kept)), 4),
        "m2_sentences": sum(m2.values()),
        "m2_sentences_matched_by_splitter": matched,
        "splitter_vs_m2_mismatch_ratio": round(1 - matched / max(1, sum(m2.values())), 4),
        "paragraphs_with_edits": sum(p.n_edits > 0 for p in kept),
    }
    return stats


def export(paras: List[Paragraph], stats: dict, out_dir: Path = DEFAULT_OUT) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = [p for p in paras if p.drop_reason is None]
    with (out_dir / "paragraphs.jsonl").open("w", encoding="utf-8") as fh:
        for p in kept:
            fh.write(json.dumps({"para_id": p.para_id, "lang": "en", "text": p.text, "split": p.split,
                                 "origin": f"wi+locness-2.1/{p.subset}.dev",
                                 "sent_spans": [list(s) for s in p.spans]}, ensure_ascii=False) + "\n")
    with (out_dir / "paragraphs.gold.jsonl").open("w", encoding="utf-8") as fh:
        for p in kept:
            fh.write(json.dumps({"para_id": p.para_id, "gold_text": p.gold, "n_edits": p.n_edits,
                                 "n_detection_only": p.n_detection_only}, ensure_ascii=False) + "\n")
    (out_dir / "para_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def build_refs(paras: List[Paragraph], out_dir: Path = DEFAULT_OUT, annotator=None) -> None:
    """<split>.para.m2 + .para.src.tok.txt + .para.src.txt (cần ERRANT)."""
    if annotator is None:
        import errant
        annotator = errant.load("en")
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x   # noqa: E731
    kept = [p for p in paras if p.drop_reason is None]
    for split in ("tune", "final"):
        group = [p for p in kept if p.split == split]
        blocks, toks, texts = [], [], []
        for p in tqdm(group, desc=f"ERRANT tham chiếu đoạn ({split})"):
            tok = " ".join(t.text for t in annotator.parse(p.text, tokenise=True) if not t.is_space)
            orig = annotator.parse(tok, tokenise=False)          # đúng cách errant_wrapper đọc câu gốc
            gold = annotator.parse(p.gold, tokenise=True)
            edits = annotator.annotate(orig, gold)
            lines = ["S " + tok] + ([e.to_m2(0) for e in edits] or
                                    ["A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"])
            blocks.append("\n".join(lines))
            toks.append(tok)
            texts.append(p.text)
        (out_dir / f"{split}.para.m2").write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
        (out_dir / f"{split}.para.src.tok.txt").write_text("".join(t + "\n" for t in toks), encoding="utf-8")
        (out_dir / f"{split}.para.src.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Dựng bộ đánh giá mức đoạn từ JSON W&I+LOCNESS dev")
    ap.add_argument("--refs", action="store_true", help="sinh thêm file M2 tham chiếu mức đoạn (cần ERRANT)")
    args = ap.parse_args(argv)

    m2_sents = load_dev()                                   # cùng chia bài TUNE/FINAL với mức câu
    essay_split = {s.essay_id: s.split for s in m2_sents}
    paras = build_paragraphs()
    for p in paras:
        p.split = essay_split[p.essay_id]
    stats = compute_stats(paras, m2_sents)
    export(paras, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.refs:
        build_refs(paras)
        print("Đã ghi tune/final .para.m2, .para.src.tok.txt, .para.src.txt")


if __name__ == "__main__":
    main()
