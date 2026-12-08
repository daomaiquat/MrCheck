"""Dựng dữ liệu train/dev/select cho model spelling (GECToR-PhoBERT) và gom theo task.

Phần spelling (mục V.4.6 plan_v2.md):
- VSEC TUNE chia 3 phần ~60/10/30 stratified (train/dev/select) — **select là phần
  GECToR chưa từng thấy**, dành cho mọi phép đo/go-no-go có mặt model (chống
  thiên vị vì model học đúng các câu được đo).
- Cặp spell tổng hợp train-only (spell_A/B/C trong corpus fine-tune).
- ViLexNorm train split công bố (teencode/non-standard thật, ~8.372 cặp).
- Cặp clean identity mượn từ corpus — 3 nguồn trên 100% là câu có lỗi (đo
  2026-12-01), thiếu ví dụ "không có gì để sửa" thì model dễ sửa oan.

Phần grammar: copy byte-đồng nhất corpus fine-tune (19.426 cặp, đã khóa sha256
trong split_lock.json) sang thư mục task. Không file đã khóa nào bị sửa hay di
chuyển — mọi output là file mới tái lập được từ script này.

Chạy: ``PYTHONUTF8=1 py -m vi.data.spelling_dataset`` (từ gốc repo).
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

from vi.data import ParagraphRecord, read_paragraphs_jsonl

# ---------------------------------------------------------------- hash helpers

def _hash64(value: str) -> int:
    """blake2b 8-byte LE — cùng phép hash dùng cho cap G6a và n-gram."""
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "little"
    )


# ---------------------------------------------------------------- VSEC slice

def _vsec_stratum_key(rec: ParagraphRecord) -> tuple[int, bool, bool]:
    """VSEC không có nhãn loại lỗi → stratify theo hình dạng slot."""
    slots = rec.noise_slots
    has_del = any(s.template == "syllable_delete" for s in slots)
    has_alts = any(s.gold_alts for s in slots)
    return (min(len(slots), 3), has_del, has_alts)


def split_vsec_gector(
    records: list[ParagraphRecord],
) -> dict[str, list[ParagraphRecord]]:
    """Chia TUNE 60/10/30 stratified, deterministic (không RNG).

    Trong mỗi stratum: sort theo ``para_id`` rồi gán theo vị trí ``i % 10``
    (< 6 train, == 6 dev, >= 7 select) — mọi stratum đều giữ đúng tỉ lệ.
    """
    buckets: dict[tuple[int, bool, bool], list[ParagraphRecord]] = {}
    for rec in records:
        buckets.setdefault(_vsec_stratum_key(rec), []).append(rec)
    out: dict[str, list[ParagraphRecord]] = {"train": [], "dev": [], "select": []}
    for key in sorted(buckets):
        group = sorted(buckets[key], key=lambda r: r.para_id)
        for i, rec in enumerate(group):
            m = i % 10
            if m < 6:
                out["train"].append(rec)
            elif m == 6:
                out["dev"].append(rec)
            else:
                out["select"].append(rec)
    return out


def rebuild_clean_text(text: str, slots: list[dict]) -> str:
    """Áp gold từng slot vào text (gold rỗng = xóa span), từ cuối về đầu.

    ``slots`` là dict dạng I.3 (``pos``, ``gold``). Slot chồng lấn → ValueError.
    """
    edits = sorted(slots, key=lambda s: s["pos"][0])
    prev_end = -1
    for s in edits:
        start, end = s["pos"]
        if not (0 <= start < end <= len(text)) or start < prev_end:
            raise ValueError(f"slot chồng lấn hoặc sai lệch: pos={s['pos']}, text len={len(text)}")
        prev_end = end
    out = text
    for s in sorted(edits, key=lambda s: s["pos"][0], reverse=True):
        start, end = s["pos"]
        out = out[:start] + s["gold"] + out[end:]
    return out


# ---------------------------------------------------------------- pair record

def _pair(
    source: str,
    template: str,
    para_id: str,
    text: str,
    target: str,
    sent_idx: int = 0,
    noise_slots: list[dict] | None = None,
) -> dict:
    rec: dict = {
        "para_id": para_id,
        "source": source,
        "template": template,
        "sent_idx": int(sent_idx),
        "text": text,
        "target": target,
    }
    if noise_slots is not None:
        rec["noise_slots"] = noise_slots
    return rec


def _vsec_template(slots: list[dict]) -> str:
    has_rep = any(s["template"] != "syllable_delete" for s in slots)
    has_del = any(s["template"] == "syllable_delete" for s in slots)
    if has_rep and has_del:
        return "syllable_mixed"
    return "syllable_delete" if has_del else "syllable"


def _vsec_pairs(records: list[ParagraphRecord]) -> list[dict]:
    out: list[dict] = []
    for r in records:
        slots = [slot.model_dump(mode="json") for slot in r.noise_slots]
        target = rebuild_clean_text(r.text, slots)
        out.append(
            _pair(
                "vsec",
                _vsec_template(slots),
                r.para_id,
                r.text,
                target,
                noise_slots=slots,
            )
        )
    return out


# ---------------------------------------------------------------- build

# Ngưỡng chọn theo hash mod 10.000 (cùng style cap G6a — deterministic, không RNG)
_VILEXNORM_DEV = 478      # ~400/8.372 cặp dev
_SPELL_DEV = 454          # ~150/3.303 cặp dev
_CLEAN_TRAIN = 3602       # ~2.000/5.548 cặp clean vào train
_CLEAN_DEV = 90           # ~50 cặp clean vào dev


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_spelling_dataset(
    data_dir: str | Path = "data/vi",
) -> dict[str, dict[str, int]]:
    """Build spelling splits and the grammar corpus copy from the supplied data root."""
    data_dir = Path(data_dir)
    benchmarks = data_dir / "benchmarks"
    training = data_dir / "training"
    if not benchmarks.is_dir():
        # Standalone datasets can put the benchmark and training files at their root.
        benchmarks = training = data_dir
    spelling_dir = training / "spelling_model"
    grammar_dir = training / "grammar_model"

    grammar_corpus = benchmarks / "wiki_grammar_finetune_train.jsonl"
    corpus = _read_jsonl(grammar_corpus)
    spell_pairs = [p for p in corpus if p["template"] in ("spell_A", "spell_B", "spell_C")]
    clean_pairs = [p for p in corpus if p["template"] == "clean"]

    vl_pairs: list[dict] = []
    csv_path = data_dir / "raw" / "vilexnorm" / "train.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["original"] == row["normalized"]:
                continue
            vl_pairs.append(
                _pair(
                    "vilexnorm",
                    "word_norm",
                    f"vilexnorm_train_{i:05d}",
                    row["original"],
                    row["normalized"],
                )
            )

    vsec_tune = [r for r in read_paragraphs_jsonl(benchmarks / "vsec_all.jsonl") if r.split == "tune"]
    slices = split_vsec_gector(vsec_tune)

    # --- train
    train: list[dict] = list(_vsec_pairs(slices["train"]))
    for p in spell_pairs:
        key = f"gector|spell|{p['para_id']}|{p.get('sent_idx', 0)}"
        if _hash64(key) % 10000 >= _SPELL_DEV:
            train.append(
                _pair("wiki_spell", p["template"], p["para_id"], p["text"], p["target"], p.get("sent_idx", 0))
            )
    for p in vl_pairs:
        if _hash64(f"gector|vl|{p['para_id']}") % 10000 >= _VILEXNORM_DEV:
            train.append(p)
    for p in clean_pairs:
        h = _hash64(f"gector|clean|{p['para_id']}|{p.get('sent_idx', 0)}") % 10000
        if h < _CLEAN_TRAIN:
            train.append(
                _pair("wiki_clean", "clean", p["para_id"], p["text"], p["target"], p.get("sent_idx", 0))
            )

    # --- dev: VSEC 10% + lát nhỏ mỗi nguồn (early stopping phải thấy đủ loại lỗi)
    dev: list[dict] = list(_vsec_pairs(slices["dev"]))
    for p in spell_pairs:
        if _hash64(f"gector|spell|{p['para_id']}|{p.get('sent_idx', 0)}") % 10000 < _SPELL_DEV:
            dev.append(_pair("wiki_spell", p["template"], p["para_id"], p["text"], p["target"], p.get("sent_idx", 0)))
    for p in vl_pairs:
        if _hash64(f"gector|vl|{p['para_id']}") % 10000 < _VILEXNORM_DEV:
            dev.append(p)
    for p in clean_pairs:
        h = _hash64(f"gector|clean|{p['para_id']}|{p.get('sent_idx', 0)}") % 10000
        if _CLEAN_TRAIN <= h < _CLEAN_TRAIN + _CLEAN_DEV:
            dev.append(_pair("wiki_clean", "clean", p["para_id"], p["text"], p["target"], p.get("sent_idx", 0)))

    # --- select: CHỈ VSEC 30%, model không được train trên đó
    select: list[dict] = _vsec_pairs(slices["select"])

    _write_jsonl(spelling_dir / "train.jsonl", train)
    _write_jsonl(spelling_dir / "dev.jsonl", dev)
    _write_jsonl(spelling_dir / "select.jsonl", select)

    # --- grammar: copy byte-đồng nhất corpus đã khóa
    grammar_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(grammar_corpus, grammar_dir / "train.jsonl")

    stats: dict[str, dict[str, int]] = {}
    for name, records in (("train", train), ("dev", dev), ("select", select)):
        by_source: dict[str, int] = {}
        for rec in records:
            by_source[rec["source"]] = by_source.get(rec["source"], 0) + 1
        stats[f"spelling_{name}"] = {"total": len(records), **by_source}
    return stats


def main() -> None:
    stats = build_spelling_dataset()
    for name, counts in stats.items():
        print(name, counts)
    print("grammar_model/train.jsonl = copy byte-đồng nhất wiki_grammar_finetune_train.jsonl (19.426 cặp, sha256 đã khóa)")


if __name__ == "__main__":
    main()
