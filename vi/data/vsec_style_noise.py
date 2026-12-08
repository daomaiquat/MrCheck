"""Sinh nhiễu kiểu VSEC cho train GECToR — Bước 2b, không đụng dev/SELECT.

Đề bài: GECToR đang học nhiễu từ cùng bộ sinh Wikipedia. Module này sinh thêm
nhiễu **theo kiểu VSEC** trên câu sạch, dùng **bảng nhầm lẫn dựng từ đúng phần
train 60% của VSEC TUNE** (các bản ghi ``source="vsec"`` trong
``data/vi/training/spelling_model/train.jsonl``) — tuyệt đối không dùng dev hay SELECT.

Ba phép nhiễu một câu sạch (đề bài: "chọn khoảng 8% âm tiết, thay bằng âm tiết
nhầm lẫn, thỉnh thoảng xoá hoặc lặp"), mirror đúng semantics slot VSEC đã đo
từ dữ liệu thật:

- **replace** (95%): thay âm tiết bằng âm tiết nhầm lẫn theo trọng số bảng;
  giữ hoa/thường và dấu câu dính token. Slot: span = token nhiễu (gồm dấu
  câu), gold = token gốc — như ``hoạc. → hoạch.``.
- **duplicate** (~3%): lặp âm tiết ("lặp"). Slot: span gồm khoảng trắng dẫn
  vào bản sao, gold rỗng, ``template="syllable_delete"`` — như ``ngoại
  ngoại`` trong VSEC.
- **omit** (~2%): bỏ một âm tiết ("xoá" — noisy thiếu từ). Slot neo vào token
  TRƯỚC: span = token neo, gold = "token_neo âm_tiếc_bị_bỏ" — đúng kiểu VSEC
  ``thỏa → thỏa mãn`` đo ở ``vsec_00865``.

Bất biến bắt buộc (kiểm trong code và trong test): ``rebuild_clean_text`` áp
lên (text nhiễu, slots) dựng lại đúng câu sạch; slot không chồng lấn, sắp theo
vị trí; mọi slot chạm đúng một token nguồn (tương thích ``vsec_slots`` của
scorer và ``seen_pairs``); sinh deterministic theo seed.

Câu sạch làm nền: target của cặp VSEC train (2.813 câu — cùng câu, kiểu lỗi
mới) và câu từ ``wiki_expansion_train.jsonl`` (train-only, đã qua kiểm trùng
n-gram 8). Không file đã khóa nào bị sửa — mọi output là file mới.

Chạy (từ gốc repo):
    python -X utf8 -m vi.data.vsec_style_noise \
        --output runs/vi/vsecstyle_noise/extra_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from vi.data import split_sentences_with_spans
from vi.data.gector_tags import tokenize, tokenize_with_offsets
from vi.data.spelling_dataset import rebuild_clean_text

OP_REPLACE = "replace"
OP_DUPLICATE = "duplicate"
OP_OMIT = "omit"
# tỉ lệ phép nhiễu: replace chủ đạo như VSEC (~97% slot), lặp và xoá "thỉnh thoảng"
DEFAULT_OP_MIX = {OP_REPLACE: 0.95, OP_DUPLICATE: 0.03, OP_OMIT: 0.02}
DEFAULT_RATE = 0.08
MIN_TOKENS = 4
MAX_TOKENS = 60


def split_token_edges(token: str) -> tuple[str, str, str]:
    """(prefix, core, suffix) — tách dấu câu dính mép token khỏi phần tra bảng."""
    start, end = 0, len(token)
    while start < end and not token[start].isalpha():
        start += 1
    while end > start and not token[end - 1].isalpha():
        end -= 1
    return token[:start], token[start:end], token[end:]


def build_confusion_table(train_pairs: list[dict]) -> dict[str, Counter[str]]:
    """Bảng correct_core → Counter[wrong_core], chỉ từ cặp VSEC train.

    Bỏ slot xóa (gold rỗng), slot chạm nhiều token và slot mà gold nhiều hơn
    một âm tiết — bảng phục vụ phép thay một âm tiết.
    """
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_pairs:
        if row["source"] != "vsec":
            continue
        spans = tokenize_with_offsets(row["text"], "keep")
        for slot in row.get("noise_slots") or []:
            if not slot["gold"]:
                continue
            start, end = slot["pos"]
            touched = [i for i, (_, a, b) in enumerate(spans) if a < end and b > start]
            if len(touched) != 1:
                continue
            wrong_core = split_token_edges(spans[touched[0]][0])[1]
            gold_parts = slot["gold"].split()
            if len(gold_parts) != 1 or not wrong_core:
                continue
            gold_core = split_token_edges(gold_parts[0])[1]
            if not gold_core or wrong_core.lower() == gold_core.lower():
                continue
            table[gold_core.lower()][wrong_core.lower()] += 1
    return {key: Counter(value) for key, value in table.items() if value}


def _weighted(rng: random.Random, counter: Counter[str]) -> str:
    picks = list(counter.items())
    total = sum(weight for _, weight in picks)
    roll = rng.random() * total
    for value, weight in picks:
        roll -= weight
        if roll <= 0:
            return value
    return picks[-1][0]


def _choose_ops(n_ops: int, tokens: list[tuple[str, int, int]], table: dict[str, Counter[str]],
                rng: random.Random, op_mix: dict[str, float]) -> dict[int, str]:
    """Chọn (vị trí, loại phép); omit khóa luôn token neo phía trước."""
    replaceable = [
        i for i, _ in enumerate(tokens)
        if (core := split_token_edges(tokens[i][0])[1]) and len(core) >= 2 and core.lower() in table
    ]
    eligible = [i for i, _ in enumerate(tokens) if split_token_edges(tokens[i][0])[1]]
    chosen: dict[int, str] = {}
    used: set[int] = set()
    for _ in range(n_ops):
        roll = rng.random()
        cumulative = 0.0
        op = OP_REPLACE
        for name, weight in op_mix.items():
            cumulative += weight
            if roll < cumulative:
                op = name
                break
        pool = replaceable if op == OP_REPLACE else eligible
        if op == OP_OMIT:
            pool = [i for i in pool if i >= 1 and i - 1 not in used]
        free = [i for i in pool if i not in used]
        if not free and op != OP_REPLACE:
            free = [i for i in replaceable if i not in used]
            op = OP_REPLACE
        if not free:
            break
        index = rng.choice(free)
        chosen[index] = op
        used.add(index)
        if op == OP_OMIT:
            used.add(index - 1)
    return chosen


def corrupt_sentence(base: str, table: dict[str, Counter[str]], rng: random.Random,
                     rate: float = DEFAULT_RATE, op_mix: dict[str, float] | None = None) -> tuple[str, list[dict]] | None:
    """Sinh (text nhiễu, slots) từ một câu sạch; None khi câu không phù hợp.

    Chọn phép nhiễu trước (loại + vị trí), rồi dựng text nhiễu **trái sang
    phải**: offset slot tính trực tiếp trên text xuất nên không lệch khi
    phép trước đổi độ dài. Giữa các token giữ nguyên khoảng trắng gốc.
    """
    op_mix = op_mix or DEFAULT_OP_MIX
    tokens = tokenize_with_offsets(base, "keep")
    if not (MIN_TOKENS <= len(tokens) <= MAX_TOKENS):
        return None
    n_ops = max(1, round(rate * len(tokens)))
    replaceable = [
        i for i, _ in enumerate(tokens)
        if (core := split_token_edges(tokens[i][0])[1]) and len(core) >= 2 and core.lower() in table
    ]
    if not replaceable:
        return None  # câu không có âm tiết tra được bảng — không sinh nhiễu thay thế
    if len([i for i, _ in enumerate(tokens) if split_token_edges(tokens[i][0])[1]]) < n_ops:
        return None
    ops_at = _choose_ops(n_ops, tokens, table, rng, op_mix)

    pieces: list[str] = []
    slots: list[dict] = []
    cursor = 0
    out_len = 0

    def emit(piece: str) -> None:
        nonlocal out_len
        pieces.append(piece)
        out_len += len(piece)

    skip_next = False
    for index, (token, start, end) in enumerate(tokens):
        if skip_next:  # token đã bị bỏ trong phép omit của token trước
            skip_next = False
            cursor = end
            continue
        emit(base[cursor:start])  # khoảng trắng gốc giữa các token
        cursor = start
        op = ops_at.get(index)
        if op == OP_OMIT and index + 1 < len(tokens):
            next_token = tokens[index + 1][0]
            span_start = out_len
            emit(token)
            slots.append({"pos": [span_start, out_len], "type": "spell",
                          "level": "vsec_style", "template": "syllable", "gold": f"{token} {next_token}"})
            skip_next = True
            cursor = end
            continue
        if op == OP_DUPLICATE:
            emit(token)
            span_start = out_len
            emit(" " + token)
            slots.append({"pos": [span_start, out_len], "type": "spell",
                          "level": "vsec_style", "template": "syllable_delete", "gold": ""})
            cursor = end
            continue
        if op == OP_REPLACE:
            prefix, core, suffix = split_token_edges(token)
            wrong = _weighted(rng, table[core.lower()])
            wrong = wrong.capitalize() if core[0].isupper() else wrong
            new_token = prefix + wrong + suffix
            if new_token != token:
                span_start = out_len
                emit(new_token)
                slots.append({"pos": [span_start, out_len], "type": "spell",
                              "level": "vsec_style", "template": "syllable", "gold": token})
                cursor = end
                continue
        emit(token)
        cursor = end
    emit(base[cursor:])

    if not slots:
        return None
    for left, right in zip(slots, slots[1:]):
        if left["pos"][1] > right["pos"][0]:
            raise RuntimeError(f"slot chồng lấn khi sinh nhiễu: {left} {right}")
    text = "".join(pieces)
    if rebuild_clean_text(text, slots) != base:
        raise RuntimeError(f"không dựng lại được câu gốc: {base[:60]!r}")
    return text, slots


def generate(bases: list[dict], table: dict[str, Counter[str]], rng: random.Random,
             rate: float = DEFAULT_RATE) -> list[dict]:
    """Sinh bản ghi pair mới từ các câu sạch nguồn; ghi ``source="vsec_style"``."""
    out: list[dict] = []
    for row in bases:
        result = corrupt_sentence(row["text"], table, rng, rate)
        if result is None:
            continue
        text, slots = result
        has_del = any(s["template"] == "syllable_delete" for s in slots)
        has_rep = any(s["template"] != "syllable_delete" for s in slots)
        template = "syllable_mixed" if has_rep and has_del else ("syllable_delete" if has_del else "syllable")
        out.append({
            "para_id": row["para_id"],
            "source": "vsec_style",
            "template": template,
            "sent_idx": 0,
            "text": text,
            "target": row["text"],
            "noise_slots": slots,
        })
    return out


def wiki_expansion_sentences(path: Path, limit: int) -> list[str]:
    """Câu sạch từ wiki_expansion_train.jsonl (train-only), dài 4–60 âm tiết."""
    sentences: list[str] = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        article = json.loads(line)
        for start, end in split_sentences_with_spans(article["text"]):
            piece = article["text"][start:end].strip()
            if MIN_TOKENS <= len(piece.split()) <= MAX_TOKENS:
                sentences.append(piece)
        if limit and len(sentences) >= limit:
            return sentences[:limit]
    return sentences


def load_eval_texts(spelling_dir: Path) -> set[str]:
    """Văn bản chuẩn hoá khoảng trắng của dev + SELECT — dùng để loại base trùng.

    Chống nhiễu lan sang câu đánh giá: VSEC có câu trùng lặp giữa các bản ghi
    (đo 2026-12-03: target train gốc đã trùng 144 câu dev, 2 câu SELECT), và
    wiki expansion có 28 câu trùng dev. Base trùng bị loại khỏi phần SINH THÊM;
    phần trùng có sẵn trong train gốc nằm ngoài phạm vi module này.
    """
    texts: set[str] = set()
    for name in ("dev", "select"):
        with (spelling_dir / f"{name}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                texts.add(" ".join(row["text"].split()))
                texts.add(" ".join(row["target"].split()))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh nhiễu kiểu VSEC cho train GECToR")
    parser.add_argument("--train-pairs", type=Path, default=Path("data/vi/training/spelling_model/train.jsonl"),
                        help="nguồn bảng nhầm lẫn: CHỈ phần train 60% của VSEC TUNE")
    parser.add_argument("--wiki-expansion", type=Path, default=Path("data/vi/raw/wiki_expansion_train.jsonl"))
    parser.add_argument("--n-wiki", type=int, default=6000, help="số câu Wikipedia train-only lấy làm nền")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--no-exclude-eval", action="store_true",
                        help="tắt lọc base trùng câu dev/SELECT (mặc định là bật)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.rate < 1 or args.n_wiki < 0 or args.seed < 0:
        parser.error("rate phải trong (0,1); n-wiki và seed không âm")

    with args.train_pairs.open(encoding="utf-8") as stream:
        train_pairs = [json.loads(line) for line in stream if line.strip()]
    table = build_confusion_table(train_pairs)
    print(f"[TABLE] {sum(len(v) for v in table.values()):,} cặp nhầm lẫn trên {len(table):,} âm tiết gốc "
          f"(chỉ từ VSEC train — không dev, không SELECT)")

    rng = random.Random(args.seed)
    eval_texts = set() if args.no_exclude_eval else load_eval_texts(args.train_pairs.parent)
    vsec_bases = [
        {"para_id": f"{row['para_id']}_vs", "text": row["target"]}
        for row in train_pairs
        if row["source"] == "vsec" and " ".join(row["target"].split()) not in eval_texts
    ]
    wiki_bases = [
        {"para_id": f"wikiexp_{i:05d}", "text": sentence}
        for i, sentence in enumerate(wiki_expansion_sentences(args.wiki_expansion, args.n_wiki))
        if " ".join(sentence.split()) not in eval_texts
    ]
    print(f"[BASE] {len(vsec_bases):,} câu sạch từ target VSEC train + {len(wiki_bases):,} câu wiki expansion"
          f" (đã loại {len(eval_texts) and 'base trùng dev/SELECT' or '—'})")

    records = generate(vsec_bases, table, rng, args.rate) + generate(wiki_bases, table, rng, args.rate)
    ops = Counter(s["template"] for rec in records for s in rec["noise_slots"])
    n_tokens = sum(len(r["target"].split()) for r in records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats = {
        "seed": args.seed,
        "rate": args.rate,
        "op_mix": DEFAULT_OP_MIX,
        "n_records": len(records),
        "n_slots": sum(len(r["noise_slots"]) for r in records),
        "n_target_tokens": n_tokens,
        "achieved_slot_rate": round(sum(len(r["noise_slots"]) for r in records) / max(n_tokens, 1), 4),
        "ops": dict(ops),
        "table": {"keys": len(table), "pairs": sum(len(v) for v in table.values())},
        "bases": {"vsec_target": len(vsec_bases), "wiki_expansion": len(wiki_bases)},
    }
    (args.output.with_suffix(".stats.json")).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[OUT] {len(records):,} cặp nhiễu → {args.output}")
    print(f"[STATS] {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
