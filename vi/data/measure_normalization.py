"""Đo ảnh hưởng của chuẩn hoá Unicode + vị trí dấu thanh kiểu PhoBERT.

Đề bài Bước 2a: PhoBERT pretrain trên văn bản đã chuẩn hoá Unicode và vị trí dấu
thanh. Trước khi train lại, đo xem chuẩn hoá đổi bao nhiêu % token trên
train/dev/select — nếu gần bằng 0 thì bỏ qua thí nghiệm.

Kiểu chuẩn hoá đo ở đây lấy thẳng từ vocab PhoBERT (``vocab.txt`` trong thư mục
checkpoint, sha256 đã khóa): với mỗi âm tiết có dấu thanh, dạng chuẩn là dạng
**tần suất cao nhất** trong vocab cùng (base bỏ dấu thanh, dấu thanh) — ví dụ
vocab chỉ có ``hoá/khoá/xoá/khoẻ/hoà`` và không hề có ``hóa/khóa/xóa/khỏe``,
nên ``hóa → hoá`` là phép đổi vị trí dấu thanh thật (không phải phỏng đoán theo
quy tắc ngữ pháp). Kèm NFC: vocab không có token nào lệch NFC, nên đo NFC riêng
trên dữ liệu dự án.

Đầu ra: JSON per-split {n_tokens, nfc_changed, tone_changed, pct, top_tokens}
cho cả ``text`` lẫn ``target``, kèm số nhãn đích trong ``tag_vocab.json`` bị đổi
(ảnh hưởng label space khi re-export).

Chạy (từ gốc repo):
    python -X utf8 -m vi.data.measure_normalization \
        --vocab checkpoints/vi/gector_followup/keep_0p5/vocab.txt \
        --output runs/vi/gector_diagnosis/normalization_measure.json
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

TONES = set("\u0300\u0301\u0303\u0309\u0323")


def tone_mark(word: str) -> str | None:
    """Dấu thanh của token khi token có đúng một dấu; nhiều hơn thì None (lỗi dữ liệu, không remap)."""
    found: list[str] = []
    for ch in unicodedata.normalize("NFD", word):
        if ch in TONES:
            if ch in found:
                return None
            found.append(ch)
    return found[0] if found else None


def strip_tone(word: str) -> str:
    """Base bỏ dấu thanh, giữ nguyên mọi dấu khác (mũ, móc), NFC lại."""
    decomposed = unicodedata.normalize("NFD", word)
    kept = [ch for ch in decomposed if ch not in TONES]
    return unicodedata.normalize("NFC", "".join(kept))


def build_style_map(vocab_path: Path) -> tuple[dict[tuple[str, str], str], int]:
    """(base, dấu thanh) → dạng tần suất cao nhất trong vocab PhoBERT.

    Dùng cho mọi token thuần chữ, không phân biệt hoa thường (key là lowercase);
    tần suất lấy từ số đếm cuối dòng ``token count`` của vocab.txt.
    """
    counts: Counter[str] = Counter()
    for line in vocab_path.read_text(encoding="utf-8").splitlines():
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit() and parts[0].isalpha():
            token = unicodedata.normalize("NFC", parts[0])
            counts[token] += int(parts[1])
    best: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for token, count in counts.items():
        mark = tone_mark(token)
        if mark is None:
            continue
        best[(strip_tone(token).lower(), mark)][token.lower()] += count
    return {key: group.most_common(1)[0][0] for key, group in best.items()}, sum(counts.values())


def normalize_token(token: str, style_map: dict[tuple[str, str], str]) -> tuple[str, bool]:
    """Chuẩn hoá một token; trả (token mới, có đổi vị trí dấu thanh hay không).

    Tách đuôi dấu câu ra khỏi phần tra cứu (``hoạch.`` → tra ``hoạch`` rồi gắn
    lại). Key tra theo lowercase; viết hoa đầu token được phục hồi.
    """
    end = len(token)
    while end > 0 and not token[end - 1].isalpha():
        end -= 1
    head, tail = token[:end], token[end:]
    if not head or not head.isalpha():
        return token, False
    nfc = unicodedata.normalize("NFC", head)
    mark = tone_mark(nfc)
    if mark is None:
        return nfc + tail, nfc != head
    canonical = style_map.get((strip_tone(nfc).lower(), mark))
    if canonical is None or canonical == nfc.lower():
        return nfc + tail, False
    result = canonical.capitalize() if head[0].isupper() else canonical
    return result + tail, True


def measure_text(text: str, style_map: dict) -> dict:
    tokens = tone_changed = nfc_changed = 0
    changed: Counter[str] = Counter()
    for token in text.split():
        tokens += 1
        new, tone = normalize_token(token, style_map)
        tone_changed += tone
        nfc_changed += unicodedata.normalize("NFC", token) != token
        if new != token:
            changed[token] += 1
    return {"tokens": tokens, "tone_changed": tone_changed, "nfc_changed": nfc_changed, "changed": changed}


def merge(target: dict, source: dict) -> None:
    for key in ("tokens", "tone_changed", "nfc_changed"):
        target[key] += source[key]
    target["changed"].update(source["changed"])


def pct(part: int, whole: int) -> float:
    return round(100 * part / max(whole, 1), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo % token đổi khi chuẩn hoá kiểu PhoBERT")
    parser.add_argument("--vocab", type=Path, default=Path("checkpoints/vi/gector_followup/keep_0p5/vocab.txt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/vi/training"), help="Directory containing spelling_model/")
    parser.add_argument("--tags-dir", type=Path, default=Path("data/vi/generated/spelling_tags"))
    parser.add_argument("--output", type=Path, default=Path("runs/vi/gector_diagnosis/normalization_measure.json"))
    args = parser.parse_args()

    style_map, vocab_size = build_style_map(args.vocab)
    print(f"[MAP] {(vocab_size):,} token vocab → {len(style_map):,} nhóm (base, dấu thanh)")

    spelling = args.data_dir / "spelling_model"
    report: dict = {
        "run": "measure_normalization",
        "vocab": str(args.vocab),
        "n_style_groups": len(style_map),
        "phobert_examples": {
            "hóa": style_map.get(("hoa", "\u0301")),
            "hòa": style_map.get(("hoa", "\u0300")),
            "xóa": style_map.get(("xoa", "\u0301")),
            "khỏe": style_map.get(("khoe", "\u0309")),
            "với": style_map.get(("voi", "\u0301")),
        },
        "splits": {},
    }
    for name in ("train", "dev", "select"):
        def blank() -> dict:
            return {"tokens": 0, "tone_changed": 0, "nfc_changed": 0, "changed": Counter()}

        by_field: dict[str, dict] = {"text": blank(), "target": blank()}
        by_source: dict[str, dict[str, dict]] = defaultdict(lambda: {"text": blank(), "target": blank()})
        with (spelling / f"{name}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                for field in ("text", "target"):
                    stats = measure_text(row[field], style_map)
                    merge(by_field[field], stats)
                    merge(by_source[row["source"]][field], stats)
        entry = {}
        for field, stats in by_field.items():
            entry[field] = {
                "tokens": stats["tokens"],
                "pct_changed": pct(sum(stats["changed"].values()), stats["tokens"]),
                "pct_nfc_only": pct(stats["nfc_changed"], stats["tokens"]),
                "pct_tone_position": pct(stats["tone_changed"], stats["tokens"]),
                "top_changed": dict(stats["changed"].most_common(15)),
            }
        entry["by_source"] = {
            source: {
                field: {
                    "tokens": stats["tokens"],
                    "pct_changed": pct(sum(stats["changed"].values()), stats["tokens"]),
                    "pct_tone_position": pct(stats["tone_changed"], stats["tokens"]),
                }
                for field, stats in fields.items()
            }
            for source, fields in by_source.items()
        }
        report["splits"][name] = entry
        text_stats = entry["text"]
        print(
            f"[{name}] text: {text_stats['tokens']:,} token, đổi {text_stats['pct_changed']}% "
            f"(NFC {text_stats['pct_nfc_only']}%, vị trí dấu {text_stats['pct_tone_position']}%)"
        )

    targets = json.loads((args.tags_dir / "tag_vocab.json").read_text(encoding="utf-8"))["targets"]
    changed_targets = []
    for token in targets:
        new, tone_changed = normalize_token(token, style_map)
        if new != token:
            changed_targets.append([token, new])
    report["tag_vocab_targets"] = {
        "n_targets": len(targets),
        "n_changed": len(changed_targets),
        "examples": changed_targets[:20],
    }
    print(f"[TAG VOCAB] {len(changed_targets)}/{len(targets)} nhãn đích bị đổi")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}")


if __name__ == "__main__":
    main()
