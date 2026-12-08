"""Đo độ phủ nguồn ứng viên quy tắc trên các slot bỏ sót SELECT — không chạy model.

Phân tích tĩnh phục vụ `docs/vi/fill_fix_candidates.md`: với từng slot FN trong
``select_error_analysis.json``, kiểm tra gold sinh được từ nguồn ứng viên tầng 2
nào mà **không cần MLM sinh tự do**:

- ``copy``: giữ nguyên ký tự hoặc chỉ đổi hoa/thường;
- ``same_skeleton``: cùng khung chữ, chỉ khác thanh/dấu phụ (permutation dấu);
- ``conf_pair``: cặp nhầm lẫn — bảng 1.855 cặp từ VSEC train hoặc cặp phụ âm
  chuẩn (ch/tr, s/x, d/gi/r, c/k/q, n/l, nh/ng, t/c, b/p);
- ``edit1``: khoảng cách Levenshtein ≤ 1 sau bỏ hoa/thường;
- ``merge_split``: tách từ dính hoặc ghép (`nh iên ↔ nhiên`);
- ``teencode``: từ điển ViLexNorm train;
- ``variant_in_vocab``: gold chỉ lệch hoa/thường hoặc dấu câu dính so với token
  đã có trong từ điển nhãn (tách dấu câu + chuẩn hóa hoa/thường là đủ).

Mục tiêu: định lượng nhóm A (gold ngoài từ điển nhãn) còn lại bao nhiêu phần
trăm **phải** dùng đầu sinh tự do, và xác nhận nhóm B/C/D nút thắt là trigger
phát hiện và xếp hạng chứ không phải khả năng biểu diễn.

Chạy (từ gốc repo, CPU):
    python -X utf8 -m vi.evaluation.fn_source_coverage \
        --output runs/vi/gector_diagnosis/fn_source_coverage.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from vi.data.vsec_style_noise import build_confusion_table, split_token_edges

STANDARD_CONF = [
    ("ch", "tr"), ("tr", "ch"), ("s", "x"), ("x", "s"), ("d", "gi"), ("gi", "d"),
    ("r", "d"), ("d", "r"), ("gi", "r"), ("r", "gi"), ("c", "k"), ("k", "c"),
    ("q", "c"), ("c", "q"), ("n", "l"), ("l", "n"), ("nh", "ng"), ("ng", "nh"),
    ("t", "c"), ("b", "p"),
]
RULE_SOURCES = {"copy", "variant_in_vocab", "same_skeleton", "conf_pair",
                "edit1", "merge_split", "teencode"}
# gold core đã có trong từ điển nhãn (đúng hoặc khác hoa/thường): sửa được bằng
# thẻ + tách dấu câu khỏi token nhãn, không cần sinh tự do
VOCAB_SOURCES = {"in_vocab", "multi_in_vocab"}
FREE_SOURCES = {"other", "multi_other"}


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def strip_tone(text: str) -> str:
    """Khung chữ: bỏ thanh + dấu phụ, bỏ hoa/thường."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    flat = unicodedata.normalize("NFC", kept)
    return flat.translate(str.maketrans("ăâêơưđĐÂÊƠƯĂ", "aaeoudDAEOUA")).lower()


def levenshtein(a: str, b: str, cap: int = 1) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def core(token: str) -> str:
    return split_token_edges(token)[1]


class CandidateSources:
    def __init__(self, tag_vocab: dict, confusion_table: dict[str, Counter],
                 teencode: dict[str, set[str]]) -> None:
        self.targets = set(tag_vocab["targets"])
        self.targets_lower = {t.lower() for t in self.targets}
        self.reverse_confusion: dict[str, set[str]] = defaultdict(set)
        for correct, wrongs in confusion_table.items():
            for wrong in wrongs:
                self.reverse_confusion[wrong].add(correct)
        self.teencode = teencode

    def conf_hit(self, wrong: str, correct: str) -> bool:
        for head_a, head_b in STANDARD_CONF:
            if (wrong.startswith(head_a) and correct.startswith(head_b)
                    and strip_tone(wrong[len(head_a):]) == strip_tone(correct[len(head_b):])):
                return True
        return correct in self.reverse_confusion.get(wrong, ())

    def classify(self, source_tokens: list[str], gold: list[str]) -> str:
        if gold == [] or all(not token.strip() for token in gold):
            return "delete"
        src_cores = [core(token) for token in source_tokens]
        if len(gold) == 1:
            src, target = src_cores[0], core(gold[0])
            if src.lower() == target.lower():
                return "copy"
            if target in self.targets:
                return "in_vocab"
            if target.lower() in self.targets_lower:
                return "variant_in_vocab"
            if strip_tone(src) == strip_tone(target):
                return "same_skeleton"
            if self.conf_hit(src.lower(), target.lower()):
                return "conf_pair"
            if levenshtein(src.lower(), target.lower()) <= 1:
                return "edit1"
            if len(source_tokens) == 1 and "".join(src_cores).lower() == target.lower():
                return "merge_split"
            if target.lower() in self.teencode.get(src.lower(), ()):
                return "teencode"
            return "other"
        joined = "".join(core(token) for token in gold)
        if len(source_tokens) == 1 and joined.lower() == src_cores[0].lower():
            return "merge_split"
        if all(core(token).lower() in self.targets_lower for token in gold):
            return "multi_in_vocab"
        return "multi_other"


def load_teencode(path: Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        for row in reader:
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                mapping[row[0].strip().lower()].add(row[1].strip().lower())
    return dict(mapping)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo độ phủ nguồn ứng viên quy tắc trên slot FN")
    parser.add_argument("--analysis", type=Path,
                        default=Path("runs/vi/gector_select_diagnosis/select_error_analysis.json"))
    parser.add_argument("--tag-vocab", type=Path,
                        default=Path("data/vi/generated/spelling_tags/tag_vocab.json"))
    parser.add_argument("--spelling-train", type=Path,
                        default=Path("data/vi/training/spelling_model/train.jsonl"))
    parser.add_argument("--vilexnorm-train", type=Path,
                        default=Path("data/vi/raw/vilexnorm/train.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    tag_vocab = json.loads(args.tag_vocab.read_text(encoding="utf-8"))
    train_pairs = [json.loads(line) for line in
                   args.spelling_train.open(encoding="utf-8") if line.strip()]
    confusion_table = build_confusion_table(train_pairs)
    sources = CandidateSources(tag_vocab, confusion_table, load_teencode(args.vilexnorm_train))

    missed = analysis["missed_slots"]
    per_category: dict[str, Counter] = defaultdict(Counter)
    tier_counts: Counter = Counter()
    per_category_tier: dict[str, Counter] = defaultdict(Counter)
    uncovered_examples: list[dict] = []
    for slot in missed:
        labels = [sources.classify(slot["source"], alt) for alt in slot["gold"]]
        if any(label in RULE_SOURCES for label in labels):
            tier = "rule_generates_gold"
        elif any(label in VOCAB_SOURCES for label in labels):
            tier = "gold_in_vocab"
        elif all(label in FREE_SOURCES for label in labels):
            tier = "needs_free_generation"
        else:
            tier = "already_representable"  # delete / in_vocab trúng thẻ hiện có
        per_category[slot["category"]][tier + ":" + (labels[0] if labels else "none")] += 1
        per_category_tier[slot["category"]][tier] += 1
        tier_counts[tier] += 1
        if tier == "needs_free_generation":
            uncovered_examples.append({
                "source": slot["source"], "gold": slot["gold"],
                "category": slot["category"], "labels": labels,
            })

    n_missed = len(missed)
    group_a = sum(per_category_tier["not_representable"].values())
    report = {
        "run": "fn_source_coverage",
        "inputs": {
            "analysis_sha256": sha256_of(args.analysis),
            "tag_vocab_sha256": sha256_of(args.tag_vocab),
            "spelling_train_sha256": sha256_of(args.spelling_train),
            "vilexnorm_train_sha256": sha256_of(args.vilexnorm_train),
            "confusion_pairs": sum(len(v) for v in confusion_table.values()),
            "tag_vocab_targets": len(tag_vocab["targets"]),
        },
        "n_fn_slots": n_missed,
        "tiers": dict(tier_counts),
        "per_category_tier": {
            category: {"n": sum(counts.values()), "tiers": dict(counts)}
            for category, counts in sorted(per_category_tier.items())
        },
        "per_category_label": {
            category: dict(counts) for category, counts in sorted(per_category.items())
        },
        "group_a": {
            "n": group_a,
            "rule_generates_gold": per_category_tier["not_representable"]["rule_generates_gold"],
            "gold_in_vocab_needs_reattach": per_category_tier["not_representable"]["gold_in_vocab"],
            "needs_free_generation": per_category_tier["not_representable"]["needs_free_generation"],
        },
        "needs_free_generation": len(uncovered_examples),
        "needs_free_examples": uncovered_examples[:20],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    print(f"[REPORT] {args.output}")
    group_a_report = report["group_a"]
    print(f"[A] nhóm không biểu diễn được ({group_a}): quy tắc "
          f"{group_a_report['rule_generates_gold']}, thẻ+tách dấu câu "
          f"{group_a_report['gold_in_vocab_needs_reattach']}, cần sinh tự do "
          f"{group_a_report['needs_free_generation']}")
    print(f"[ALL] cần sinh tự do: {len(uncovered_examples)}/{n_missed} slot FN")


if __name__ == "__main__":
    main()
