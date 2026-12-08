"""Chuyển dữ liệu pair (text → target) sang định dạng tag GECToR.

Việc #1 của `spelling_model_architecture.md` mục 10. Đọc
`data/vi/training/spelling_model/{train,dev,select}.jsonl` (đã khóa sha256), tách câu
thành đơn vị tag, word-diff hai vế, rồi gán nhãn theo vị trí:

| Nhãn | Nghĩa |
|---|---|
| ``KEEP`` | giữ nguyên token tại vị trí này |
| ``DELETE`` | xóa token tại vị trí này |
| ``REPLACE_s`` | thay token tại vị trí này bằng ``s`` |
| ``APPEND_s`` | chèn ``s`` vào **sau** token tại vị trí này |

Ba quyết định phải chốt vì doc chưa nói (đo 2026-12-02 trên train):

1. **Dấu câu dính token.** ``text.split()`` để nguyên ``"nhận."`` — đo được 26,4%
   nhãn đích dính dấu câu, tức cùng một âm tiết bị xé thành nhiều lớp.
   ``--punct-mode split`` tách dấu câu thành token riêng (vocab 2.893 → 2.262,
   dựng lại vẫn 0 lỗi); ``keep`` giữ nguyên như doc mục 0.
2. **Một nhãn một vị trí.** Đầu phân loại là softmax trên đúng một nhãn/vị trí,
   nên ``X → [a, b]`` **không** gán được ``REPLACE_a`` + ``APPEND_b`` cùng lúc
   như doc mục 3 viết. Ở đây gán ``REPLACE_a`` và để ``APPEND_b`` cho vòng sau —
   iterative refinement (mục 7) gánh.
3. **Mỗi vòng là một mẫu train.** Câu cần ``k`` vòng sinh ``k`` mẫu: mẫu vòng 2
   có ``tokens`` là trạng thái **đã sửa một phần** của vòng 1. Nếu chỉ xuất vòng
   1 thì model không bao giờ thấy trạng thái trung gian mà chính nó tạo ra lúc
   suy luận, và 2.427 nhãn APPEND/REPLACE của các vòng sau biến mất khỏi train.

Bất biến bắt buộc: nối các vòng của cùng một câu (theo ``round``) và áp nhãn
từng vòng phải dựng lại đúng ``target`` trong ``MAX_ROUNDS`` vòng. Mọi file
output là file mới; ``write_outputs`` từ chối ghi đè lên thư mục dữ liệu gốc.

Chạy: ``PYTHONUTF8=1 py -m vi.data.gector_tags`` (từ gốc repo).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

KEEP = "KEEP"
DELETE = "DELETE"
REPLACE_PREFIX = "REPLACE_"
APPEND_PREFIX = "APPEND_"
MAX_ROUNDS = 5

# Ký tự coi là dấu câu khi tách (không gồm chữ số, không gồm dấu thanh tiếng Việt)
PUNCT_CHARS = set(",.;:!?()[]{}\"“”'’…-/–—%&*+=<>|~^")

SOURCE_FILES = ("train", "dev", "select")


# ---------------------------------------------------------------- tách token
def tokenize_with_offsets(text: str, punct_mode: str = "keep") -> list[tuple[str, int, int]]:
    """Tách câu kèm offset ký tự ``(token, start, end)`` — dùng để chiếu slot VSEC."""
    if punct_mode == "keep":
        return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if punct_mode != "split":
        raise ValueError(f"punct_mode không hợp lệ: {punct_mode!r}")
    out: list[tuple[str, int, int]] = []
    start: int | None = None
    buffer = ""
    for i, ch in enumerate(text):
        if ch in PUNCT_CHARS:
            if buffer:
                out.append((buffer, start, i))  # type: ignore[arg-type]
                buffer, start = "", None
            out.append((ch, i, i + 1))
        elif ch.isspace():
            if buffer:
                out.append((buffer, start, i))  # type: ignore[arg-type]
                buffer, start = "", None
        else:
            if start is None:
                start = i
            buffer += ch
    if buffer:
        out.append((buffer, start, len(text)))  # type: ignore[arg-type]
    return out


def tokenize(text: str, punct_mode: str = "keep") -> list[str]:
    """Tách câu thành đơn vị tag. ``keep`` = whitespace, ``split`` = dấu câu riêng."""
    return [token for token, _, _ in tokenize_with_offsets(text, punct_mode)]


# ---------------------------------------------------------------- gán nhãn
def label_round1(src: list[str], dst: list[str]) -> tuple[list[str], int]:
    """Nhãn cho **một** vòng sửa và ước tính số vòng theo diff hiện tại.

    Quy ước theo opcode của word-diff:

    - ``ns → nd``, ``m = min(ns, nd)``: ``REPLACE_dst[k]`` tại ``i1 + k``;
      phần dư bên nguồn thành ``DELETE``; phần dư bên đích chờ vòng sau.
    - chèn thuần (``ns == 0``): ``APPEND_dst[0]`` tại ``i1 - 1`` (chèn sau token
      trước đó). Chèn ở vị trí 0 cần ``PREPEND`` — không có trong thiết kế label,
      đo trên train là 0 ca nên raise để lộ nếu dữ liệu đổi.
    """
    if not src:
        raise ValueError("câu nguồn rỗng: không có vị trí nào để gán nhãn")
    sm = SequenceMatcher(a=src, b=dst, autojunk=False)
    labels = [KEEP] * len(src)
    rounds = 1
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ns, nd = i2 - i1, j2 - j1
        m = min(ns, nd)
        for k in range(m):
            labels[i1 + k] = REPLACE_PREFIX + dst[j1 + k]
        for k in range(m, ns):
            labels[i1 + k] = DELETE
        extra = nd - m
        if extra and m == 0:
            # chèn thuần: vòng này đã chèn được token đầu
            pos = i1 - 1
            if pos < 0:
                raise ValueError("chèn ở đầu câu cần PREPEND — ngoài thiết kế label")
            labels[pos] = APPEND_PREFIX + dst[j1]
            extra -= 1
        if m and nd > ns:
            op_rounds = 1 + (nd - ns)   # REPLACE chiếm vòng 1, mỗi APPEND thêm 1 vòng
        elif extra > 0:
            op_rounds = 1 + extra
        else:
            op_rounds = 1
        rounds = max(rounds, op_rounds)
    return labels, rounds


def apply_labels(tokens: list[str], labels: list[str]) -> list[str]:
    """Áp một vòng nhãn: trả về chuỗi token sau khi sửa."""
    if len(tokens) != len(labels):
        raise ValueError(f"lệch độ dài: {len(tokens)} token vs {len(labels)} nhãn")
    out: list[str] = []
    for token, label in zip(tokens, labels):
        if label == DELETE:
            continue
        if label == KEEP:
            out.append(token)
        elif label.startswith(REPLACE_PREFIX):
            out.append(label[len(REPLACE_PREFIX):])
        elif label.startswith(APPEND_PREFIX):
            out.append(token)
            out.append(label[len(APPEND_PREFIX):])
        else:
            raise ValueError(f"nhãn lạ: {label!r}")
    return out


def refine(src: list[str], dst: list[str]) -> tuple[list[list[str]], bool, int]:
    """Sinh các vòng nhãn bằng iterative refinement; trả về (vòng nhãn, hội tụ, số vòng).

    Đây chính là bất biến của doc mục 2 ("áp chuỗi phép sửa → dựng lại == target"),
    phát biểu cho tagger một-nhãn-một-vị-trí: áp từng vòng rồi diff lại.
    """
    current = list(src)
    rounds: list[list[str]] = []
    for _ in range(MAX_ROUNDS):
        labels, _ = label_round1(current, dst)
        rounds.append(labels)
        current = apply_labels(current, labels)
        if current == dst:
            return rounds, True, len(rounds)
    return rounds, current == dst, len(rounds)


# ---------------------------------------------------------------- build
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def convert_records(records: list[dict], punct_mode: str) -> tuple[list[dict], set[str]]:
    """Pair → **danh sách mẫu, mỗi vòng một mẫu** + vocab đích gom trên mọi vòng.

    Mẫu vòng ``k`` có ``tokens`` là trạng thái đầu vào của vòng đó (vòng 0 = câu
    gốc) và ``labels`` của chính vòng đó, nên áp ``labels`` lên ``tokens`` ra
    đúng ``tokens`` của mẫu vòng ``k+1``. Câu không hội tụ vẫn giữ đủ mẫu nhưng
    mang ``converged = False``.
    """
    out: list[dict] = []
    targets: set[str] = set()
    for rec in records:
        src = tokenize(rec["text"], punct_mode)
        dst = tokenize(rec["target"], punct_mode)
        rounds, converged, n_rounds = refine(src, dst)
        for round_labels in rounds:
            for label in round_labels:
                if label.startswith(REPLACE_PREFIX):
                    targets.add(label[len(REPLACE_PREFIX):])
                elif label.startswith(APPEND_PREFIX):
                    targets.add(label[len(APPEND_PREFIX):])
        state = list(src)
        sent_idx = rec.get("sent_idx", 0)
        for k, labels in enumerate(rounds):
            out.append(
                {
                    # một paragraph có nhiều câu → khoá phải kèm sent_idx, nếu không sample_id trùng
                    "sample_id": f"{rec['para_id']}#{sent_idx}|r{k}",
                    "para_id": rec["para_id"],
                    "source": rec["source"],
                    "template": rec.get("template"),
                    "sent_idx": sent_idx,
                    "round": k,
                    "n_rounds": n_rounds,
                    "tokens": list(state),
                    "labels": labels,
                    "n_ops": sum(1 for lab in labels if lab != KEEP),
                    "is_final": k == n_rounds - 1 and converged,
                    "converged": converged,
                }
            )
            state = apply_labels(state, labels)
    return out, targets


def _coverage(samples: list[dict], vocab: set[str]) -> dict[str, float]:
    """Độ phủ vocab đích — đếm **mọi thao tác gold trên mọi vòng**.

    Đây là **trần điểm** của model (doc mục 0): âm tiết đích ngoài vocab thì đầu
    phân loại không có nhãn nào sinh ra được. Token ``KEEP`` chỉ đếm ở vòng 0
    (các vòng sau lặp lại chúng), còn ``REPLACE``/``APPEND`` đếm đủ mọi vòng —
    nếu chỉ đếm vòng 1 thì các nhãn sinh ở vòng 2+ bị bỏ khỏi mẫu số và độ phủ
    bị báo cao hơn thực tế.
    """
    keep_hit = keep_tot = edit_hit = edit_tot = 0
    for rec in samples:
        for token, label in zip(rec["tokens"], rec["labels"]):
            if label == KEEP:
                if rec["round"] != 0:
                    continue
                keep_tot += 1
                keep_hit += token in vocab
                continue
            if label == DELETE:
                continue
            target = label[len(REPLACE_PREFIX):] if label.startswith(REPLACE_PREFIX) else label[len(APPEND_PREFIX):]
            edit_tot += 1
            edit_hit += target in vocab
    return {
        "keep_round0": round(100 * keep_hit / max(keep_tot, 1), 2),
        "edited_all_rounds": round(100 * edit_hit / max(edit_tot, 1), 2),
        "n_keep_round0": keep_tot,
        "n_edited": edit_tot,
    }


def _vsec_slot_check(records: list[dict], punct_mode: str) -> dict[str, int]:
    """Chiếu ``noise_slots`` (offset ký tự) lên vị trí token, so với vị trí diff đụng.

    So **vị trí nguồn** chứ không so tập token đích, vì phép xóa không để lại
    token đích nào để đối chiếu: ``a a → a`` mà gold xóa token đầu còn diff xóa
    token sau thì tập token bằng nhau nhưng vị trí sai. Ca token lặp làm căn
    chỉnh mơ hồ — đếm riêng ``ambiguous`` thay vì tính là lỗi.
    """
    ambiguous_examples: list[dict] = []
    outside_examples: list[dict] = []
    n_slots = n_subset = n_outside = n_ambiguous = n_gold_untouched = 0
    for raw in records:
        slots = raw.get("noise_slots")
        if not slots:
            continue
        n_slots += 1
        toks = tokenize_with_offsets(raw["text"], punct_mode)
        src = [t for t, _, _ in toks]
        dst = tokenize(raw["target"], punct_mode)
        slot_pos: set[int] = set()
        for slot in slots:
            start, end = slot["pos"]
            slot_pos.update(i for i, (_, a, b) in enumerate(toks) if a < end and b > start)
        diff_pos: set[int] = set()
        for tag, i1, i2, _j1, _j2 in SequenceMatcher(a=src, b=dst, autojunk=False).get_opcodes():
            if tag != "equal":
                diff_pos.update(range(i1, i2))
        outside = diff_pos - slot_pos
        if not outside:
            n_subset += 1
        elif Counter(src[i] for i in diff_pos) == Counter(src[i] for i in slot_pos):
            n_ambiguous += 1
            if len(ambiguous_examples) < 5:
                ambiguous_examples.append(
                    {"para_id": raw["para_id"], "diff_pos": sorted(diff_pos), "slot_pos": sorted(slot_pos)}
                )
        else:
            n_outside += 1
            if len(outside_examples) < 5:
                outside_examples.append(
                    {
                        "para_id": raw["para_id"],
                        "diff_pos": sorted(diff_pos),
                        "slot_pos": sorted(slot_pos),
                        "token_ngoài": [src[i] for i in sorted(outside)],
                    }
                )
        if slot_pos - diff_pos:
            n_gold_untouched += 1
    return {
        "n_slots": n_slots,
        "subset": n_subset,
        "outside": n_outside,
        "ambiguous": n_ambiguous,
        "gold_untouched": n_gold_untouched,
        "examples": outside_examples,
        "ambiguous_examples": ambiguous_examples,
    }


def build(
    data_dir: Path = Path("data/vi/training"),
    punct_mode: str = "keep",
) -> dict:
    """Chạy converter cho cả 3 split; trả về thống kê (không ghi file)."""
    spelling_dir = data_dir / "spelling_model"
    records = {name: _read_jsonl(spelling_dir / f"{name}.jsonl") for name in SOURCE_FILES}
    samples: dict[str, list[dict]] = {}
    vocab: set[str] = set()
    for name in SOURCE_FILES:
        samples[name], targets = convert_records(records[name], punct_mode)
        if name == "train":
            # vocab đích build từ train là quyết định của doc mục 3/13 (output vocab đóng)
            vocab = targets
    label_counts: dict[str, Counter] = {}
    for name in SOURCE_FILES:
        counter: Counter = Counter()
        for rec in samples[name]:
            for label in rec["labels"]:
                counter[label.split("_", 1)[0]] += 1
        label_counts[name] = counter
    # câu = (para_id, sent_idx): một paragraph chứa nhiều câu nên chỉ para_id là chưa đủ
    per_sentence: dict[tuple[str, int], int] = {}
    for rec in samples["train"]:
        per_sentence.setdefault((rec["para_id"], rec["sent_idx"]), rec["n_rounds"])
    rounds = Counter(per_sentence.values())
    not_converged = sorted({f"{r['para_id']}#{r['sent_idx']}" for r in samples["train"] if not r["converged"]})
    return {
        "punct_mode": punct_mode,
        "spelling_dir": spelling_dir,
        "records": records,
        "samples": samples,
        "n_sentences": {name: len(records[name]) for name in SOURCE_FILES},
        "vocab": vocab,
        "label_counts": label_counts,
        "rounds": rounds,
        "not_converged": not_converged,
        "coverage": {name: _coverage(samples[name], vocab) for name in SOURCE_FILES},
        "vsec_check": _vsec_slot_check(records["train"], punct_mode),
    }


def _guard_out_dir(out_dir: Path, spelling_dir: Path) -> None:
    """Từ chối ghi vào thư mục dữ liệu gốc (sẽ xóa mất train/dev/select đã khóa)."""
    resolved = out_dir.resolve()
    source = spelling_dir.resolve()
    if resolved == source:
        raise SystemExit(
            f"từ chối ghi: --out-dir {out_dir} chính là thư mục dữ liệu gốc ({spelling_dir})"
        )
    for name in SOURCE_FILES:
        if (resolved / f"{name}.jsonl") == (source / f"{name}.jsonl"):
            raise SystemExit(f"từ chối ghi: {resolved / (name + '.jsonl')} là file dữ liệu gốc")


def write_outputs(stats: dict, out_dir: Path) -> None:
    """Ghi tag jsonl, vocab json và coverage_report.md."""
    _guard_out_dir(out_dir, stats["spelling_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        _write_jsonl(out_dir / f"{name}.jsonl", stats["samples"][name])
    vocab_path = out_dir / "tag_vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "punct_mode": stats["punct_mode"],
                "n_targets": len(stats["vocab"]),
                "targets": sorted(stats["vocab"]),
                "labels": [KEEP, DELETE]
                + sorted(REPLACE_PREFIX + t for t in stats["vocab"])
                + sorted(APPEND_PREFIX + t for t in stats["vocab"]),
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    (out_dir / "coverage_report.md").write_text(_render_report(stats), encoding="utf-8")


def _render_report(stats: dict) -> str:
    vocab = stats["vocab"]
    lines = [
        "# Converter GECToR — báo cáo nhãn & độ phủ",
        "",
        f"Sinh bởi `vi/data/gector_tags.py`, punct_mode = **{stats['punct_mode']}**.",
        "",
        f"- Vocab đích: **{len(vocab)}** → label space **{2 + 2 * len(vocab)}** (KEEP + DELETE + 2×vocab)",
        f"- Nhãn *dính dấu câu*: {sum(1 for t in vocab if any(ch in PUNCT_CHARS for ch in t))}",
        "",
        "Mỗi câu cần `k` vòng sinh `k` mẫu. Mẫu vòng sau có `tokens` là trạng thái đã",
        "sửa một phần. Ghép các vòng theo `(para_id, sent_idx)`. Mẫu `is_final` đánh",
        "dấu vòng gold cuối của câu hội tụ. Khi chấm model, chạy từ câu gốc và so",
        "dự đoán cuối với gold. Trainer lấy các mẫu `converged=true` của train.",
        "",
        "## Số mẫu / số câu",
        "",
        "| split | câu | mẫu | KEEP | DELETE | REPLACE | APPEND |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in SOURCE_FILES:
        c = stats["label_counts"][name]
        lines.append(
            f"| {name} | {stats['n_sentences'][name]:,} | {len(stats['samples'][name]):,} "
            f"| {c['KEEP']:,} | {c['DELETE']:,} | {c['REPLACE']:,} | {c['APPEND']:,} |"
        )
    lines += [
        "",
        "## Vòng lặp cần để dựng lại target (train)",
        "",
        "| số vòng | số câu |",
        "|---|---|",
    ]
    for n, count in sorted(stats["rounds"].items()):
        lines.append(f"| {n} | {count:,} |")
    lines += [
        "",
        f"- Câu **không hội tụ** trong {MAX_ROUNDS} vòng: {len(stats['not_converged'])}"
        + (f" ({', '.join(stats['not_converged'][:5])})" if stats["not_converged"] else ""),
        "",
        "## Độ phủ vocab đích",
        "",
        "| split | token phải sinh (mọi vòng) | token giữ nguyên (vòng 0) | #phải sinh | #giữ |",
        "|---|---|---|---|---|",
    ]
    for name in SOURCE_FILES:
        cov = stats["coverage"][name]
        lines.append(
            f"| {name} | {cov['edited_all_rounds']:.2f}% | {cov['keep_round0']:.2f}% "
            f"| {cov['n_edited']:,} | {cov['n_keep_round0']:,} |"
        )
    check = stats["vsec_check"]
    lines += [
        "",
        "## Đối chiếu vị trí REPLACE và DELETE với `noise_slots` VSEC",
        "",
        f"- câu VSEC có slot: **{check['n_slots']:,}**",
        f"- diff nằm trong span gold: **{check['subset']:,}**",
        f"- diff ra ngoài span gold (câu cần rà soát): **{check['outside']:,}**",
        f"- căn chỉnh mơ hồ (token lặp, không kết luận được vị trí): {check['ambiguous']:,}",
        f"- slot gold phủ vị trí diff không đụng: {check['gold_untouched']:,}",
        "",
    ]
    if check["examples"]:
        lines.append("Ví dụ diff ra ngoài gold:")
        lines.append("")
        for ex in check["examples"]:
            lines.append(
                f"- `{ex['para_id']}` diff_pos={ex['diff_pos']} slot_pos={ex['slot_pos']} "
                f"token_ngoài={ex['token_ngoài']}"
            )
        lines.append("")
    if check["ambiguous_examples"]:
        lines.append("Ví dụ căn chỉnh mơ hồ (cùng tập token, khác vị trí):")
        lines.append("")
        for ex in check["ambiguous_examples"]:
            lines.append(f"- `{ex['para_id']}` diff_pos={ex['diff_pos']} slot_pos={ex['slot_pos']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Converter pair → tag GECToR")
    parser.add_argument("--punct-mode", choices=("keep", "split"), default="keep")
    parser.add_argument("--data-dir", default="data/vi/training", help="Directory containing spelling_model/")
    parser.add_argument("--out-dir", default="data/vi/generated/spelling_tags")
    args = parser.parse_args()

    stats = build(Path(args.data_dir), args.punct_mode)
    write_outputs(stats, Path(args.out_dir))
    print(
        f"[{stats['punct_mode']}] vocab={len(stats['vocab'])} "
        f"label_space={2 + 2 * len(stats['vocab'])} "
        f"mẫu={len(stats['samples']['train']):,} "
        f"không hội tụ={len(stats['not_converged'])} → {args.out_dir}"
    )
    for name in SOURCE_FILES:
        cov = stats["coverage"][name]
        print(
            f"  {name:6s} {stats['n_sentences'][name]:6,} câu → {len(stats['samples'][name]):6,} mẫu"
            f" | phủ(đích, mọi vòng) {cov['edited_all_rounds']:.2f}%"
        )
    print("  VSEC slot:", {k: v for k, v in stats["vsec_check"].items() if not k.endswith("examples")})


if __name__ == "__main__":
    main()
