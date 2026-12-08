"""Chẩn đoán slot gold bị bỏ sót trên VSEC SELECT — không train lại.

Đề bài Bước 1: recall cuối trên SELECT là 28,9% với checkpoint và ngưỡng đã khóa
trong ``selection_lock.json``. Script phân mỗi slot gold bị bỏ sót vào bốn nhóm:

  A · **không biểu diễn được bằng từ điển thẻ** — gold token ngoài vocab đích,
      cần hơn ``MAX_ROUNDS`` vòng, hoặc yêu cầu PREPEND (ngoài thiết kế nhãn).
      Nhánh ``A_identity_gold``: mọi tham chiếu gold trùng đúng văn bản nguồn —
      slot không bao giờ khớp (lỗi chú thích), đếm riêng.
  B · **không phát hiện** — p_detect < tau_d tại mọi vị trí thẻ yêu cầu (vòng 0).
  C · **phát hiện nhưng chọn sai thẻ** — gold không phải option top-1 non-KEEP;
      tách ``C_in_top5`` (gold nằm trong top-5 non-KEEP) và ``C_beyond_top5``.
  D · **có trong top-k nhưng bị ngưỡng loại** — gold chính là option top-1
      non-KEEP, p_detect đạt, nhưng p_tag < tau_t nên bị cổng thẻ chặn.

  ``X_beyond_window``: vị trí thẻ ngoài cửa sổ 128 subword — không được chấm.
  ``E_other``: gold top-1 + đủ ngưỡng (đã áp vòng 0) mà câu cuối vẫn sót —
  thường là slot đa vòng/thành phần còn thiếu hoặc xung đột căn chỉnh DP.

Kèm hai phép đo đã hẹn:
  - recall **và F1** riêng cho cặp sai→đúng đã gặp / chưa gặp trong train
    (``seen_pairs`` đúng hợp đồng FINAL của ``gector_experiment``);
  - trần recall nếu nhận top-1 / top-5 non-KEEP vào pool ứng viên — số đầu vào
    cho tầng chọn của Bước 3.

Phép chấm tổng (``scorer_contract``) dùng đúng ``VsecScorer`` của lượt khóa.
Khung ``edit_frame`` là khung chẩn đoán: gán FP theo từng phép sửa của model
(cặp nguồn→dự đoán) để tính P/R/F1 theo seen/unseen — mẫu số FP của khung này
không trùng tuyệt đối FP của DP scorer, ghi rõ trong báo cáo.

Chạy (từ gốc repo):
    python -X utf8 -m vi.evaluation.missed_slot_diagnosis \
        --checkpoint-dir checkpoints/vi/gector_followup/keep_0p5 \
        --output runs/vi/gector_diagnosis/keep_0p5_select.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from vi.data.gector_tags import (
    APPEND_PREFIX,
    KEEP,
    MAX_ROUNDS,
    REPLACE_PREFIX,
    refine,
    tokenize,
    tokenize_with_offsets,
)
from vi.evaluation.calibrate_gector import Thresholds, load_tagger, read_jsonl
from vi.evaluation.gector_experiment import seen_pairs
from vi.evaluation.slot_metrics import VsecScorer, _match_vsec_edits, token_edits

SELECT_SHA256 = "246d0116baa42c82a65b2e691dd2ad37a42ac25d7491a2d8bc2f5bf4d1fb6920"
LOCKED = Thresholds("non_keep", 0.2, 0.1, False)
GROUPS = (
    "A_not_representable", "A_identity_gold", "X_beyond_window",
    "B_not_detected", "C_wrong_tag", "D_threshold_filtered", "E_other",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def slot_info(record: dict, punct_mode: str) -> list[dict]:
    """Chiếu ``noise_slots`` (offset ký tự) sang vị trí token — cùng phép chiếu của VsecScorer."""
    text = record["text"]
    spans = tokenize_with_offsets(text, punct_mode)
    out = []
    for slot in record["noise_slots"]:
        start, end = slot["pos"]
        touched = [i for i, (_, a, b) in enumerate(spans) if a < end and b > start]
        if not touched:
            raise ValueError(f"slot không chạm token nào trong {record['para_id']}: {slot['pos']}")
        left, right = touched[0], touched[-1] + 1
        prefix = text[spans[left][1]:start]
        suffix = text[end:spans[right - 1][2]]
        alternatives = [slot["gold"], *(slot.get("gold_alts") or [])]
        refs = {tuple(tokenize(prefix + ref + suffix, punct_mode)) for ref in alternatives}
        primary = tuple(tokenize(prefix + slot["gold"] + suffix, punct_mode))
        out.append({
            "left": left, "right": right, "refs": refs, "primary": primary,
            "raw_gold": slot["gold"], "pos": slot["pos"],
        })
    return out


def ref_path(source: tuple[str, ...], left: int, right: int, ref: tuple[str, ...], targets: set[str]) -> dict:
    """Đường tag tối thiểu cho MỘT tham chiếu gold; ``ok=False`` kèm lý do nhóm A."""
    if ref == tuple(source[left:right]):
        return {"ok": True, "reason": "identity", "required0": [], "n_rounds": 0}
    gold_sent = list(source[:left]) + list(ref) + list(source[right:])
    try:
        rounds, converged, n_rounds = refine(list(source), gold_sent)
    except ValueError as exc:
        return {"ok": False, "reason": f"converter_error:{exc}", "required0": [], "n_rounds": 0}
    if not converged:
        return {"ok": False, "reason": "needs_more_than_5_rounds", "required0": [], "n_rounds": n_rounds}
    missing = set()
    for labels in rounds:
        for label in labels:
            if label.startswith(REPLACE_PREFIX) and label[len(REPLACE_PREFIX):] not in targets:
                missing.add(label[len(REPLACE_PREFIX):])
            elif label.startswith(APPEND_PREFIX) and label[len(APPEND_PREFIX):] not in targets:
                missing.add(label[len(APPEND_PREFIX):])
    if missing:
        return {"ok": False, "reason": "gold_token_not_in_vocab", "missing": sorted(missing), "required0": []}
    required0 = [(i, label) for i, label in enumerate(rounds[0]) if label != KEEP]
    return {"ok": True, "reason": "ok", "required0": required0, "n_rounds": n_rounds}


def classify_slot(source, info, scores, thresholds: Thresholds, targets: set[str]) -> tuple[str, dict]:
    """Trả (nhóm, chi tiết) cho MỘT slot dựa trên điểm vòng 0 và đường tag gold."""
    left, right, refs, primary = info["left"], info["right"], info["refs"], info["primary"]
    span = tuple(source[left:right])
    real_refs = sorted(ref for ref in refs if ref != span)
    if not real_refs:
        return "A_identity_gold", {"reason": "all_refs_identity", "span": list(span)}
    paths = [ref_path(source, left, right, ref, targets) for ref in real_refs]
    ok_paths = [p for p in paths if p["ok"] and p["reason"] != "identity"]
    if not ok_paths:
        reasons = Counter(p["reason"] for p in paths)
        missing = sorted({t for p in paths for t in p.get("missing", [])})
        return "A_not_representable", {
            "reason": reasons.most_common(1)[0][0], "missing_tokens": missing, "span": list(span),
            "primary": list(primary), "n_source_tokens": right - left,
        }
    chosen = next(
        (p for p, ref in zip(paths, real_refs, strict=True) if p["ok"] and ref == primary),
        ok_paths[0],
    )
    required0 = chosen["required0"]
    scored = [(pos, label) for pos, label in required0 if pos < len(scores)]
    beyond = [pos for pos, _ in required0 if pos >= len(scores)]
    base = {"span": list(span), "primary": list(primary), "n_source_tokens": right - left}
    if not scored:
        return "X_beyond_window", {**base, "positions_beyond": beyond}
    detected = [(pos, label) for pos, label in scored if scores[pos].detect >= thresholds.detect]
    # vị trí chính để so thẻ: vị trí phát hiện đầu tiên, nếu không có thì vị trí đầu tiên
    pos, gold_label = detected[0] if detected else scored[0]
    token = scores[pos]
    top1_tag, top1_p = token.options[0]
    gold_in_top5 = any(tag == gold_label for tag, _ in token.options)
    detail = {
        **base,
        "position": pos, "gold_label": gold_label, "p_detect": round(token.detect, 4),
        "top1": [top1_tag, round(top1_p, 4)], "top1_p": round(top1_p, 4), "keep": round(token.keep, 4),
        "gold_is_top1": top1_tag == gold_label, "gold_in_top5": gold_in_top5,
        "n_rounds": chosen["n_rounds"], "n_required": len(required0),
        "part_beyond": bool(beyond),
        "options": [[tag, round(p, 4)] for tag, p in token.options],
    }
    if not detected:
        detail["detect"] = {p: round(scores[p].detect, 4) for p, _ in scored}
        return "B_not_detected", detail
    if top1_tag == gold_label and top1_p < thresholds.tag:
        return "D_threshold_filtered", detail
    if top1_tag != gold_label:
        detail["sub"] = "C_in_top5" if gold_in_top5 else "C_beyond_top5"
        return "C_wrong_tag", detail
    return "E_other", detail


@torch.inference_mode()
def gold_tag_pass(tagger, items: dict[tuple, list[tuple[int, int]]], batch_size: int) -> dict:
    """Xác suất và hạng của thẻ gold trong phân phối đầy đủ — cho nhóm C."""
    out: dict[tuple, dict] = {}
    sentences = list(items)
    for start in range(0, len(sentences), batch_size):
        group = sentences[start:start + batch_size]
        batch = tagger.collator([{"tokens": list(tokens)} for tokens in group])
        _, tags = tagger.model(
            *(batch[name].to(tagger.device) for name in ("input_ids", "attention_mask", "first_idx")),
        )
        logp = tags.log_softmax(-1)
        for i, tokens in enumerate(group):
            n = batch["n_included"][i]
            for pos, label_id in items[tokens]:
                if pos >= n:
                    continue
                row = logp[i, pos]
                out[(tokens, pos, label_id)] = {
                    "p_gold": round(float(row[label_id].exp()), 6),
                    "rank_gold": int((row > row[label_id]).sum().item()),
                }
    return out


def edit_frame(sentences, predictions, slots_list, seen) -> dict:
    """P/R/F1 theo seen/unseen trên khung sửa đổi — FP gán theo cặp (nguồn→dự đoán)."""
    stats = {group: Counter() for group in ("seen", "unseen")}
    fp_examples: dict[str, list] = {"seen": [], "unseen": []}
    for source, predicted, slots in zip(sentences, predictions, slots_list, strict=True):
        _, _, _, matched = _match_vsec_edits(source, predicted, slots)
        for j, (left, right, refs) in enumerate(slots):
            group = "seen" if any((source[left:right], ref) in seen for ref in refs) else "unseen"
            stats[group]["gold_slots"] += 1
            stats[group]["tp"] += bool(matched & (1 << j))
        for i, j, chunk in token_edits(source, predicted):
            hit = any(
                matched & (1 << idx) and (i, j) == (left, right) and chunk in refs
                for idx, (left, right, refs) in enumerate(slots)
            )
            if hit:
                continue
            pair = (tuple(source[i:j]), tuple(chunk))
            group = "seen" if pair in seen else "unseen"
            stats[group]["fp"] += 1
            if len(fp_examples[group]) < 8:
                fp_examples[group].append({"pair": [list(pair[0]), list(pair[1])]})
    result = {"fp_examples": fp_examples, "note": "FP theo khung token_edits, không trùng tuyệt đối FP của DP scorer"}
    for group, counts in stats.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["gold_slots"] - counts["tp"]
        result[group] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        }
    return result


def band(value: float, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    for edge, label in zip(edges, labels, strict=False):
        if value < edge:
            return label
    return labels[-1]


def diagnose(args) -> dict:
    select_path = args.spelling_dir / "select.jsonl"
    digest = sha256(select_path)
    if not args.limit and digest != SELECT_SHA256:
        raise SystemExit(f"SELECT không khớp snapshot đã khóa ({digest[:12]}…)")
    targets = set(json.loads((args.tags_dir / "tag_vocab.json").read_text(encoding="utf-8"))["targets"])

    tagger, meta = load_tagger(args.checkpoint_dir, args.device, args.batch_size)
    punct_mode = meta["punct_mode"]
    select = read_jsonl(select_path)
    if args.limit:
        select = select[:args.limit]
    if not select or any(row["source"] != "vsec" for row in select):
        raise SystemExit("SELECT phải chứa đúng bản ghi VSEC")

    print(f"[DATA] SELECT {len(select)} câu | dựng seen_pairs từ train…", flush=True)
    seen = seen_pairs(args.spelling_dir, args.tags_dir)
    scorer = VsecScorer(select, punct_mode)
    print(f"[DATA] seen_pairs = {len(seen):,} cặp | decode theo ngưỡng khóa {LOCKED}", flush=True)

    predictions = tagger.decode(scorer.sentences, LOCKED, MAX_ROUNDS)
    overall = scorer.score(predictions, seen)
    print(f"[SCORE] overall f1={overall['f1']:.4f} P={overall['precision']:.4f} R={overall['recall']:.4f}", flush=True)
    if "recall_by_seen_pair" in overall:
        print(f"[SCORE] recall theo cặp đã gặp/chưa gặp: {json.dumps(overall['recall_by_seen_pair'])}", flush=True)

    infos_list = [slot_info(row, punct_mode) for row in select]
    rows: list[dict] = []
    for i, (source, predicted, slots, infos) in enumerate(
        zip(scorer.sentences, predictions, scorer.slots, infos_list, strict=True)
    ):
        _, _, _, matched = _match_vsec_edits(source, predicted, slots)
        for j, info in enumerate(infos):
            if matched & (1 << j):
                rows.append({"para_id": select[i]["para_id"], "slot": j, "matched": True, "seen": None})
                continue
            group, detail = classify_slot(source, info, tagger.scores[source], LOCKED, targets)
            seen_flag = any((source[info["left"]:info["right"]], ref) in seen for ref in info["refs"])
            rows.append({
                "para_id": select[i]["para_id"], "slot": j, "matched": False, "seen": seen_flag,
                "sent": i, "group": group, **detail,
            })

    missed = [r for r in rows if not r["matched"]]
    label_to_id = {label: i for i, label in enumerate(tagger.labels)}

    # nhóm C: xác suất và hạng của thẻ gold trong phân phối đầy đủ
    c_items: dict[tuple, list[tuple[int, int]]] = {}
    for row in missed:
        if row["group"] == "C_wrong_tag":
            c_items.setdefault(scorer.sentences[row["sent"]], []).append((row["position"], label_to_id[row["gold_label"]]))
    gold_probs = gold_tag_pass(tagger, c_items, args.batch_size)
    for row in missed:
        if row["group"] != "C_wrong_tag":
            continue
        key = (scorer.sentences[row["sent"]], row["position"], label_to_id[row["gold_label"]])
        if key in gold_probs:
            row["p_gold"], row["rank_gold"] = gold_probs[key]["p_gold"], gold_probs[key]["rank_gold"]

    group_counts = Counter(r["group"] for r in missed)
    n_gold = len(rows)
    n_missed = len(missed)
    n_matched = n_gold - n_missed
    group_by_seen = {g: {"seen": 0, "unseen": 0} for g in GROUPS}
    for r in missed:
        group_by_seen[r["group"]]["seen" if r["seen"] else "unseen"] += 1

    def bands(rows_, key, edges, labels):
        return dict(Counter(band(r[key], edges, labels) for r in rows_))

    b_rows = [r for r in missed if r["group"] == "B_not_detected"]
    d_rows = [r for r in missed if r["group"] == "D_threshold_filtered"]
    c_rows = [r for r in missed if r["group"] == "C_wrong_tag"]
    a_rows = [r for r in missed if r["group"] == "A_not_representable"]

    recall_now = n_matched / max(n_gold, 1)
    gold_top1 = sum(r.get("gold_is_top1", False) for r in missed)
    gold_top5 = sum(r.get("gold_in_top5", False) for r in missed)

    examples = {}
    for group in GROUPS:
        pool = [r for r in missed if r["group"] == group]
        keep = ("para_id", "slot", "group", "seen", "span", "primary", "reason", "missing_tokens",
                "detect", "position", "gold_label", "top1", "keep", "p_gold", "rank_gold",
                "p_detect", "n_rounds", "n_source_tokens", "sub", "options")
        examples[group] = [{k: r[k] for k in keep if k in r} for r in pool[:6]]

    report = {
        "run": "missed_slot_diagnosis",
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_epoch": meta.get("best_epoch"),
        "select_sha256": digest,
        "n_select_sentences": len(select),
        "locked_thresholds": {
            "mode": LOCKED.mode, "detect": LOCKED.detect, "tag": LOCKED.tag,
            "mask_zero_samples": LOCKED.mask_zero_samples, "max_rounds": MAX_ROUNDS,
        },
        "scorer_contract": overall,
        "edit_frame_seen_unseen": edit_frame(scorer.sentences, predictions, scorer.slots, seen),
        "gold_slots": {"total": n_gold, "matched": n_matched, "missed": n_missed},
        "groups": {
            g: {
                "count": group_counts.get(g, 0),
                "pct_of_missed": round(100 * group_counts.get(g, 0) / max(n_missed, 1), 2),
                "pct_of_gold": round(100 * group_counts.get(g, 0) / max(n_gold, 1), 2),
                "recall_points_if_fixed": round(100 * group_counts.get(g, 0) / max(n_gold, 1), 2),
            }
            for g in GROUPS
        },
        "group_by_seen": group_by_seen,
        "sub_splits": {
            "B_detect_band": bands(b_rows, "p_detect", (0.05, 0.1, 0.2), ("<0.05", "0.05-0.1", "0.1-0.2", ">=0.2")),
            "D_tag_band": bands(d_rows, "top1_p", (0.05, 0.1), ("<0.05", "0.05-0.1", ">=0.1")),
            "C_top5_split": dict(Counter(r.get("sub") for r in c_rows)),
            "C_gold_rank": dict(Counter(
                "top2" if r.get("rank_gold", 99) <= 1 else
                "top5" if r.get("rank_gold", 99) <= 4 else
                "top10" if r.get("rank_gold", 99) <= 9 else "beyond10"
                for r in c_rows
            )),
            "A_reasons": dict(Counter(r.get("reason") for r in a_rows)),
            "A_missing_tokens": dict(Counter(t for r in a_rows for t in r.get("missing_tokens", []))),
        },
        "recovery_ceiling": {
            "recall_now": round(recall_now, 4),
            "recall_if_accept_top1_any_gate": round((n_matched + gold_top1) / max(n_gold, 1), 4),
            "recall_if_accept_top5_pool": round((n_matched + gold_top5) / max(n_gold, 1), 4),
            "missed_gold_is_top1": gold_top1,
            "missed_gold_in_top5": gold_top5,
            "note": "đo tại vòng 0 với option non-KEEP; slot đa vị trí tính theo vị trí chính",
        },
        "examples": examples,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chẩn đoán slot gold bị bỏ sót trên SELECT")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--tags-dir", type=Path, default=Path("data/vi/generated/spelling_tags"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="giới hạn số câu (smoke test); 0 = toàn bộ")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1 or args.limit < 0:
        parser.error("batch-size/threads phải dương, limit không âm")
    torch.set_num_threads(args.threads)
    report = diagnose(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}", flush=True)
    print(json.dumps({
        "gold_slots": report["gold_slots"],
        "groups": {g: v["count"] for g, v in report["groups"].items()},
        "sub_splits": report["sub_splits"],
        "recovery_ceiling": {k: report["recovery_ceiling"][k] for k in
                             ("recall_now", "recall_if_accept_top5_pool")},
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
