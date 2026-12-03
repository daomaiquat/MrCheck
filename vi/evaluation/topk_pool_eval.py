"""Đo dư địa của pool ứng viên top-k GECToR trên SELECT — không train lại.

Đề bài Bước 3: gold nằm trong top-5 non-KEEP là 60,39% nhưng recall cuối chỉ
28,9% — hai số đo khác chế độ. Script này đo **cùng một chế độ** để so thẳng:

1. **Baseline khóa**: decode iterative 5 vòng với ngưỡng đã khóa — tái lập
   482/290/1185 của ``selection_lock.json``.
2. **Pool top-k (một vòng 0)**: mỗi vị trí nghi lỗi (p_detect ≥ ``tau_detect_pool``)
   đưa tối đa ``top_k`` thẻ non-KEEP có p ≥ ``tau_option`` vào pool. Ứng viên
   một câu: câu gốc + top-1-everywhere (vòng 0 của decode khóa) + từng vị trí
   đổi sang thẻ top-k / bỏ sửa; cap ``max_candidates``.
3. **Trần oracle của pool**: slot gold được pool phủ khi ít nhất một ứng viên
   chứa phép sửa khớp tham chiếu gold.
4. **Frontier ngưỡng (không PLL)**: hạ/ngâng τ_d, τ_t trên top-1 từng vị trí
   (một vòng) — cột mốc để tầng chọn phải vượt qua.
5. **Tầng chọn thu nhỏ theo plan I.6**: điểm model của một phương án sửa =
   Σ log p (thẻ được chọn tại vị trí sửa, p_keep tại vị trí pool không sửa);
   câu gốc = Σ log p_keep. z-hoá từng chiều **trong pool của câu đó**, cộng
   ``w1·z(model) + z(pll)``; chọn phương án tốt nhất khi hơn câu gốc ``margin``.
   Quét ``w1`` (0 = chỉ PLL, ∞ = chỉ model) và ``margin`` — trả lời câu hỏi
   nghiên cứu: PLL có thêm tín hiệu ngoài model score không.

Lưu ý đo đạc: pool, oracle, frontier và tầng chọn đo ở **vòng 0** (một vòng
sửa); baseline khóa chạy đủ 5 vòng — số để tham chiếu. Slot-level chấm bằng
đúng ``VsecScorer`` của lượt khóa. PLL chấm các câu có ứng viên (câu không
nghi lỗi không đổi, không cần chấm).

Chạy (từ gốc repo, CPU được):
    python -X utf8 -m vi.evaluation.topk_pool_eval \
        --checkpoint-dir results/runs/vi/gector_followup/keep_0p5 \
        --output runs/vi/gector_diagnosis/topk_pool_select.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from vi.data.gector_tags import KEEP, MAX_ROUNDS, apply_labels
from vi.evaluation.calibrate_gector import Thresholds, load_tagger, read_jsonl
from vi.evaluation.gector_experiment import SELECT_SHA256
from vi.evaluation.slot_metrics import VsecScorer, _match_vsec_edits

LOCKED = Thresholds("non_keep", 0.2, 0.1, False)
PHOBERT = "vinai/phobert-base"
PHOBERT_REVISION = "01daacda68afe13d83023d16ec647239e344a1e6"


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ---------------------------------------------------------------- pool ứng viên
def build_pool(sentence_scores, tau_detect_pool: float, tau_option: float, top_k: int) -> list[dict]:
    """Vị trí nghi lỗi (p_detect đạt) + thẻ top-k từng vị trí, tại vòng 0."""
    pool = []
    for position, token in enumerate(sentence_scores):
        options = [(tag, p) for tag, p in token.options[:top_k] if p >= tau_option]
        if token.detect >= tau_detect_pool and options:
            pool.append({"pos": position, "keep": token.keep, "detect": token.detect, "options": options})
    return pool


def candidate_variants(tokens: list[str], pool: list[dict], gates: Thresholds,
                       max_candidates: int) -> dict:
    """Ứng viên một câu (vòng 0) kèm điểm model theo plan I.6.

    Trả ``{"original_logp": float, "candidates": [(tokens, p_thẻ_đổi, logp_phương_án)]}``.
    Điểm model của phương án = Σ_{vị trí pool} log p: thẻ được chọn tại vị trí
    sửa, p_keep tại vị trí không sửa; câu gốc = Σ log p_keep toàn bộ vị trí pool.
    """
    base: list[str | None] = [None] * len(tokens)
    for entry in pool:
        tag, probability = entry["options"][0]
        if entry["detect"] >= gates.detect and probability >= gates.tag:
            base[entry["pos"]] = tag
    original_logp = sum(math.log(max(entry["keep"], 1e-12)) for entry in pool)

    def plan_logp(chosen: list[str | None]) -> float:
        total = 0.0
        for entry in pool:
            tag = chosen[entry["pos"]]
            if tag is None:
                total += math.log(max(entry["keep"], 1e-12))
            else:
                probability = next((p for name, p in entry["options"] if name == tag), 1e-12)
                total += math.log(max(probability, 1e-12))
        return total

    def materialize(chosen: list[str | None]) -> list[str] | None:
        if all(label is None for label in chosen):
            return None
        return apply_labels(tokens, [label or KEEP for label in chosen])

    variants: list[tuple[float, tuple[str, ...], float]] = []
    top1 = materialize(base)
    if top1 is not None and top1 != tokens:
        weakest = min((p for entry in pool for name, p in entry["options"][:1]
                       if base[entry["pos"]] == name), default=1.0)
        variants.append((weakest, tuple(top1), plan_logp(base)))
    for entry in pool:
        for tag, probability in entry["options"]:
            for replacement in (tag, None):
                if replacement == base[entry["pos"]]:
                    continue
                chosen = list(base)
                chosen[entry["pos"]] = replacement
                variant = materialize(chosen)
                if variant is not None and variant != tokens:
                    variants.append((probability if replacement else probability * 0.5,
                                     tuple(variant), plan_logp(chosen)))
    seen: set[tuple[str, ...]] = {tuple(tokens)}
    unique: list[tuple[list[str], float, float]] = []
    for swapped_p, variant, logp in sorted(set(variants), key=lambda item: -item[0]):
        if variant not in seen:
            seen.add(variant)
            unique.append((list(variant), swapped_p, logp))
        if len(unique) >= max_candidates:
            break
    return {"original_logp": original_logp, "candidates": unique}


# ---------------------------------------------------------------- PLL
@torch.inference_mode()
def pll_scores(mlm, tokenizer, sentences: list[list[str]], device, batch_size: int) -> list[float]:
    """Pseudo-perplexity Salazar mức token: che cả subword của một token mỗi lượt.

    ``pll_tok`` = trung bình logP của các subword khi token chứa chúng bị che.
    """
    mask_id, bos, eos, pad = (tokenizer.mask_token_id, tokenizer.bos_token_id,
                              tokenizer.eos_token_id, tokenizer.pad_token_id)
    cache: dict[str, list[int]] = {}

    def encode(token: str) -> list[int]:
        if token not in cache:
            cache[token] = tokenizer.encode(token, add_special_tokens=False)
        return cache[token]

    pieces = [[encode(t) for t in tokens] for tokens in sentences]
    jobs: list[tuple[int, list[int], int, list[int]]] = []  # (chỉ số câu, input_ids, offset, subword đích)
    for si, sub in enumerate(pieces):
        for ti, part in enumerate(sub):
            flat: list[int] = []
            for j, other in enumerate(sub):
                flat.extend([mask_id] * len(other) if j == ti else other)
            offset = 1 + sum(len(other) for other in sub[:ti])
            jobs.append((si, [bos] + flat + [eos], offset, part))

    totals: list[float] = [0.0] * len(sentences)
    jobs.sort(key=lambda job: len(job[1]), reverse=True)  # batch đồng độ dài → đỡ tốn pad
    for start in range(0, len(jobs), batch_size):
        group = jobs[start:start + batch_size]
        length = max(len(job[1]) for job in group)
        input_ids = torch.full((len(group), length), pad, dtype=torch.long)
        attention = torch.zeros((len(group), length), dtype=torch.long)
        for row, (_, ids, _, _) in enumerate(group):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            attention[row, :len(ids)] = 1
        logp = mlm(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits.log_softmax(-1)
        for row, (si, _, offset, part) in enumerate(group):
            for k, sub_id in enumerate(part):
                totals[si] += float(logp[row, offset + k, sub_id])
    return [totals[si] / max(len(pieces[si]), 1) for si in range(len(sentences))]


# ---------------------------------------------------------------- đo
def pool_oracle(scorer: VsecScorer, plans: list[dict]) -> dict:
    """Trần slot-level của pool: gold khớp ít nhất một ứng viên nào đó."""
    covered = 0
    total = 0
    for source, slots, plan in zip(scorer.sentences, scorer.slots, plans, strict=True):
        bits = 0
        for candidate, _, _ in plan["candidates"]:
            _, _, _, matched = _match_vsec_edits(source, tuple(candidate), slots)
            bits |= matched
        for index in range(len(slots)):
            total += 1
            covered += bool(bits & (1 << index))
    return {"gold_slots": total, "covered": covered, "recall_ceiling": round(covered / max(total, 1), 4)}


def sweep_gates(scorer: VsecScorer, pools: list[list[dict]], grid: list[Thresholds]) -> list[dict]:
    """Frontier ngưỡng: top-1 từng vị trí, một vòng, áp mọi vị trí cùng lúc."""
    out = []
    for gates in grid:
        predictions = []
        for source, pool in zip(scorer.sentences, pools, strict=True):
            labels = [KEEP] * len(source)
            for entry in pool:
                tag, probability = entry["options"][0]
                if entry["detect"] >= gates.detect and probability >= gates.tag:
                    labels[entry["pos"]] = tag
            predictions.append(apply_labels(list(source), labels))
        out.append({"thresholds": {"detect": gates.detect, "tag": gates.tag}, "select": scorer.score(predictions)})
    return out


def _z(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    if std < 1e-9:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


def selection_sweep(scorer: VsecScorer, plans: list[dict], mlm, tokenizer, device,
                    batch_size: int, min_tag: float, weights: list[float],
                    margins: list[float]) -> dict:
    """Tầng chọn: w1·z(model) + z(pll), margin so với câu gốc — quét w1 và margin."""
    flat: list[list[str]] = []
    spans: list[tuple[int, int]] = []  # (chỉ số câu, chỉ số ứng viên; -1 = gốc)
    survivors: list[list[int]] = []
    for si, plan in enumerate(plans):
        kept = [ci for ci, (_, swapped_p, _) in enumerate(plan["candidates"]) if swapped_p >= min_tag]
        survivors.append(kept)
        flat.append(list(scorer.sentences[si]))
        spans.append((si, -1))
        for ci in kept:
            flat.append(list(plan["candidates"][ci][0]))
            spans.append((si, ci))
    print(f"[PLL] cổng model ≥ {min_tag} giữ {len(flat) - len(plans):,} ứng viên; "
          f"chấm {len(flat):,} câu (gồm gốc)…", flush=True)
    plls = pll_scores(mlm, tokenizer, flat, device, batch_size)
    by_sentence: dict[int, list[tuple[int, float]]] = {}
    for (si, ci), pll in zip(spans, plls, strict=True):
        by_sentence.setdefault(si, []).append((ci, pll))

    grid: list[dict] = []
    for w1 in weights:
        for margin in margins:
            predictions = []
            switched = 0
            for si, source in enumerate(scorer.sentences):
                entries = by_sentence.get(si) or [(-1, 0.0)]
                model = [plans[si]["original_logp"] if ci == -1 else plans[si]["candidates"][ci][2]
                         for ci, _ in entries]
                plls_ = [pll for _, pll in entries]
                z_model, z_pll = _z(model), _z(plls_)
                combined = [w1 * zm + zp for zm, zp in zip(z_model, z_pll, strict=True)]
                original_index = next(i for i, (ci, _) in enumerate(entries) if ci == -1)
                best = max(range(len(entries)), key=lambda i: combined[i])
                if entries[best][0] != -1 and combined[best] - combined[original_index] >= margin:
                    predictions.append(list(plans[si]["candidates"][entries[best][0]][0]))
                    switched += 1
                else:
                    predictions.append(list(source))
            grid.append({"w1": w1, "margin": margin, "min_tag": min_tag,
                         "n_switched": switched, "select": scorer.score(predictions)})
    return {"n_scored_sentences": len(flat), "survivors_mean": round(
        sum(len(s) for s in survivors) / max(len(survivors), 1), 2), "grid": grid}


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo pool top-k GECToR trên SELECT")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data_vi/spelling_model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--pll-batch", type=int, default=96)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 = toàn bộ 1.393 câu")
    parser.add_argument("--tau-detect-pool", type=float, default=0.05)
    parser.add_argument("--tau-option", type=float, default=0.01)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--skip-pll", action="store_true")
    parser.add_argument("--pll-min-tag", type=float, default=0.05,
                        help="cổng model-p cho ứng viên vào vòng PLL (thấp hơn τ_t khóa 0,1)")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.pll_batch) < 1 or args.limit < 0:
        parser.error("batch/threads dương, limit không âm")
    torch.set_num_threads(args.threads)

    select_path = args.spelling_dir / "select.jsonl"
    digest = sha256_of(select_path)
    if not args.limit and digest != SELECT_SHA256:
        raise SystemExit(f"SELECT không khớp snapshot đã khóa ({digest[:12]}…)")
    select = read_jsonl(select_path)
    if args.limit:
        select = select[:args.limit]
    tagger, meta = load_tagger(args.checkpoint_dir, args.device, args.batch_size)
    scorer = VsecScorer(select, meta["punct_mode"])
    print(f"[DATA] SELECT {len(select)} câu | prime vòng 0…", flush=True)
    tagger.prime(scorer.sentences)

    baseline = tagger.decode(scorer.sentences, LOCKED, MAX_ROUNDS)
    baseline_score = scorer.score(baseline)
    print(f"[BASELINE] khóa 5 vòng: P={baseline_score['precision']:.4f} "
          f"R={baseline_score['recall']:.4f} F1={baseline_score['f1']:.4f}", flush=True)

    pools = [build_pool(tagger.scores[sentence], args.tau_detect_pool, args.tau_option, args.top_k)
             for sentence in scorer.sentences]
    plans = [candidate_variants(list(sentence), pool, LOCKED, args.max_candidates)
             for sentence, pool in zip(scorer.sentences, pools, strict=True)]
    n_candidates = sum(len(plan["candidates"]) for plan in plans)
    n_sent_with_pool = sum(bool(plan["candidates"]) for plan in plans)
    print(f"[POOL] {sum(len(p) for p in pools):,} vị trí nghi lỗi → {n_candidates:,} ứng viên "
          f"trên {n_sent_with_pool}/{len(select)} câu", flush=True)

    oracle = pool_oracle(scorer, plans)
    print(f"[ORACLE] trần pool vòng 0: {oracle['recall_ceiling']:.4f} "
          f"({oracle['covered']}/{oracle['gold_slots']})", flush=True)

    grid = [Thresholds("non_keep", d, t) for d in (0.05, 0.1, 0.2) for t in (0.01, 0.05, 0.1, 0.2)]
    frontier = sweep_gates(scorer, pools, grid)

    report: dict = {
        "run": "topk_pool_eval",
        "checkpoint_epoch": meta.get("best_epoch"),
        "select_sha256": digest,
        "n_select_sentences": len(select),
        "baseline_locked_5rounds": baseline_score,
        "pool": {
            "tau_detect_pool": args.tau_detect_pool, "tau_option": args.tau_option,
            "top_k": args.top_k, "max_candidates": args.max_candidates,
            "n_positions": sum(len(p) for p in pools),
            "n_candidates": n_candidates,
            "n_sentences_with_candidates": n_sent_with_pool,
        },
        "pool_oracle": oracle,
        "gate_frontier_round0": frontier,
    }

    if not args.skip_pll:
        tokenizer = AutoTokenizer.from_pretrained(PHOBERT, revision=PHOBERT_REVISION)
        mlm = AutoModelForMaskedLM.from_pretrained(PHOBERT, revision=PHOBERT_REVISION).to(args.device).eval()
        report["selection_sweep"] = selection_sweep(
            scorer, plans, mlm, tokenizer, torch.device(args.device), args.pll_batch,
            args.pll_min_tag, weights=[0.0, 0.5, 1.0, 2.0], margins=[0.0, 0.5, 1.0],
        )
        for row in report["selection_sweep"]["grid"]:
            print(f"[SELECT] w1={row['w1']:.1f} margin={row['margin']:+.1f}: "
                  f"F1={row['select']['f1']:.4f} P={row['select']['precision']:.4f} "
                  f"R={row['select']['recall']:.4f} switched={row['n_switched']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}", flush=True)


if __name__ == "__main__":
    main()
