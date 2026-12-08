"""Tầng chọn mức slot — bản tuyến tính (Việc 1 của progress.md, CPU, không train).

Pool vòng 0 trên VSEC SELECT, đúng pool đo trần 72,35% của lượt mở k thật
(`topk_ext_openk_select.json`): vị trí nghi lỗi p_detect ≥ 0,05 có thẻ top-k
(p ≥ 0,001) + nguồn quy tắc (skeleton, confusion, edit1, copy_case) + MLM
PhoBERT mask-tại-slot + n-gram tiếp nối, **cap theo điểm từng nguồn** (edit1
đẻ ~68 ứng viên/vị trí — chỉ giữ top theo model_raw). KEEP luôn là ứng viên.

Điểm chọn: ``w1·z(model) + z(PLL)``, z hoá trong pool của câu (giữ I.5.5:
một câu một z-pool). Đặc trưng model của ứng viên quy tắc = p_MLM tại slot +
tiền nghiệm bảng nhầm lẫn + p_detect; thẻ GECToR dùng đúng log p_thẻ. Kích
hoạt sửa khi tổ hợp hơn KEEP một ``margin``. Quét w1/margin trên SELECT;
guardrail: câu sạch Wiki ≤ 1/43, F₁ không tệ hơn bmd1905 zero-shot của lượt
khóa. Hai ablation plan I.7: bỏ PLL; đổi LM chấm PLL sang BARTpho
teacher-forced (PLL và GECToR cùng nền PhoBERT → đếm tín hiệu hai lần).

Chạy (từ gốc repo, CPU):
    python -X utf8 -m vi.evaluation.slot_selection \
        --checkpoint-dir checkpoints/vi/gector_followup/keep_0p5 \
        --selection-lock checkpoints/vi/gector_followup/selection_lock.json \
        --output runs/vi/gector_diagnosis/slot_selection_select.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoModelForSeq2SeqLM, AutoTokenizer

from vi.data.gector_tags import KEEP, MAX_ROUNDS, tokenize
from vi.data.vsec_style_noise import build_confusion_table, split_token_edges
from vi.evaluation.calibrate_gector import Thresholds, clean_dev_records, load_tagger
from vi.evaluation.calibrate_gector import read_jsonl as read_rows
from vi.evaluation.fn_source_coverage import strip_tone as full_strip
from vi.evaluation.gector_experiment import SELECT_SHA256
from vi.evaluation.slot_metrics import VsecScorer, _match_vsec_edits
from vi.evaluation.topk_pool_eval import (PHOBERT, PHOBERT_REVISION, BigramContinuation,
                                          RuleCandidates, LOCKED, build_pool, pll_scores,
                                          sha256_of)

BARTPHO = "vinai/bartpho-syllable"
BARTPHO_REVISION = "36eee8b4d648dd99da56462edcda3c5c97f7f3de"
RULE_SOURCES = ("skeleton", "confusion", "edit1", "copy_case")


# ------------------------------------------------------------------ tiền nghiệm
class ConfusionPrior:
    """log P(core_đúng | core_sai) theo số đếm cặp trong spelling train.

    Bảng đúng→sai của ``vsec_style_noise`` đảo chiều; ứng viên không có trong
    bảng nhận sàn 1/tổng_số_cặp để bảng-backed luôn xếp trên sinh tự do.
    """

    def __init__(self, train_pairs: list[dict]) -> None:
        reverse: dict[str, Counter] = defaultdict(Counter)
        total = 0
        for correct, wrongs in build_confusion_table(train_pairs).items():
            for wrong, count in wrongs.items():
                reverse[wrong][correct] += count
                total += count
        self.reverse = reverse
        self.total = total
        self.log_floor = math.log(1 / max(total, 1))

    def logp(self, wrong_core: str, correct_core: str) -> float:
        counter = self.reverse.get(wrong_core)
        if not counter or correct_core not in counter:
            return self.log_floor
        return math.log(counter[correct_core] / max(sum(counter.values()), 1))


# ------------------------------------------------------------------ ứng viên
class Candidate:
    __slots__ = ("source", "kind", "payload", "model", "variant")

    def __init__(self, source: str, kind: str, payload: str | None, model: float) -> None:
        self.source = source
        self.kind = kind          # replace | delete | append | insert
        self.payload = payload
        self.model = model
        self.variant: tuple[str, ...] | None = None


def apply_edit(tokens: list[str], pos: int, kind: str, payload: str | None) -> list[str]:
    if kind == "replace":
        return tokens[:pos] + [payload] + tokens[pos + 1:]
    if kind == "delete":
        return tokens[:pos] + tokens[pos + 1:]
    if kind == "append":      # chèn sau pos
        return tokens[:pos + 1] + [payload] + tokens[pos + 1:]
    if kind == "insert":      # chèn trước pos
        return tokens[:pos] + [payload] + tokens[pos:]
    raise ValueError(kind)


def tag_to_edit(tag: str) -> tuple[str, str | None]:
    if tag == "DELETE":
        return "delete", None
    if tag.startswith("REPLACE_"):
        return "replace", tag[len("REPLACE_"):]
    if tag.startswith("APPEND_"):
        return "append", tag[len("APPEND_"):]
    raise ValueError(f"unexpected tag {tag}")


# ------------------------------------------------------------------ MLM tại slot
@torch.inference_mode()
def mlm_slot_scores(mlm, tokenizer, sentences, positions_per_sentence,
                    top_n: int, wanted: dict[tuple[int, int], list[int]],
                    batch_size: int):
    """Một forward cho mỗi vị trí: mask trọn token nguồn.

    Trả về ``{(si, pos): {"top": [(piece, logp)], "wanted": {piece_id: logp}}}``.
    ``wanted`` lấy logp của piece ĐẦU TIÊN của core ứng viên quy tắc — đúng
    quy ước ``mlm_slot_topk`` của lượt đo trần (đọc tại vị trí subword đầu).
    """
    mask_id, bos, eos, pad = (tokenizer.mask_token_id, tokenizer.bos_token_id,
                              tokenizer.eos_token_id, tokenizer.pad_token_id)
    encode_cache: dict[str, list[int]] = {}

    def encode(token: str) -> list[int]:
        if token not in encode_cache:
            encode_cache[token] = tokenizer.encode(token, add_special_tokens=False)
        return encode_cache[token]

    jobs = []
    for si, positions in enumerate(positions_per_sentence):
        pieces = [encode(t) for t in sentences[si]]
        for pos in positions:
            flat: list[int] = []
            offset = 1
            for j, part in enumerate(pieces):
                if j == pos:
                    offset = 1 + len(flat)
                    flat.extend([mask_id] * len(part))
                else:
                    flat.extend(part)
            jobs.append((si, pos, [bos] + flat + [eos], offset))
    results: dict[tuple[int, int], dict] = {}
    jobs.sort(key=lambda job: len(job[2]), reverse=True)
    for start in range(0, len(jobs), batch_size):
        group = jobs[start:start + batch_size]
        length = max(len(job[2]) for job in group)
        input_ids = torch.full((len(group), length), pad, dtype=torch.long)
        attention = torch.zeros((len(group), length), dtype=torch.long)
        for row, (_, _, ids, _) in enumerate(group):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            attention[row, :len(ids)] = 1
        logits = mlm(input_ids=input_ids.to(mlm.device),
                     attention_mask=attention.to(mlm.device)).logits
        for row, (si, pos, _, offset) in enumerate(group):
            logp = logits[row, offset].log_softmax(-1)
            top = logp.topk(top_n)
            pieces = tokenizer.convert_ids_to_tokens(top.indices.tolist())
            wanted_ids = wanted.get((si, pos), ())
            results[(si, pos)] = {
                "top": list(zip(pieces, top.values.tolist())),
                "wanted": dict(zip(wanted_ids, logp[torch.tensor(wanted_ids, dtype=torch.long)].tolist()))
                if wanted_ids else {},
            }
    return results


# ------------------------------------------------------------------ BARTpho PLL
@torch.inference_mode()
def bartpho_pll_scores(model, tokenizer, sentences: list[list[str]],
                       batch_size: int) -> list[float]:
    """PLL teacher-forced: logP trung bình/token của chính câu dưới BARTpho.

    Encoder nhận đúng chuỗi tokenizer của câu; decoder teacher-force phần nội
    dung (bỏ ``<s>``, giữ ``</s>``), lấy logp từng vị trí từ logits — không dùng
    loss trung bình batch (sai per-row khi hàng khác độ dài).
    """
    pad = tokenizer.pad_token_id
    start_id = model.config.decoder_start_token_id
    encoded = [tokenizer(" ".join(tokens))["input_ids"] for tokens in sentences]
    scores = [0.0] * len(encoded)
    order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i]))
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        length = max(len(encoded[i]) for i in rows)
        input_ids = torch.full((len(rows), length), pad, dtype=torch.long)
        attention = torch.zeros((len(rows), length), dtype=torch.long)
        labels = torch.full((len(rows), length - 1), -100, dtype=torch.long)
        dec_in = torch.full((len(rows), length - 1), pad, dtype=torch.long)
        for r, i in enumerate(rows):
            ids = encoded[i]
            input_ids[r, :len(ids)] = torch.tensor(ids)
            attention[r, :len(ids)] = 1
            content = ids[1:]                       # bỏ <s>: chỉ chấm nội dung
            labels[r, :len(content)] = torch.tensor(content)
            dec_in[r, :len(content)] = torch.tensor([start_id] + content[:-1])
        logits = model(input_ids=input_ids.to(model.device),
                       attention_mask=attention.to(model.device),
                       decoder_input_ids=dec_in.to(model.device)).logits
        logp = logits.log_softmax(-1)
        for r, i in enumerate(rows):
            content = encoded[i][1:]
            targets = torch.tensor(content, device=logp.device)
            label_logp = logp[r, torch.arange(len(content), device=logp.device), targets]
            scores[i] = float(label_logp.mean())
    return scores


# ------------------------------------------------------------------ z hoá
def z_values(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    if std < 1e-9:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


# ------------------------------------------------------------------ pool + tầng chọn
class SentencePool:
    """Pool một câu: KEEP tại mọi vị trí nghi lỗi + ứng viên sống qua cổng model."""

    def __init__(self, positions: list[dict], survivors: list[dict],
                 original: tuple[str, ...]) -> None:
        self.positions = positions          # [{"pos","keep","detect"}]
        self.survivors = survivors          # [{"pos","candidate"}]
        self.original = original            # key tra PLL của câu gốc trong bank

    def fire(self, w1: float, margin: float, use_pll: bool,
             pll_bank: dict[tuple[str, ...], float]) -> tuple[list[tuple[int, Candidate]], float]:
        """Trả (danh sách sửa, điểm best-KEEP lớn nhất của câu)."""
        if not self.positions or not self.survivors:
            return [], 0.0
        model = [math.log(max(p["keep"], 1e-12)) for p in self.positions]
        model += [s["candidate"].model for s in self.survivors]
        pll_keep = pll_bank.get(self.original, 0.0)
        plls = [pll_keep] * len(self.positions)
        plls += [pll_bank.get(s["candidate"].variant, pll_keep) for s in self.survivors]
        z_model, z_pll = z_values(model), z_values(plls)
        if use_pll:
            combined = [w1 * zm + zp for zm, zp in zip(z_model, z_pll, strict=True)]
        else:
            combined = [w1 * zm for zm in z_model]
        keep_index = {p["pos"]: i for i, p in enumerate(self.positions)}
        by_pos: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(self.survivors):
            by_pos[s["pos"]].append(len(self.positions) + i)
        fired, best_gap = [], 0.0
        for pos, keep_i in keep_index.items():
            options = by_pos.get(pos)
            if not options:
                continue
            best = max(options, key=lambda i: combined[i])
            gap = combined[best] - combined[keep_i]
            best_gap = max(best_gap, gap)
            if gap >= margin and gap > 0:
                fired.append((pos, self.survivors[best - len(self.positions)]["candidate"]))
        return fired, best_gap


def build_candidate_pools(scorer: VsecScorer, tagger, sources: RuleCandidates,
                           prior: ConfusionPrior, bigrams, mlm, tokenizer, device,
                           args) -> tuple[list[SentencePool], dict]:
    """Dựng pool có cap theo điểm từng nguồn cho mọi câu, trả thống kê."""
    stats = Counter()
    pools_cfg = dict(tau_detect=args.tau_detect_pool, tau_option=args.tau_option,
                     cap_tag=args.cap_tag, cap_rule=args.cap_rule,
                     cap_mlm=args.cap_mlm, cap_insert=args.cap_insert,
                     pll_top=args.pll_top, keep_best_tag=args.keep_best_tag)
    positions_per_sentence = []
    pools: list[list[dict]] = []
    for sentence in scorer.sentences:
        pool = build_pool(tagger.scores[sentence], args.tau_detect_pool,
                          args.tau_option, args.cap_tag)
        pools.append(pool)
        positions_per_sentence.append([entry["pos"] for entry in pool])
    stats["positions"] = sum(len(p) for p in pools)

    # wanted piece ids: piece đầu của core ứng viên quy tắc
    piece_of_core: dict[str, int] = {}
    wanted: dict[tuple[int, int], list[int]] = {}
    rule_lists: dict[tuple[int, int], dict[str, list[str]]] = {}
    for si, sentence in enumerate(scorer.sentences):
        for entry in pools[si]:
            pos = entry["pos"]
            token = sentence[pos]
            rules = sources.for_token(token)
            rule_lists[(si, pos)] = rules
            ids = []
            for name in RULE_SOURCES:
                for candidate in rules[name]:
                    core = split_token_edges(candidate)[1].lower()
                    if core not in piece_of_core:
                        piece_of_core[core] = tokenizer.encode(core, add_special_tokens=False)[0]
                    ids.append(piece_of_core[core])
            wanted[(si, pos)] = sorted(set(ids))
    stats["rule_candidates_uncapped"] = sum(len(v) for d in rule_lists.values() for v in d.values())

    print(f"[MLM] che {stats['positions']:,} vị trí, top-{args.cap_mlm}…", flush=True)
    tick = time.time()
    slot_scores = mlm_slot_scores(mlm, tokenizer, scorer.sentences,
                                  positions_per_sentence, args.cap_mlm + args.cap_insert,
                                  wanted, args.mlm_batch)
    print(f"[MLM] xong {time.time() - tick:.0f}s", flush=True)

    survivor_bank: list[list[dict]] = []
    for si, sentence in enumerate(scorer.sentences):
        survivors: list[dict] = []
        for entry in pools[si]:
            pos, detect = entry["pos"], entry["detect"]
            token = sentence[pos]
            prefix, core, suffix = split_token_edges(token)
            lower = core.lower()
            candidates: dict[tuple[str, str | None], Candidate] = {}

            def add(candidate: Candidate) -> None:
                key = (candidate.kind, candidate.payload)
                if candidate.payload == token and candidate.kind == "replace":
                    return
                current = candidates.get(key)
                if current is None or candidate.model > current.model:
                    candidates[key] = candidate

            for tag, probability in entry["options"]:
                kind, payload = tag_to_edit(tag)
                add(Candidate("tag", kind, payload, math.log(max(probability, 1e-12))))
            slot = slot_scores[(si, pos)]
            for name in RULE_SOURCES:
                ranked = []
                for formed in rule_lists[(si, pos)][name]:
                    cand_core = split_token_edges(formed)[1].lower()
                    logp_mlm = slot["wanted"].get(piece_of_core.get(cand_core, -1))
                    if logp_mlm is None:
                        continue
                    model = logp_mlm + prior.logp(lower, cand_core) + math.log(max(detect, 1e-12))
                    ranked.append((model, formed, cand_core))
                ranked.sort(reverse=True)
                stats[f"source_{name}"] += min(len(ranked), args.cap_rule)
                for model, formed, _ in ranked[:args.cap_rule]:
                    add(Candidate(name, "replace", formed, model))
            mlm_kept = 0
            for piece, logp in slot["top"]:
                if mlm_kept >= args.cap_mlm:
                    break
                if "@@" in piece or not piece.isalpha() or piece.lower() == lower:
                    continue
                if piece.lower() not in sources.legal:
                    continue
                formed = RuleCandidates._form(prefix, piece.lower(), core, suffix)
                model = logp + prior.logp(lower, piece.lower()) + math.log(max(detect, 1e-12))
                add(Candidate("mlm_replace", "replace", formed, model))
                if mlm_kept < args.cap_insert:
                    add(Candidate("mlm_insert", "insert", piece.lower(), model))
                mlm_kept += 1
            if bigrams is not None:
                for cont, rank in bigrams.insertions(token, sentence, pos,
                                                     sources.legal, args.cap_insert):
                    model = (math.log(max(detect, 1e-12)) - math.log(rank)
                             + prior.log_floor)
                    add(Candidate("ngram_insert", "append", cont, model))
            if not candidates:
                continue
            keep_logp = math.log(max(entry["keep"], 1e-12))
            ranked = sorted(candidates.values(), key=lambda c: -(c.model - keep_logp))
            chosen = ranked[:args.pll_top]
            best_tag = next((c for c in ranked if c.source == "tag"), None)
            if args.keep_best_tag and best_tag is not None and best_tag not in chosen:
                chosen = [best_tag, *chosen][:args.pll_top + 1]
            for candidate in chosen:
                variant = tuple(apply_edit(list(sentence), pos, candidate.kind, candidate.payload))
                if variant == tuple(sentence):
                    continue
                candidate.variant = variant
                survivors.append({"pos": pos, "candidate": candidate})
                stats["survivors"] += 1
                stats[f"fired_pool_{candidate.source}"] += 1
        survivor_bank.append(survivors)

    # PLL cho câu gốc + mọi biến thể (Salazar mức token, PhoBERT)
    variants: list[tuple[str, ...]] = []
    originals: list[tuple[str, ...]] = []
    for si, sentence in enumerate(scorer.sentences):
        if not survivor_bank[si]:
            continue
        originals.append(tuple(sentence))
        for s in survivor_bank[si]:
            variants.append(s["candidate"].variant)
    unique_variants = list(dict.fromkeys(variants))
    print(f"[PLL] chấm {len(originals):,} câu gốc + {len(unique_variants):,} biến thể…",
          flush=True)
    tick = time.time()
    pll_orig = pll_scores(mlm, tokenizer, [list(t) for t in originals], device, args.pll_batch)
    pll_var = pll_scores(mlm, tokenizer, [list(t) for t in unique_variants], device, args.pll_batch)
    print(f"[PLL] xong {time.time() - tick:.0f}s", flush=True)
    pll_of_original = dict(zip(originals, pll_orig, strict=True))
    pll_bank = {**pll_of_original, **dict(zip(unique_variants, pll_var, strict=True))}
    stats["pll_originals"] = len(originals)
    stats["pll_variants"] = len(unique_variants)

    sentence_pools: list[SentencePool] = []
    for si, sentence in enumerate(scorer.sentences):
        positions = [{"pos": e["pos"], "keep": e["keep"], "detect": e["detect"]}
                     for e in pools[si]]
        sentence_pools.append(SentencePool(
            positions, survivor_bank[si], tuple(sentence)))
    return sentence_pools, {"config": pools_cfg, "stats": dict(stats),
                            "pll_bank": pll_bank,
                            "originals": originals, "unique_variants": unique_variants}


def predictions_for(pools: list[SentencePool], sentences, w1: float, margin: float,
                    use_pll: bool, pll_bank: dict) -> tuple[list[list[str]], dict]:
    fired_sources = Counter()
    n_fired = 0
    predictions = []
    for pool, sentence in zip(pools, sentences, strict=True):
        fired, _ = pool.fire(w1, margin, use_pll, pll_bank)
        tokens = list(sentence)
        for pos, candidate in sorted(fired, key=lambda item: -item[0]):
            tokens = apply_edit(tokens, pos, candidate.kind, candidate.payload)
            n_fired += 1
            fired_sources[candidate.source] += 1
        predictions.append(tokens)
    return predictions, {"n_fired": n_fired, "fired_sources": dict(fired_sources)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--inventory", type=Path, default=Path("data/vi/generated/syllable_inventory.json"))
    parser.add_argument("--spelling-train", type=Path, default=Path("data/vi/training/spelling_model/train.jsonl"))
    parser.add_argument("--wiki-expansion", type=Path, default=Path("data/vi/raw/wiki_expansion_train.jsonl"))
    parser.add_argument("--analysis", type=Path, default=Path("runs/vi/gector_select_diagnosis/select_error_analysis.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--mlm-batch", type=int, default=64)
    parser.add_argument("--pll-batch", type=int, default=96)
    parser.add_argument("--bart-batch", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tau-detect-pool", type=float, default=0.05)
    parser.add_argument("--tau-option", type=float, default=0.001)
    parser.add_argument("--cap-tag", type=int, default=5)
    parser.add_argument("--cap-rule", type=int, default=3)
    parser.add_argument("--cap-mlm", type=int, default=5)
    parser.add_argument("--cap-insert", type=int, default=3)
    parser.add_argument("--pll-top", type=int, default=4)
    parser.add_argument("--keep-best-tag", action="store_true", default=True)
    parser.add_argument("--no-keep-best-tag", dest="keep_best_tag", action="store_false")
    parser.add_argument("--weights", default="0,0.5,1,2,4")
    parser.add_argument("--margins", default="0,0.25,0.5,0.75,1,1.5")
    parser.add_argument("--skip-bartpho", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.mlm_batch, args.pll_batch) < 1 or args.limit < 0:
        parser.error("batch/threads dương, limit không âm")
    weights = [float(w) for w in args.weights.split(",")]
    margins = [float(m) for m in args.margins.split(",")]
    torch.set_num_threads(args.threads)
    started = time.time()

    select_path = args.spelling_dir / "select.jsonl"
    digest = sha256_of(select_path)
    select = read_rows(select_path)
    if args.limit:
        select = select[:args.limit]
    elif digest != SELECT_SHA256:
        raise SystemExit(f"SELECT không khớp snapshot đã khóa ({digest[:12]}…)")
    lock = json.loads(args.selection_lock.read_text(encoding="utf-8"))
    locked_f1 = lock["gector_tune"]["select"]["f1"]
    bmd_f1 = lock["bmd1905_tune"]["select"]["f1"]
    clean_limit = lock["gector_tune"]["wiki_clean_dev"]["n_changed"]

    tagger, meta = load_tagger(args.checkpoint_dir, args.device, args.batch_size)
    scorer = VsecScorer(select)
    print(f"[DATA] SELECT {len(select)} câu — prime vòng 0…", flush=True)
    tagger.prime(scorer.sentences)
    baseline = scorer.score(tagger.decode(scorer.sentences, LOCKED, MAX_ROUNDS))
    if not args.limit and (baseline["tp"], baseline["fp"], baseline["fn"]) != (482, 290, 1185):
        raise SystemExit(f"Baseline lệch khóa: {baseline['tp']}/{baseline['fp']}/{baseline['fn']}")
    print(f"[BASELINE] khóa 5 vòng: F1={baseline['f1']:.4f}", flush=True)

    print("[POOL] kho âm tiết + bảng nhầm lẫn + bigram…", flush=True)
    sources = RuleCandidates(args.inventory, args.spelling_train)
    train_pairs = [json.loads(line) for line in args.spelling_train.open(encoding="utf-8") if line.strip()]
    prior = ConfusionPrior(train_pairs)

    def index_texts():
        with args.spelling_train.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)["target"]
        with args.wiki_expansion.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)["text"]

    bigram = BigramContinuation(index_texts(), top_n=max(args.cap_insert, 3))

    tokenizer = AutoTokenizer.from_pretrained(PHOBERT, revision=PHOBERT_REVISION)
    mlm = AutoModelForMaskedLM.from_pretrained(PHOBERT, revision=PHOBERT_REVISION).to(args.device).eval()

    sentence_pools, pool_info = build_candidate_pools(
        scorer, tagger, sources, prior, bigram, mlm, tokenizer, torch.device(args.device), args)
    print(f"[POOL] {pool_info['stats']}", flush=True)

    # ---- guardrail câu sạch Wiki (43 câu, cùng đường ống, bank PLL riêng)
    clean = clean_dev_records(args.spelling_dir) if not args.limit else []
    clean_sentences = [tuple(tokenize(row["text"])) for row in clean]
    clean_scorer = None
    clean_pools: list[SentencePool] = []
    clean_bank: dict = {}
    if clean:
        clean_scorer = VsecScorer([{"text": row["text"], "target": row["target"],
                                    "noise_slots": row.get("noise_slots") or []} for row in clean])
        tagger.prime(clean_sentences)
        clean_pools, clean_info = build_candidate_pools(
            clean_scorer, tagger, sources, prior, bigram, mlm, tokenizer,
            torch.device(args.device), args)
        clean_bank = clean_info["pll_bank"]
        print(f"[CLEAN] {clean_info['stats'].get('survivors', 0)} ứng viên trên "
              f"{len(clean_sentences)} câu sạch", flush=True)

    # ---- quét w1/margin
    def sweep(pools, sentences, scorer_obj, use_pll, pll_bank, tag):
        grid = []
        for w1 in weights:
            for margin in margins:
                predictions, info = predictions_for(pools, sentences, w1, margin, use_pll, pll_bank)
                row = {"w1": w1, "margin": margin, "use_pll": use_pll, **info}
                if scorer_obj is not None:
                    row["select"] = scorer_obj.score(predictions)
                else:
                    row["n_changed"] = sum(tuple(p) != tuple(s) for p, s in zip(predictions, sentences, strict=True))
                grid.append(row)
        return {tag: grid}

    report: dict = {
        "run": "slot_selection",
        "select_sha256": digest,
        "checkpoint_sha256": sha256_of(args.checkpoint_dir / "model.pt"),
        "baseline_locked_5rounds": baseline,
        "locked_select_f1": locked_f1,
        "bmd1905_select_f1": bmd_f1,
        "clean_limit": clean_limit,
        "pool": pool_info["config"],
        "pool_stats": pool_info["stats"],
        "weights": weights,
        "margins": margins,
    }

    phobert_bank = pool_info["pll_bank"]
    report.update(sweep(sentence_pools, scorer.sentences, scorer, True, phobert_bank, "grid"))
    if clean_scorer:
        report["clean_grid"] = predictions_grid_clean(clean_pools, clean_sentences,
                                                      weights, margins, clean_bank)
    report.update(sweep(sentence_pools, scorer.sentences, scorer, False, phobert_bank,
                        "ablation_no_pll_grid"))

    # ---- chọn cấu hình theo guardrail
    clean_by_config = {(row["w1"], row["margin"]): row["n_changed"]
                       for row in report.get("clean_grid", [])}
    eligible = []
    for row in report["grid"]:
        changed = clean_by_config.get((row["w1"], row["margin"]), clean_limit)
        if changed <= clean_limit:
            eligible.append((row, changed))
    if not eligible:
        eligible = [(row, clean_by_config.get((row["w1"], row["margin"]), 999))
                    for row in report["grid"]]
    chosen, chosen_clean = max(eligible, key=lambda item: item[0]["select"]["f1"])
    report["chosen"] = {**chosen, "wiki_clean_changed": chosen_clean,
                        "beats_locked_f1": chosen["select"]["f1"] > locked_f1,
                        "beats_bmd1905_f1": chosen["select"]["f1"] >= bmd_f1}
    print(f"[CHOSEN] w1={chosen['w1']} margin={chosen['margin']} "
          f"F1={chosen['select']['f1']:.4f} clean={chosen_clean}/{len(clean_sentences)}", flush=True)

    # ---- ablation 2: BARTpho teacher-forced
    if not args.skip_bartpho:
        print("[BARTPHO] nạp BARTpho-syllable…", flush=True)
        btok = AutoTokenizer.from_pretrained(BARTPHO, revision=BARTPHO_REVISION)
        bmodel = AutoModelForSeq2SeqLM.from_pretrained(BARTPHO, revision=BARTPHO_REVISION).to(args.device).eval()
        originals = pool_info["originals"]
        unique_variants = pool_info["unique_variants"]
        all_sentences = [list(t) for t in originals] + [list(t) for t in unique_variants]
        tick = time.time()
        bpll = bartpho_pll_scores(bmodel, btok, all_sentences, args.bart_batch)
        print(f"[BARTPHO] chấm {len(all_sentences):,} câu xong {time.time() - tick:.0f}s", flush=True)
        bart_bank = dict(zip(originals + unique_variants, bpll, strict=True))
        report.update(sweep(sentence_pools, scorer.sentences, scorer, True, bart_bank,
                            "ablation_bartpho_pll_grid"))
        del bmodel
    # ablation 1: chọn từ grid no_pll theo cùng tiêu chí
    no_pll_best = max(report["ablation_no_pll_grid"], key=lambda r: r["select"]["f1"])
    report["ablation_no_pll_best"] = no_pll_best
    if "ablation_bartpho_pll_grid" in report:
        report["ablation_bartpho_pll_best"] = max(report["ablation_bartpho_pll_grid"],
                                                   key=lambda r: r["select"]["f1"])

    # ---- phân tích bucket của cấu hình chọn
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    category_map = {(s["para_id"], s["slot_index"]): s["category"]
                    for s in analysis["missed_slots"]}
    para_ids = [row["para_id"] for row in select]
    chosen_predictions, _ = predictions_for(sentence_pools, scorer.sentences,
                                           chosen["w1"], chosen["margin"], True,
                                           phobert_bank)
    by_bucket = defaultdict(lambda: {"gold": 0, "tp": 0})
    for si in range(len(select)):
        prediction = tuple(chosen_predictions[si])
        _, _, _, matched = _match_vsec_edits(scorer.sentences[si], prediction, scorer.slots[si])
        for j in range(len(scorer.slots[si])):
            category = category_map.get((para_ids[si], j), "tp")
            by_bucket[category]["gold"] += 1
            by_bucket[category]["tp"] += bool(matched & (1 << j))
    report["chosen_by_bucket"] = {name: {"gold": v["gold"], "tp": v["tp"],
                                         "recall": round(v["tp"] / max(v["gold"], 1), 4)}
                                  for name, v in sorted(by_bucket.items())}

    report["timings_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}", flush=True)


def predictions_grid_clean(pools, sentences, weights, margins, pll_bank):
    grid = []
    for w1 in weights:
        for margin in margins:
            predictions, info = predictions_for(pools, sentences, w1, margin, True, pll_bank)
            grid.append({"w1": w1, "margin": margin,
                         "n_changed": sum(tuple(p) != tuple(s)
                                         for p, s in zip(predictions, sentences, strict=True))})
    return grid


if __name__ == "__main__":
    main()
