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
        --checkpoint-dir checkpoints/vi/gector_followup/keep_0p5 \
        --output runs/vi/gector_diagnosis/topk_pool_select.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from vi.data.gector_tags import KEEP, MAX_ROUNDS, apply_labels
from vi.data.syllable_inventory import VN_LETTERS, load_inventory
from vi.data.vsec_style_noise import build_confusion_table, split_token_edges
from vi.evaluation.calibrate_gector import Thresholds, load_tagger, read_jsonl
from vi.evaluation.fn_source_coverage import STANDARD_CONF, strip_tone as full_strip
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


# ---------------------------------------- bước 1 doc: trần oracle mở rộng
class RuleCandidates:
    """Ứng viên quy tắc cho token nguồn, lọc qua kho âm tiết — mục 2.1 doc.

    skeleton  — cùng khung chữ (bỏ thanh + dấu phụ), lấy từ kho âm tiết;
    confusion — bảng 1.855 cặp VSEC train đảo chiều + cặp phụ âm đầu chuẩn;
    edit1     — thay/xoá/chèn 1 ký tự trên core, lọc qua kho;
    copy_case — chép token đổi hoa/thường.
    Mọi ứng viên gắn lại dấu câu dính mép + chép khối hoa của token nguồn.
    """

    def __init__(self, inventory_path: Path, spelling_train: Path) -> None:
        data = load_inventory(inventory_path)
        self.legal: set[str] = data["syllables"]
        self.stripped: dict[str, list[str]] = defaultdict(list)
        for syllable in self.legal:
            self.stripped[full_strip(syllable)].append(syllable)
        pairs = [json.loads(line) for line in
                 spelling_train.open(encoding="utf-8") if line.strip()]
        reverse: dict[str, set[str]] = defaultdict(set)
        for correct, wrongs in build_confusion_table(pairs).items():
            for wrong in wrongs:
                reverse[wrong].add(correct)
        self.reverse = reverse
        self.alphabet = sorted(VN_LETTERS)
        self._cache: dict[str, dict[str, list[str]]] = {}

    @staticmethod
    def _form(prefix: str, candidate: str, core: str, suffix: str) -> str:
        if core.isupper() and len(core) > 1:
            form = candidate.upper()
        elif core[:1].isupper():
            form = candidate.capitalize()
        else:
            form = candidate
        return prefix + form + suffix

    def for_token(self, token: str) -> dict[str, list[str]]:
        if token in self._cache:
            return self._cache[token]
        prefix, core, suffix = split_token_edges(token)
        lower = core.lower()
        out: dict[str, list[str]] = {"skeleton": [], "confusion": [],
                                     "edit1": [], "copy_case": []}
        for candidate in self.stripped.get(full_strip(lower), ()):
            if candidate != lower:
                out["skeleton"].append(self._form(prefix, candidate, core, suffix))
        confusions = set(self.reverse.get(lower, ()))
        for head_a, head_b in STANDARD_CONF:
            for source_head, target_head in ((head_a, head_b), (head_b, head_a)):
                if lower.startswith(source_head) and len(lower) > len(source_head):
                    confusions.add(target_head + lower[len(source_head):])
        for candidate in sorted(confusions):
            if candidate != lower and candidate in self.legal:
                out["confusion"].append(self._form(prefix, candidate, core, suffix))
        seen = {lower}
        for i in range(len(lower)):
            for letter in self.alphabet:
                if letter != lower[i]:
                    candidate = lower[:i] + letter + lower[i + 1:]
                    if candidate not in seen and candidate in self.legal:
                        seen.add(candidate)
                        out["edit1"].append(self._form(prefix, candidate, core, suffix))
            candidate = lower[:i] + lower[i + 1:]
            if candidate not in seen and candidate in self.legal:
                seen.add(candidate)
                out["edit1"].append(self._form(prefix, candidate, core, suffix))
        for i in range(len(lower) + 1):
            for letter in self.alphabet:
                candidate = lower[:i] + letter + lower[i:]
                if candidate not in seen and candidate in self.legal:
                    seen.add(candidate)
                    out["edit1"].append(self._form(prefix, candidate, core, suffix))
        for variant in (core.lower(), core.capitalize(), core.upper()):
            formed = prefix + variant + suffix
            if formed != token:
                out["copy_case"].append(formed)
        self._cache[token] = out
        return out


@torch.inference_mode()
def mlm_slot_topk(mlm, tokenizer, sentences, positions_per_sentence, top_n: int,
                  batch_size: int) -> dict[tuple[int, int], list[tuple[str, float]]]:
    """Top-k PhoBERT khi che trọn token tại vị trí — dùng cho cả thay và chèn."""
    mask_id, bos, eos, pad = (tokenizer.mask_token_id, tokenizer.bos_token_id,
                              tokenizer.eos_token_id, tokenizer.pad_token_id)
    encode_cache: dict[str, list[int]] = {}

    def encode(token: str) -> list[int]:
        if token not in encode_cache:
            encode_cache[token] = tokenizer.encode(token, add_special_tokens=False)
        return encode_cache[token]

    jobs: list[tuple[int, int, list[int], int]] = []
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
    results: dict[tuple[int, int], list[tuple[str, float]]] = {}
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
            results[(si, pos)] = list(zip(pieces, top.values.tolist()))
    return results


class BigramContinuation:
    """N-gram tiếp nối cho slot thiếu — doc mục 2.2: hậu tố thường gặp của
    tiền ngữ cảnh. Index bigram dựng từ nguồn train-only."""

    def __init__(self, texts, top_n: int = 20) -> None:
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for text in texts:
            tokens = text.split()
            for left, right in zip(tokens, tokens[1:]):
                key = split_token_edges(left)[1].lower()
                cont = split_token_edges(right)[1].lower()
                if key and cont:
                    self.counts[key][cont] += 1
        self._top = {key: [token for token, _ in counter.most_common(top_n)]
                     for key, counter in self.counts.items()}

    def insertions(self, anchor: str, sentence: tuple[str, ...], pos: int,
                   legal: set[str], top_n: int = 20) -> list[tuple[str, int]]:
        key = split_token_edges(anchor)[1].lower()
        next_core = (split_token_edges(sentence[pos + 1])[1].lower()
                     if pos + 1 < len(sentence) else None)
        out = []
        for rank, cont in enumerate(self._top.get(key, ())[:top_n], 1):
            if cont not in legal or cont == key or cont == next_core:
                continue
            out.append((cont, rank))
        return out


def build_extended_plans(scorer: VsecScorer, pools: list[list[dict]],
                        sources: RuleCandidates, ks: list[int],
                        mlm=None, tokenizer=None, mlm_batch: int = 24,
                        bigrams: BigramContinuation | None = None,
                        ) -> dict[str, list[tuple[int, list[str], int]]]:
    """{nguồn: [(chỉ số câu, token ứng viên, rank)]} — rank để quét k."""
    max_k = max(ks)
    plans: dict[str, list[tuple[int, list[str], int]]] = defaultdict(list)
    for si, (sentence, pool) in enumerate(zip(scorer.sentences, pools, strict=True)):
        for entry in pool:
            pos, token = entry["pos"], sentence[entry["pos"]]
            for rank, (tag, _p) in enumerate(entry["options"][:max_k], 1):
                labels = [KEEP] * len(sentence)
                labels[pos] = tag
                variant = apply_labels(list(sentence), labels)
                if variant != list(sentence):
                    plans["tag"].append((si, variant, rank))
            for name, replacements in sources.for_token(token).items():
                for replacement in replacements:
                    variant = list(sentence)
                    variant[pos] = replacement
                    if variant != list(sentence):
                        plans[name].append((si, variant, 1))
            if bigrams is not None:
                for cont, rank in bigrams.insertions(token, sentence, pos,
                                                     sources.legal, max_k):
                    variant = list(sentence)
                    variant[pos:pos + 1] = [token, cont]
                    if variant != list(sentence):
                        plans["ngram_insert"].append((si, variant, rank))
    if mlm is not None:
        positions = [[entry["pos"] for entry in pool] for pool in pools]
        print(f"[MLM] che {sum(len(p) for p in positions):,} vị trí, "
              f"top-{max_k}…", flush=True)
        topk = mlm_slot_topk(mlm, tokenizer, scorer.sentences, positions, max_k, mlm_batch)
        for (si, pos), pieces in topk.items():
            sentence = scorer.sentences[si]
            token = sentence[pos]
            prefix, core, suffix = split_token_edges(token)
            for rank, (piece, _p) in enumerate(pieces, 1):
                if "@@" in piece or not piece.isalpha():
                    continue
                candidate_core = piece.lower()
                if candidate_core == core.lower() or candidate_core not in sources.legal:
                    continue
                formed = RuleCandidates._form(prefix, candidate_core, core, suffix)
                variant = list(sentence)
                variant[pos] = formed
                if variant != list(sentence):
                    plans["mlm_replace"].append((si, variant, rank))
                inserted = list(sentence[:pos]) + [piece] + list(sentence[pos:])
                if inserted != list(sentence):
                    plans["mlm_insert"].append((si, inserted, rank))
    return plans


def extended_oracle(scorer: VsecScorer, records: list[dict],
                    plans: dict[str, list[tuple[int, list[str], int]]],
                    category_map: dict[tuple[str, int], str], ks: list[int]) -> dict:
    """Trần hợp nhất: gold nằm trong pool của từng nguồn và hợp lại, bỏ mọi cổng."""
    para_ids = [record["para_id"] for record in records]
    slot_categories = [
        [category_map.get((para_ids[si], k), "tp") for k in range(len(slots))]
        for si, slots in enumerate(scorer.slots)
    ]
    bucket_totals: dict[str, int] = defaultdict(int)
    for categories in slot_categories:
        for category in categories:
            bucket_totals[category] += 1
    n_sentences = len(scorer.sentences)

    def union(*bit_sets: list[list[int]]) -> list[int]:
        out = [0] * n_sentences
        for bits in bit_sets:
            for i, value in enumerate(bits):
                out[i] |= value
        return out

    def bits_ranked(entries, thresholds: list[int]) -> dict[int, list[int]]:
        """Mỗi ứng viên chấm đúng một lần; snapshot bits tại từng ngưỡng rank."""
        ordered = sorted(entries, key=lambda entry: entry[2])
        result: dict[int, list[int]] = {}
        running = [0] * n_sentences
        idx = 0
        for k in sorted(thresholds):
            while idx < len(ordered) and ordered[idx][2] <= k:
                si, variant, _ = ordered[idx]
                _, _, _, matched = _match_vsec_edits(
                    scorer.sentences[si], tuple(variant), scorer.slots[si])
                running[si] |= matched
                idx += 1
            result[k] = list(running)
        return result

    bitsets: dict[str, list[int]] = {}
    if "tag" in plans:
        for k, bits in bits_ranked(plans["tag"], ks).items():
            bitsets[f"tag_k{k}"] = bits
    if "mlm_replace" in plans:
        for k, bits in bits_ranked(plans["mlm_replace"], ks).items():
            bitsets[f"mlm_replace_k{k}"] = bits
    if "mlm_insert" in plans:
        for k, bits in bits_ranked(plans["mlm_insert"], ks).items():
            bitsets[f"mlm_insert_k{k}"] = bits
    if "ngram_insert" in plans:
        for k, bits in bits_ranked(plans["ngram_insert"], ks).items():
            bitsets[f"ngram_insert_k{k}"] = bits
    for name in ("skeleton", "confusion", "edit1", "copy_case"):
        if name in plans:
            bitsets[name] = bits_ranked(plans[name], [1])[1]
    rule_sets = [bitsets[name] for name in
                 ("skeleton", "confusion", "edit1", "copy_case") if name in bitsets]
    if rule_sets:
        bitsets["rules"] = union(*rule_sets)
    members = [bits for name, bits in bitsets.items()
               if name.startswith(("tag_k", "mlm_replace_k", "mlm_insert_k",
                                   "ngram_insert_k"))]
    members.append(bitsets.get("rules", [0] * n_sentences))
    bitsets["combined_all"] = union(*members)

    def covered(bits: list[int]) -> int:
        return sum(bin(value).count("1") for value in bits)

    def report(name: str, bits: list[int]) -> dict:
        by_bucket: dict[str, int] = defaultdict(int)
        for si, value in enumerate(bits):
            for k, category in enumerate(slot_categories[si]):
                if value & (1 << k):
                    by_bucket[category] += 1
        return {"covered": covered(bits),
                "gold_slots": sum(bucket_totals.values()),
                "ratio": round(covered(bits) / max(sum(bucket_totals.values()), 1), 4),
                "by_bucket": dict(sorted(by_bucket.items()))}

    out = {"gold_slots": sum(bucket_totals.values()),
           "bucket_totals": dict(sorted(bucket_totals.items())),
           "n_candidates": {name: len(entries) for name, entries in plans.items()},
           "per_source": {name: report(name, bits) for name, bits in bitsets.items()}}
    ceiling = out["per_source"]["combined_all"]["ratio"]
    out["gate"] = {
        "ceiling": ceiling,
        "decision": ("tier3" if ceiling >= 0.70
                     else "more_sources" if ceiling >= 0.60 else "stop"),
        "reference_top5_tag_only": 0.5525,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo pool top-k GECToR trên SELECT")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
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
    parser.add_argument("--extended", action="store_true",
                        help="bước 1 docs/vi/fill_fix_candidates.md: trần oracle mở rộng")
    parser.add_argument("--inventory", type=Path,
                        default=Path("data/vi/generated/syllable_inventory.json"))
    parser.add_argument("--spelling-train", type=Path,
                        default=Path("data/vi/training/spelling_model/train.jsonl"))
    parser.add_argument("--analysis", type=Path,
                        default=Path("runs/vi/gector_select_diagnosis/select_error_analysis.json"))
    parser.add_argument("--skip-mlm", action="store_true")
    parser.add_argument("--ks", default="5,10,20")
    parser.add_argument("--wiki-expansion", type=Path,
                        default=Path("data/vi/raw/wiki_expansion_train.jsonl"))
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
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

    if args.extended:
        print("[EXT] dựng nguồn quy tắc từ kho âm tiết + bảng nhầm lẫn…", flush=True)
        sources = RuleCandidates(args.inventory, args.spelling_train)

        def index_texts():
            with args.spelling_train.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)["target"]
            with args.wiki_expansion.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)["text"]

        print("[EXT] dựng index bigram tiếp nối (train-only)…", flush=True)
        bigrams = BigramContinuation(index_texts(), top_n=max(ks))
        ext_pools = [build_pool(tagger.scores[sentence], args.tau_detect_pool,
                                args.tau_option, max(ks))
                     for sentence in scorer.sentences]
        mlm = tokenizer = None
        if not args.skip_mlm:
            tokenizer = AutoTokenizer.from_pretrained(PHOBERT, revision=PHOBERT_REVISION)
            mlm = AutoModelForMaskedLM.from_pretrained(
                PHOBERT, revision=PHOBERT_REVISION).to(args.device).eval()
        plans_ext = build_extended_plans(scorer, ext_pools, sources, ks,
                                         mlm, tokenizer, args.pll_batch, bigrams)
        analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
        category_map = {(s["para_id"], s["slot_index"]): s["category"]
                        for s in analysis["missed_slots"]}
        print(f"[EXT] {sum(len(v) for v in plans_ext.values()):,} ứng viên — chấm trần…",
              flush=True)
        report["extended_pool"] = extended_oracle(scorer, select, plans_ext,
                                                  category_map, ks)
        for name, row in report["extended_pool"]["per_source"].items():
            print(f"[EXT] {name:18s} trần={row['ratio']:.4f} "
                  f"({row['covered']}/{row['gold_slots']})", flush=True)
        print(f"[EXT] GATE trần hợp nhất={report['extended_pool']['gate']['ceiling']:.4f} "
              f"→ {report['extended_pool']['gate']['decision']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}", flush=True)


if __name__ == "__main__":
    main()
