"""Compare zero-shot bmd1905-v2 against zero-shot + LoRA on identical inputs.

Evaluates both systems with identical beam search and I.4.3 normalization on:
1. 20-sentence diagnostic probe (``grammar_probe_20.jsonl``) — report only, never tune.
2. TUNE grammar paragraphs (``wiki_grammar_tune.jsonl``), split by template
   (``G1/G2/G3/G6a/G6b``) with both ``all`` and ``non_overlap`` views.
3. Real-error VGEC decision split (``vgec_probe_decision.jsonl``), reporting
   absolute counts, Wilson 95% CIs, multi-ref exact match, and nearest-ref edit P/R.
4. Clean prose control (``wiki_clean`` in ``paragraphs_tune.jsonl`` + VGEC ``label=0``).

Strictly blocks FINAL splits, hold-out G4/G5 templates in TUNE, and ``vgec_probe_locked.jsonl``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from common.invariants import check_invariants
from common.manifest import make_manifest, write_json
from common.paragraph_merger import merge_sentence_spans
from common.text_normalizer import normalize_generated, normalize_nfc
from vi.data import ParagraphRecord, read_paragraphs_jsonl
from vi.data.gector_tags import tokenize
from vi.data.spelling_dataset import rebuild_clean_text
from vi.data.vgec_loader import VGEC_ERROR_TYPE_NAMES, VGECRecord
from vi.evaluation.slot_metrics import _edit_distance, token_edits
from vi.evaluation.zero_shot_probe import load_probe

DEFAULT_MODEL_ID = "bmd1905/vietnamese-correction-v2"
DEFAULT_REVISION = "a3d342348d39d87622aa58aabd07de38ade8c17b"
BMD_MAX_TOKENS = 512
HOLDOUT_TEMPLATES = frozenset({"G4", "G5"})


# ---------------------------------------------------------------------------
# Guardrails & statistical helpers
# ---------------------------------------------------------------------------


def assert_not_final_or_locked(path: str | Path) -> None:
    """Reject FINAL or locked-probe file paths before reading any evaluation input."""
    low = str(path).lower().replace("\\", "/")
    if "final" in low or "vgec_probe_locked" in low:
        raise ValueError(f"Refusing to evaluate on FINAL/locked input path: {path}")


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """Return 95% Wilson score confidence interval ``(low, high)`` or ``None`` if total==0."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - margin, 4)), min(1.0, round(center + margin, 4)))


def _norm_compare(a: str, b: str) -> bool:
    return " ".join(normalize_nfc(a).casefold().split()) == " ".join(normalize_nfc(b).casefold().split())


def nearest_reference(prediction: str, references: Sequence[str]) -> str:
    """Select the reference with minimum token edit distance to ``prediction``.

    Ties are broken deterministically in favor of the earliest reference in ``references``.
    """
    if not references:
        raise ValueError("references must be non-empty")
    pred_toks = tokenize(normalize_nfc(prediction), "keep")
    best_ref = references[0]
    best_dist = _edit_distance(pred_toks, tokenize(normalize_nfc(best_ref), "keep"))
    for ref in references[1:]:
        dist = _edit_distance(pred_toks, tokenize(normalize_nfc(ref), "keep"))
        if dist < best_dist:
            best_dist = dist
            best_ref = ref
    return best_ref


def compute_edit_counts(source: str, prediction: str, target: str) -> tuple[int, int, int]:
    """Return token-level ``(tp, fp, fn)`` edits between ``source -> prediction`` and ``source -> target``."""
    src_toks = tokenize(normalize_nfc(source), "keep")
    pred_toks = tokenize(normalize_nfc(prediction), "keep")
    tgt_toks = tokenize(normalize_nfc(target), "keep")
    pred_edits = token_edits(src_toks, pred_toks)
    gold_edits = token_edits(src_toks, tgt_toks)
    tp = len(pred_edits & gold_edits)
    fp = len(pred_edits - gold_edits)
    fn = len(gold_edits - pred_edits)
    return tp, fp, fn


def _aggregate_edit_metrics(
    items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}
    unchanged = sum(1 for item in items if item["unchanged"])
    changed = n - unchanged
    exact_gold = sum(1 for item in items if item["exact_gold"])
    tp = sum(item["tp"] for item in items)
    fp = sum(item["fp"] for item in items)
    fn = sum(item["fn"] for item in items)
    repaired = sum(1 for item in items if item.get("repaired_error_span"))

    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {
        "n": n,
        "changed": changed,
        "unchanged": unchanged,
        "unchanged_rate": round(unchanged / n, 4),
        "exact_gold": exact_gold,
        "exact_gold_rate": round(exact_gold / n, 4),
        "exact_gold_ci95": wilson_ci(exact_gold, n),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "edit_precision": round(prec, 4) if prec is not None else None,
        "edit_recall": round(rec, 4) if rec is not None else None,
        "edit_f1": round(f1, 4) if f1 is not None else None,
        "repaired_error_span": repaired,
        "repaired_error_span_rate": round(repaired / n, 4),
    }


# ---------------------------------------------------------------------------
# Dataset loaders & sentence projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TuneSentenceCase:
    """Single sentence inside a TUNE paragraph with projected slots and gold text."""

    para_id: str
    sent_id: int
    source: str
    gold: str
    templates: tuple[str, ...]
    is_clean: bool
    is_non_overlap: bool


def load_tune_paragraph_cases(
    records: Sequence[ParagraphRecord],
    *,
    flagged_ids: set[str] | None = None,
    forbid_holdout: bool = True,
) -> tuple[list[ParagraphRecord], list[TuneSentenceCase]]:
    """Validate TUNE records and project paragraph-level ``noise_slots`` onto sentences."""
    flagged = flagged_ids or set()
    kept_records: list[ParagraphRecord] = []
    sentence_cases: list[TuneSentenceCase] = []

    for rec in records:
        if rec.split != "tune":
            raise ValueError(f"Expected split='tune', got {rec.split!r} in {rec.para_id}")
        if forbid_holdout and "holdout" in rec.origin.lower():
            raise ValueError(f"Hold-out origin found in TUNE record {rec.para_id}: {rec.origin}")
        for slot in rec.noise_slots:
            if forbid_holdout and slot.template in HOLDOUT_TEMPLATES:
                raise ValueError(
                    f"Hold-out template {slot.template!r} found in TUNE record {rec.para_id}"
                )

        kept_records.append(rec)
        is_non_overlap = rec.para_id not in flagged
        for sent_id, (s_start, s_end) in enumerate(rec.sent_spans):
            sent_text = rec.text[s_start:s_end]
            local_slots: list[dict[str, Any]] = []
            tmpls: list[str] = []
            for slot in rec.noise_slots:
                sl_start, sl_end = slot.pos
                if sl_start >= s_start and sl_end <= s_end:
                    local_slots.append(
                        {"pos": [sl_start - s_start, sl_end - s_start], "gold": slot.gold}
                    )
                    tmpls.append(slot.template)

            gold_text = rebuild_clean_text(sent_text, local_slots) if local_slots else sent_text
            sentence_cases.append(
                TuneSentenceCase(
                    para_id=rec.para_id,
                    sent_id=sent_id,
                    source=sent_text,
                    gold=gold_text,
                    templates=tuple(dict.fromkeys(tmpls)),
                    is_clean=(len(local_slots) == 0),
                    is_non_overlap=is_non_overlap,
                )
            )

    return kept_records, sentence_cases


def load_vgec_decision_jsonl(path: str | Path) -> list[VGECRecord]:
    """Load ``data_vi/vgec_probe_decision.jsonl`` into ``VGECRecord`` objects."""
    assert_not_final_or_locked(path)
    records: list[VGECRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            para_id = str(obj.get("para_id", f"vgec_{idx:05d}"))
            rec_id = int(para_id.split("_")[-1]) if "_" in para_id else idx
            records.append(
                VGECRecord(
                    record_id=rec_id,
                    text=normalize_nfc(str(obj["text"])),
                    label=int(obj["label"]),
                    references=[normalize_nfc(str(r)) for r in obj.get("references", [])],
                )
            )
    return records


def load_flagged_ids(overlap_report_path: str | Path | None) -> set[str]:
    """Read ``flagged_ids`` from an overlap audit JSON report if provided."""
    if overlap_report_path is None:
        return set()
    p = Path(overlap_report_path)
    if not p.exists():
        raise FileNotFoundError(f"Overlap report not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return set(data.get("flagged_ids", []))


# ---------------------------------------------------------------------------
# Batched predictor (zero-shot and zero-shot + LoRA)
# ---------------------------------------------------------------------------


class Seq2SeqBatchPredictor:
    """Deterministic batched seq2seq predictor with >512-token guard and I.4.3 normalization."""

    def __init__(
        self,
        *,
        model_path: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_REVISION,
        adapter_path: str | Path | None = None,
        device: str = "cpu",
        num_beams: int = 4,
        max_new_tokens: int = 128,
        batch_size: int = 16,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.adapter_path = str(adapter_path) if adapter_path else None

        tok_src = str(adapter_path) if adapter_path and (Path(adapter_path) / "tokenizer_config.json").exists() else model_path
        tok_rev = None if tok_src != model_path else revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_src, revision=tok_rev, local_files_only=local_files_only
        )
        base = AutoModelForSeq2SeqLM.from_pretrained(
            model_path, revision=revision, local_files_only=local_files_only
        )
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False)
        else:
            model = base
        self.model = model.to(self.device).eval()

    def predict_many(self, texts: Sequence[str]) -> tuple[list[str], dict[str, int]]:
        """Predict corrections for ``texts``, keeping >512-token or empty outputs unchanged."""
        results = list(texts)
        too_long = 0
        empty_fallback = 0

        encoded_all = self.tokenizer(list(texts), truncation=False)["input_ids"]
        valid_indices = [i for i, ids in enumerate(encoded_all) if len(ids) <= BMD_MAX_TOKENS]
        # Length-sort buckets minimize CPU/GPU padding waste while preserving exact output indices
        valid_indices.sort(key=lambda i: len(encoded_all[i]))
        too_long = len(texts) - len(valid_indices)

        with self.torch.inference_mode():
            total_valid = len(valid_indices)
            for start in range(0, total_valid, self.batch_size):
                chunk_idx = valid_indices[start : start + self.batch_size]
                batch = self.tokenizer.pad(
                    {"input_ids": [encoded_all[i] for i in chunk_idx]},
                    padding=True,
                    return_tensors="pt",
                )
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model.generate(
                    **batch,
                    num_beams=self.num_beams,
                    num_return_sequences=1,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    length_penalty=1.0,
                )
                decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                for idx, raw_out in zip(chunk_idx, decoded, strict=True):
                    if not raw_out.strip():
                        empty_fallback += 1
                        continue
                    norm_out = normalize_generated(raw_out, texts[idx])
                    if not norm_out.strip():
                        empty_fallback += 1
                        continue
                    results[idx] = norm_out
                done = min(total_valid, start + self.batch_size)
                print(
                    f"[predict adapter={bool(self.adapter_path)}] {done}/{total_valid}",
                    flush=True,
                )

        return results, {"too_long_fallback": too_long, "empty_fallback": empty_fallback}


# ---------------------------------------------------------------------------
# Evaluation logic (pure Python, testable without loading models)
# ---------------------------------------------------------------------------


def evaluate_probe_predictions(
    rows: Sequence[dict[str, Any]],
    predictions: Sequence[str],
) -> dict[str, Any]:
    """Evaluate 20-sentence diagnostic probe predictions (report-only)."""
    details = []
    for row, pred in zip(rows, predictions, strict=True):
        tp, fp, fn = compute_edit_counts(row["source"], pred, row["gold"])
        details.append(
            {
                "id": row["id"],
                "template": row["template"],
                "source": row["source"],
                "gold": row["gold"],
                "prediction": pred,
                "unchanged": pred == row["source"],
                "exact_gold": _norm_compare(pred, row["gold"]),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "repaired_error_span": tp > 0,
            }
        )
    by_tmpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in details:
        by_tmpl[item["template"]].append(item)
    return {
        "overall": _aggregate_edit_metrics(details),
        "by_template": {t: _aggregate_edit_metrics(v) for t, v in sorted(by_tmpl.items())},
        "details": details,
    }


def evaluate_tune_paragraphs(
    records: Sequence[ParagraphRecord],
    sentence_cases: Sequence[TuneSentenceCase],
    sentence_predictions: Sequence[str],
) -> dict[str, Any]:
    """Evaluate TUNE grammar paragraphs with merger/invariants + All/Non-overlap splits."""
    # 1. Verify paragraph merging & invariants (fallback per-sentence if replacement splits sentence)
    preds_by_para: dict[str, list[str]] = defaultdict(list)
    for case, pred in zip(sentence_cases, sentence_predictions, strict=True):
        preds_by_para[case.para_id].append(pred)

    merged_ok = 0
    invariant_fallbacks = 0
    for rec in records:
        repls = list(preds_by_para[rec.para_id])
        try:
            merged = merge_sentence_spans(rec.text, rec.sent_spans, repls)
            check_invariants(rec.text, rec.sent_spans, repls, merged)
            merged_ok += 1
        except (ValueError, AssertionError):
            # Greedily keep only sentence edits that preserve full-paragraph merger invariants
            safe_repls = [rec.text[s:e] for s, e in rec.sent_spans]
            for i, cand in enumerate(repls):
                if cand == safe_repls[i]:
                    continue
                trial = list(safe_repls)
                trial[i] = cand
                try:
                    trial_merged = merge_sentence_spans(rec.text, rec.sent_spans, trial)
                    check_invariants(rec.text, rec.sent_spans, trial, trial_merged)
                    safe_repls = trial
                except (ValueError, AssertionError):
                    invariant_fallbacks += 1
            merged = merge_sentence_spans(rec.text, rec.sent_spans, safe_repls)
            check_invariants(rec.text, rec.sent_spans, safe_repls, merged)
            preds_by_para[rec.para_id] = safe_repls

    # 2. Score at sentence level using invariant-safe paragraph replacements
    scored_items: list[dict[str, Any]] = []
    for case in sentence_cases:
        pred = preds_by_para[case.para_id][case.sent_id]
        tp, fp, fn = compute_edit_counts(case.source, pred, case.gold)
        scored_items.append(
            {
                "para_id": case.para_id,
                "sent_id": case.sent_id,
                "source": case.source,
                "gold": case.gold,
                "prediction": pred,
                "templates": case.templates,
                "is_clean": case.is_clean,
                "is_non_overlap": case.is_non_overlap,
                "unchanged": pred == case.source,
                "exact_gold": _norm_compare(pred, case.gold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "repaired_error_span": tp > 0 if not case.is_clean else False,
            }
        )

    def _summarize_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
        err_items = [x for x in items if not x["is_clean"]]
        clean_items = [x for x in items if x["is_clean"]]
        clean_broken = sum(1 for x in clean_items if not x["unchanged"])
        by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in err_items:
            for tmpl in x["templates"]:
                by_template[tmpl].append(x)
        return {
            "error_sentences": _aggregate_edit_metrics(err_items),
            "by_template": {t: _aggregate_edit_metrics(v) for t, v in sorted(by_template.items())},
            "clean_sentences_in_tune": {
                "n": len(clean_items),
                "broken": clean_broken,
                "broken_rate": round(clean_broken / len(clean_items), 4) if clean_items else None,
                "ci95": wilson_ci(clean_broken, len(clean_items)),
            },
        }

    return {
        "paragraphs_checked": len(records),
        "paragraphs_merged_first_pass": merged_ok,
        "sentence_invariant_fallbacks": invariant_fallbacks,
        "all": _summarize_subset(scored_items),
        "non_overlap": _summarize_subset([x for x in scored_items if x["is_non_overlap"]]),
        "items": scored_items,
    }


def evaluate_vgec_decision(
    records: Sequence[VGECRecord],
    predictions: Sequence[str],
) -> dict[str, Any]:
    """Evaluate VGEC decision sentences (clean label=0 + real error labels 1-4)."""
    clean_items: list[dict[str, Any]] = []
    error_items: list[dict[str, Any]] = []
    by_label: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for rec, pred in zip(records, predictions, strict=True):
        if rec.is_clean:
            changed = not _norm_compare(pred, rec.text)
            clean_items.append(
                {
                    "para_id": f"vgec_{rec.record_id:05d}",
                    "label": rec.label,
                    "label_name": VGEC_ERROR_TYPE_NAMES.get(rec.label, str(rec.label)),
                    "source": rec.text,
                    "prediction": pred,
                    "changed": changed,
                }
            )
        else:
            ref = nearest_reference(pred, rec.references)
            tp, fp, fn = compute_edit_counts(rec.text, pred, ref)
            exact_any = any(_norm_compare(pred, r) for r in rec.references)
            item = {
                "para_id": f"vgec_{rec.record_id:05d}",
                "label": rec.label,
                "label_name": VGEC_ERROR_TYPE_NAMES.get(rec.label, str(rec.label)),
                "source": rec.text,
                "nearest_ref": ref,
                "references": rec.references,
                "prediction": pred,
                "unchanged": pred == rec.text,
                "exact_gold": exact_any,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "repaired_error_span": tp > 0,
            }
            error_items.append(item)
            by_label[rec.label].append(item)

    clean_changed = sum(1 for x in clean_items if x["changed"])
    return {
        "clean_label_0": {
            "n": len(clean_items),
            "changed": clean_changed,
            "fp_changed_rate": round(clean_changed / len(clean_items), 4) if clean_items else None,
            "ci95": wilson_ci(clean_changed, len(clean_items)),
        },
        "errors_overall": _aggregate_edit_metrics(error_items),
        "errors_by_label": {
            str(lbl): {
                "label_name": VGEC_ERROR_TYPE_NAMES.get(lbl, str(lbl)),
                **_aggregate_edit_metrics(items),
            }
            for lbl, items in sorted(by_label.items())
        },
        "clean_items": clean_items,
        "error_items": error_items,
    }


def evaluate_clean_paragraphs(
    records: Sequence[ParagraphRecord],
    sentence_predictions: Sequence[str],
    *,
    flagged_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Measure clean-prose over-correction at paragraph & sentence levels (All vs Non-overlap)."""
    flagged = flagged_ids or set()
    cursor = 0
    para_rows: list[dict[str, Any]] = []
    sent_rows: list[dict[str, Any]] = []

    for rec in records:
        n_sents = len(rec.sent_spans)
        preds = list(sentence_predictions[cursor : cursor + n_sents])
        cursor += n_sents
        is_non_overlap = rec.para_id not in flagged

        para_changed = False
        for sent_id, ((s, e), pred) in enumerate(zip(rec.sent_spans, preds)):
            orig = rec.text[s:e]
            changed = not _norm_compare(pred, orig)
            if changed:
                para_changed = True
            sent_rows.append(
                {
                    "para_id": rec.para_id,
                    "sent_id": sent_id,
                    "source": orig,
                    "prediction": pred,
                    "changed": changed,
                    "is_non_overlap": is_non_overlap,
                }
            )
        para_rows.append(
            {
                "para_id": rec.para_id,
                "changed": para_changed,
                "is_non_overlap": is_non_overlap,
            }
        )

    def _summarize(p_list: list[dict[str, Any]], s_list: list[dict[str, Any]]) -> dict[str, Any]:
        p_changed = sum(1 for x in p_list if x["changed"])
        s_changed = sum(1 for x in s_list if x["changed"])
        return {
            "n_paragraphs": len(p_list),
            "paragraphs_changed": p_changed,
            "paragraph_fp_rate": round(p_changed / len(p_list), 4) if p_list else None,
            "paragraph_ci95": wilson_ci(p_changed, len(p_list)),
            "n_sentences": len(s_list),
            "sentences_changed": s_changed,
            "sentence_fp_rate": round(s_changed / len(s_list), 4) if s_list else None,
            "sentence_ci95": wilson_ci(s_changed, len(s_list)),
        }

    return {
        "all": _summarize(para_rows, sent_rows),
        "non_overlap": _summarize(
            [x for x in para_rows if x["is_non_overlap"]],
            [x for x in sent_rows if x["is_non_overlap"]],
        ),
        "sentence_items": sent_rows,
    }


def select_manual_audit_samples(
    *,
    tune_items: Sequence[dict[str, Any]],
    vgec_error_items: Sequence[dict[str, Any]],
    vgec_clean_items: Sequence[dict[str, Any]],
    wiki_clean_sent_items: Sequence[dict[str, Any]],
    zero_shot_tune_preds: Sequence[str] | None = None,
    min_samples: int = 30,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample >=30 changed LoRA cases stratified by source/template + clean FPs (empty verdict)."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()

    def _add(sample: dict[str, Any]) -> None:
        key = (sample["source_set"], sample["para_id"], int(sample.get("sent_id", 0)))
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(sample)

    # 1. Include ALL clean-sentence false positives (up to 30 total) and record exact count
    clean_fps: list[dict[str, Any]] = []
    for item in vgec_clean_items:
        if item["changed"]:
            clean_fps.append(
                {
                    "source_set": "vgec_clean_label_0",
                    "stratum": "clean_fp",
                    "para_id": item["para_id"],
                    "sent_id": 0,
                    "source": item["source"],
                    "gold": item["source"],
                    "prediction": item["prediction"],
                    "manual_verdict": "",
                    "manual_note": "",
                }
            )
    for item in wiki_clean_sent_items:
        if item["changed"]:
            clean_fps.append(
                {
                    "source_set": "wiki_clean",
                    "stratum": "clean_fp",
                    "para_id": item["para_id"],
                    "sent_id": item["sent_id"],
                    "source": item["source"],
                    "gold": item["source"],
                    "prediction": item["prediction"],
                    "manual_verdict": "",
                    "manual_note": "",
                }
            )

    clean_fps_capped = list(clean_fps)
    if len(clean_fps_capped) > 30:
        rng.shuffle(clean_fps_capped)
        clean_fps_capped = clean_fps_capped[:30]
    for s in clean_fps_capped:
        _add(s)

    # 2. Changed VGEC error cases stratified by label
    vgec_by_lbl: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in vgec_error_items:
        if not item["unchanged"]:
            vgec_by_lbl[item["label"]].append(item)
    for lbl in sorted(vgec_by_lbl):
        bucket = list(vgec_by_lbl[lbl])
        rng.shuffle(bucket)
        for item in bucket[:3]:
            _add(
                {
                    "source_set": "vgec_probe_decision",
                    "stratum": f"label_{lbl}_{item['label_name']}",
                    "para_id": item["para_id"],
                    "sent_id": 0,
                    "source": item["source"],
                    "gold": " | ".join(item["references"]),
                    "prediction": item["prediction"],
                    "manual_verdict": "",
                    "manual_note": "",
                }
            )

    # 3. Changed TUNE cases stratified by template (preferring cases different from zero-shot)
    tune_by_tmpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(tune_items):
        if not item["unchanged"]:
            diff_zs = (
                zero_shot_tune_preds is not None and item["prediction"] != zero_shot_tune_preds[idx]
            )
            enriched = {**item, "_diff_zs": diff_zs}
            for tmpl in item["templates"] or ("clean_in_tune",):
                tune_by_tmpl[tmpl].append(enriched)

    for tmpl in sorted(tune_by_tmpl):
        bucket = list(tune_by_tmpl[tmpl])
        rng.shuffle(bucket)
        bucket.sort(key=lambda x: not x["_diff_zs"])
        for item in bucket[:3]:
            _add(
                {
                    "source_set": "wiki_grammar_tune",
                    "stratum": tmpl,
                    "para_id": item["para_id"],
                    "sent_id": item["sent_id"],
                    "source": item["source"],
                    "gold": item["gold"],
                    "prediction": item["prediction"],
                    "manual_verdict": "",
                    "manual_note": "",
                }
            )

    # 4. Top up to >= min_samples from remaining changed VGEC & TUNE items if needed
    if len(selected) < min_samples:
        pool_extra: list[dict[str, Any]] = []
        for item in vgec_error_items:
            if not item["unchanged"]:
                pool_extra.append(
                    {
                        "source_set": "vgec_probe_decision",
                        "stratum": f"label_{item['label']}_{item['label_name']}",
                        "para_id": item["para_id"],
                        "sent_id": 0,
                        "source": item["source"],
                        "gold": " | ".join(item["references"]),
                        "prediction": item["prediction"],
                        "manual_verdict": "",
                        "manual_note": "",
                    }
                )
        for item in tune_items:
            if not item["unchanged"]:
                pool_extra.append(
                    {
                        "source_set": "wiki_grammar_tune",
                        "stratum": ",".join(item["templates"]) or "clean_in_tune",
                        "para_id": item["para_id"],
                        "sent_id": item["sent_id"],
                        "source": item["source"],
                        "gold": item["gold"],
                        "prediction": item["prediction"],
                        "manual_verdict": "",
                        "manual_note": "",
                    }
                )
        rng.shuffle(pool_extra)
        for s in pool_extra:
            if len(selected) >= min_samples:
                break
            _add(s)

    stats = {
        "total_clean_fp": len(clean_fps),
        "included_clean_fp": len(clean_fps_capped),
        "total_selected": len(selected),
    }
    return selected, stats


def _run_system_on_all_sets(
    predict_fn: Callable[[Sequence[str]], tuple[list[str], dict[str, int]]],
    *,
    probe_rows: Sequence[dict[str, Any]],
    tune_records: Sequence[ParagraphRecord],
    tune_cases: Sequence[TuneSentenceCase],
    vgec_records: Sequence[VGECRecord],
    clean_records: Sequence[ParagraphRecord],
    clean_flagged_ids: set[str],
) -> dict[str, Any]:
    probe_preds, probe_fb = predict_fn([r["source"] for r in probe_rows])
    tune_preds, tune_fb = predict_fn([c.source for c in tune_cases])
    vgec_preds, vgec_fb = predict_fn([r.text for r in vgec_records])
    clean_sents = [r.text[s:e] for r in clean_records for s, e in r.sent_spans]
    clean_preds, clean_fb = predict_fn(clean_sents)

    return {
        "probe_20": evaluate_probe_predictions(probe_rows, probe_preds),
        "wiki_grammar_tune": evaluate_tune_paragraphs(tune_records, tune_cases, tune_preds),
        "vgec_probe_decision": evaluate_vgec_decision(vgec_records, vgec_preds),
        "wiki_clean": evaluate_clean_paragraphs(
            clean_records, clean_preds, flagged_ids=clean_flagged_ids
        ),
        "fallbacks": {
            "probe_20": probe_fb,
            "wiki_grammar_tune": tune_fb,
            "vgec_probe_decision": vgec_fb,
            "wiki_clean": clean_fb,
        },
        "_raw_tune_preds": tune_preds,
    }


def _strip_heavy_fields(sys_report: dict[str, Any]) -> dict[str, Any]:
    return {
        "probe_20": {k: v for k, v in sys_report["probe_20"].items() if k != "details"},
        "wiki_grammar_tune": {
            k: v for k, v in sys_report["wiki_grammar_tune"].items() if k != "items"
        },
        "vgec_probe_decision": {
            k: v
            for k, v in sys_report["vgec_probe_decision"].items()
            if k not in {"clean_items", "error_items"}
        },
        "wiki_clean": {k: v for k, v in sys_report["wiki_clean"].items() if k != "sentence_items"},
        "fallbacks": sys_report["fallbacks"],
    }


def run_comparison(
    *,
    adapter_path: str | Path,
    output_dir: str | Path,
    model_path: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    probe_path: str | Path = "data_vi/fixtures/grammar_probe_20.jsonl",
    tune_grammar_path: str | Path = "data_vi/wiki_grammar_tune.jsonl",
    vgec_decision_path: str | Path = "data_vi/vgec_probe_decision.jsonl",
    tune_paragraphs_path: str | Path = "data_vi/paragraphs_tune.jsonl",
    grammar_overlap_path: str | Path | None = "runs/vi/week2_lora/overlap_wiki_grammar_tune.json",
    clean_overlap_path: str | Path | None = "runs/vi/week2_lora/overlap_wiki_clean_tune.json",
    num_beams: int = 4,
    max_new_tokens: int = 128,
    batch_size: int = 16,
    device: str = "cpu",
    seed: int = 42,
    local_files_only: bool = False,
    max_tune_paragraphs: int | None = None,
    max_clean_paragraphs: int | None = None,
    max_vgec: int | None = None,
) -> dict[str, Any]:
    """Run zero-shot vs zero-shot+LoRA on the exact same datasets and write reports + manifest."""
    import torch

    for p in (probe_path, tune_grammar_path, vgec_decision_path, tune_paragraphs_path):
        assert_not_final_or_locked(p)

    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    probe_rows = load_probe(probe_path)
    raw_tune_recs = read_paragraphs_jsonl(tune_grammar_path)
    if max_tune_paragraphs is not None:
        raw_tune_recs = raw_tune_recs[:max_tune_paragraphs]
    gram_flagged = load_flagged_ids(grammar_overlap_path)
    tune_records, tune_cases = load_tune_paragraph_cases(
        raw_tune_recs, flagged_ids=gram_flagged, forbid_holdout=True
    )

    vgec_records = load_vgec_decision_jsonl(vgec_decision_path)
    if max_vgec is not None:
        vgec_records = vgec_records[:max_vgec]

    clean_records = [
        r for r in read_paragraphs_jsonl(tune_paragraphs_path) if r.origin == "wiki_clean"
    ]
    if max_clean_paragraphs is not None:
        clean_records = clean_records[:max_clean_paragraphs]
    clean_flagged = load_flagged_ids(clean_overlap_path)

    t0 = time.perf_counter()
    zs_pred = Seq2SeqBatchPredictor(
        model_path=model_path,
        revision=revision,
        adapter_path=None,
        device=device,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        local_files_only=local_files_only,
    )
    zs_res = _run_system_on_all_sets(
        zs_pred.predict_many,
        probe_rows=probe_rows,
        tune_records=tune_records,
        tune_cases=tune_cases,
        vgec_records=vgec_records,
        clean_records=clean_records,
        clean_flagged_ids=clean_flagged,
    )

    lora_pred = Seq2SeqBatchPredictor(
        model_path=model_path,
        revision=revision,
        adapter_path=adapter_path,
        device=device,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        local_files_only=local_files_only,
    )
    lora_res = _run_system_on_all_sets(
        lora_pred.predict_many,
        probe_rows=probe_rows,
        tune_records=tune_records,
        tune_cases=tune_cases,
        vgec_records=vgec_records,
        clean_records=clean_records,
        clean_flagged_ids=clean_flagged,
    )

    audit_samples, audit_stats = select_manual_audit_samples(
        tune_items=lora_res["wiki_grammar_tune"]["items"],
        vgec_error_items=lora_res["vgec_probe_decision"]["error_items"],
        vgec_clean_items=lora_res["vgec_probe_decision"]["clean_items"],
        wiki_clean_sent_items=lora_res["wiki_clean"]["sentence_items"],
        zero_shot_tune_preds=zs_res["_raw_tune_preds"],
        min_samples=30,
        seed=seed,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manual_audit_samples.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in audit_samples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "zero_shot": _strip_heavy_fields(zs_res),
        "zero_shot_plus_lora": _strip_heavy_fields(lora_res),
        "manual_audit_stats": audit_stats,
        "holdout_note": "G4 and G5 exist only in FINAL and were NOT evaluated in this Week-2 run.",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    write_json(out / "comparison_report.json", summary)

    manifest = make_manifest(
        run="vi_week2_lora_vs_zeroshot",
        seed=seed,
        inputs=[str(probe_path), str(tune_grammar_path), str(vgec_decision_path), str(tune_paragraphs_path)],
        models={
            model_path: {
                "revision": revision,
                "path": str(adapter_path),
                "tokenizer_revision": revision,
            }
        },
        config={
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "device": device,
            "normalization": "I.4.3",
            "max_tune_paragraphs": max_tune_paragraphs,
            "max_clean_paragraphs": max_clean_paragraphs,
            "max_vgec": max_vgec,
        },
    )
    for pkg in ("peft", "accelerate"):
        try:
            manifest["libraries"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(out / "eval_manifest.json", manifest)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", default="runs/vi/week2_lora/eval")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--probe-path", default="data_vi/fixtures/grammar_probe_20.jsonl")
    parser.add_argument("--tune-grammar-path", default="data_vi/wiki_grammar_tune.jsonl")
    parser.add_argument("--vgec-decision-path", default="data_vi/vgec_probe_decision.jsonl")
    parser.add_argument("--tune-paragraphs-path", default="data_vi/paragraphs_tune.jsonl")
    parser.add_argument("--grammar-overlap-path", default="runs/vi/week2_lora/overlap_wiki_grammar_tune.json")
    parser.add_argument("--clean-overlap-path", default="runs/vi/week2_lora/overlap_wiki_clean_tune.json")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-tune-paragraphs", type=int, default=None)
    parser.add_argument("--max-clean-paragraphs", type=int, default=None)
    parser.add_argument("--max-vgec", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_comparison(
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        model_path=args.model_path,
        revision=args.revision,
        probe_path=args.probe_path,
        tune_grammar_path=args.tune_grammar_path,
        vgec_decision_path=args.vgec_decision_path,
        tune_paragraphs_path=args.tune_paragraphs_path,
        grammar_overlap_path=args.grammar_overlap_path,
        clean_overlap_path=args.clean_overlap_path,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        local_files_only=args.local_files_only,
        max_tune_paragraphs=args.max_tune_paragraphs,
        max_clean_paragraphs=args.max_clean_paragraphs,
        max_vgec=args.max_vgec,
    )
    print(json.dumps({"elapsed_sec": summary["elapsed_sec"], "manual_audit_stats": summary["manual_audit_stats"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
