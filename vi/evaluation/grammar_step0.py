"""Calibrate on Wiki TUNE, then evaluate a frozen LoRA candidate selector on VGEC."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Sequence

from common.manifest import write_json
from common.text_normalizer import normalize_generated
from vi.data import read_paragraphs_jsonl
from vi.evaluation.grammar_edits import rejection_reasons
from vi.evaluation.lora_vs_zeroshot import (
    BMD_MAX_TOKENS, DEFAULT_MODEL_ID, DEFAULT_REVISION, Seq2SeqBatchPredictor,
    _norm_compare, assert_not_final_or_locked, evaluate_clean_paragraphs,
    evaluate_tune_paragraphs, evaluate_vgec_decision, load_flagged_ids,
    load_tune_paragraph_cases, load_vgec_decision_jsonl, wilson_ci,
)

DEFAULT_SCALES = (1.0, 0.7, 0.5, 0.3)
DEFAULT_MARGINS = (-0.1, 0.0, 0.02, 0.05, 0.10, 0.20, 0.40)
DEFAULT_ADAPTER = "runs/vi/week2_lora/kaggle_r16/adapter"


def group_candidates(source: str, decoded: Sequence[str]) -> list[str]:
    """Preserve beam order and deduplicate normalized output for a single input."""
    candidates = []
    for raw in decoded:
        text = normalize_generated(raw, source)
        if text and not any(_norm_compare(text, other) for other in candidates):
            candidates.append(text)
    return candidates


class ScoredPredictor(Seq2SeqBatchPredictor):
    def __init__(self, *, top_k: int, length_penalty: float, **kwargs):
        super().__init__(**kwargs)
        self.top_k = top_k
        self.length_penalty = length_penalty
        if not self.adapter_path:
            raise ValueError("Step 0 requires a LoRA adapter")
        from peft.tuners.lora.layer import LoraLayer

        self.scales = [
            (layer, name, scale)
            for layer in self.model.modules() if isinstance(layer, LoraLayer)
            for name, scale in layer.scaling.items() if name in layer.active_adapters
        ]
        if not self.scales:
            raise ValueError("The checkpoint has no active LoRA layers")

    def set_scale(self, factor: float) -> None:
        for layer, name, scale in self.scales:
            layer.scaling[name] = scale * factor

    def _target_scores(self, batch, owners: list[int], targets: list[str]) -> list[float]:
        from torch.nn.functional import cross_entropy

        scores = []
        base = self.model.get_base_model()
        for start in range(0, len(targets), self.batch_size):
            end = start + self.batch_size
            indices = self.torch.tensor(owners[start:end], device=self.device)
            labels = self.tokenizer(
                text_target=targets[start:end], padding=True, return_tensors="pt",
            )
            target_ids = labels["input_ids"].to(self.device)
            mask = labels["attention_mask"].to(self.device).bool()
            loss_labels = target_ids.masked_fill(~mask, -100)
            decoder_ids = base.prepare_decoder_input_ids_from_labels(labels=loss_labels)
            logits = self.model(
                **{key: value.index_select(0, indices) for key, value in batch.items()},
                decoder_input_ids=decoder_ids,
                # The shifted decoder starts with a valid special token.
                decoder_attention_mask=mask,
                use_cache=False,
            ).logits
            losses = cross_entropy(
                logits.transpose(1, 2).float(), loss_labels, reduction="none", ignore_index=-100,
            )
            scores.extend((-losses.sum(dim=1) / mask.sum(dim=1)).tolist())
        return scores

    def score_many(
        self, texts: Sequence[str], ratio: float, *, progress: bool = True,
    ) -> list[dict[str, Any]]:
        if not texts:
            return []
        encoded = self.tokenizer(list(texts), truncation=False)["input_ids"]
        valid = sorted(
            (index for index, tokens in enumerate(encoded) if len(tokens) <= BMD_MAX_TOKENS),
            key=lambda index: len(encoded[index]),
        )
        rows = [
            {"source": text, "source_score": None, "candidates": [], "fallback": "too_long"}
            for text in texts
        ]
        with self.torch.inference_mode():
            for start in range(0, len(valid), self.batch_size):
                chunk = valid[start:start + self.batch_size]
                batch = self.tokenizer.pad(
                    {"input_ids": [encoded[index] for index in chunk]},
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model.generate(
                    **batch, num_beams=self.num_beams, num_return_sequences=self.top_k,
                    do_sample=False, no_repeat_ngram_size=0, length_penalty=self.length_penalty,
                    max_new_tokens=self.max_new_tokens,
                )
                decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                if len(decoded) != len(chunk) * self.top_k:
                    raise RuntimeError("Generation returned an unexpected number of candidates")
                targets, owners = [], []
                for offset, index in enumerate(chunk):
                    source = texts[index]
                    beams = decoded[offset * self.top_k:(offset + 1) * self.top_k]
                    candidates = group_candidates(source, beams)
                    group = [source] + [text for text in candidates if not _norm_compare(text, source)]
                    targets.extend(group)
                    owners.extend([offset] * len(group))
                    rows[index]["fallback"] = None if candidates else "empty_generation"
                    rows[index]["candidates"] = [
                        {"text": text, "rejected": rejection_reasons(source, text, ratio)}
                        for text in candidates
                    ]
                scores = iter(self._target_scores(batch, owners, targets))
                for index in chunk:
                    row = rows[index]
                    row["source_score"] = next(scores)
                    for candidate in row["candidates"]:
                        score = (row["source_score"] if _norm_compare(candidate["text"], row["source"])
                                 else next(scores))
                        candidate["score"] = score
                        candidate["margin"] = score - row["source_score"]
                if progress:
                    print(f"[step0] scored {start + len(chunk)}/{len(valid)} sentences", flush=True)
        return rows


def eligible_candidates(
    row: dict[str, Any], threshold: float | None,
) -> list[tuple[int, dict[str, Any]]]:
    if threshold is None:
        return []
    return [
        (rank, candidate)
        for rank, candidate in enumerate(row["candidates"])
        if not candidate["rejected"] and candidate["margin"] > threshold
        and not _norm_compare(candidate["text"], row["source"])
    ]


def select_text(row: dict[str, Any], threshold: float | None) -> str:
    best = max(eligible_candidates(row, threshold),
               key=lambda item: item[1]["margin"], default=None)
    return best[1]["text"] if best is not None else row["source"]


def oracle_coverage(records, rows, *, eligible_only: bool = False) -> dict[str, Any]:
    by_label = defaultdict(list)
    for rec, row in zip(records, rows, strict=True):
        if not rec.is_clean:
            by_label[str(rec.label)].append(any(
                _norm_compare(candidate["text"], ref)
                for candidate in row["candidates"]
                if not eligible_only or not candidate["rejected"]
                for ref in rec.references
            ))

    def summary(hits: list[bool]) -> dict[str, Any]:
        return {"n": len(hits), "exact_in_top_k": sum(hits), "ci95": wilson_ci(sum(hits), len(hits))}

    return {
        "overall": summary([hit for hits in by_label.values() for hit in hits]),
        "by_label": {label: summary(hits) for label, hits in sorted(by_label.items())},
    }


def _write_predictions(path: Path, rows, *, context, threshold, scale):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for row, tags in zip(rows, context, strict=True):
            stream.write(json.dumps({
                **tags, **row, "scale": scale, "margin_threshold": threshold,
                "selected": select_text(row, threshold),
            }, ensure_ascii=False, allow_nan=False) + "\n")


def _fingerprint(adapter: str) -> dict[str, str]:
    folder = Path(adapter)
    files = [folder / "adapter_config.json", *sorted(folder.glob("adapter_model.*"))]
    if len(files) < 2 or not files[0].is_file():
        raise FileNotFoundError(f"Missing adapter config or model weights in {folder}")
    for name in ("tokenizer_config.json", "sentencepiece.bpe.model", "dict.txt", "tokenizer.json"):
        if (folder / name).is_file():
            files.append(folder / name)
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in files}


def calibrate(args, predictor, settings):
    for path in (args.grammar, args.paragraphs):
        assert_not_final_or_locked(path)
    flagged = load_flagged_ids(args.grammar_overlap)
    grammar = read_paragraphs_jsonl(args.grammar)
    paragraphs = [rec for rec in read_paragraphs_jsonl(args.paragraphs) if rec.origin == "wiki_clean"]
    if args.limit:
        grammar, paragraphs = grammar[:args.limit], paragraphs[:args.limit]
    if not grammar or not paragraphs:
        raise ValueError("Wiki grammar and clean TUNE must both be non-empty")
    if any(rec.split != "tune" for rec in paragraphs):
        raise ValueError("Expected split=tune for wiki_clean calibration")
    grammar, cases = load_tune_paragraph_cases(grammar, flagged_ids=flagged)
    grammar_texts = [case.source for case in cases]
    clean_texts = [rec.text[s:e] for rec in paragraphs for s, e in rec.sent_spans]
    contexts = [
        {"set": "grammar_tune", "para_id": case.para_id, "sent_id": case.sent_id}
        for case in cases
    ] + [
        {"set": "wiki_clean", "para_id": rec.para_id, "sent_id": index}
        for rec in paragraphs for index, _ in enumerate(rec.sent_spans)
    ]
    base_clean = _baseline_predictions(predictor, clean_texts, use_adapter=False)
    base_clean_metrics = evaluate_clean_paragraphs(paragraphs, base_clean)["all"]
    clean_budget = math.floor(args.wiki_clean_max_paragraph_fp * len(paragraphs) + 1e-9)
    split = "non_overlap" if args.grammar_overlap else "all"
    grid = []
    for scale in args.scales:
        predictor.set_scale(scale)
        rows = predictor.score_many(grammar_texts + clean_texts, settings["max_edit_ratio"])
        for threshold in (*args.margins, None):
            outputs = [select_text(row, threshold) for row in rows]
            clean = evaluate_clean_paragraphs(paragraphs, outputs[len(cases):])["all"]
            grammar_metrics = evaluate_tune_paragraphs(grammar, cases, outputs[:len(cases)])[split]
            errors = grammar_metrics["error_sentences"]
            grid.append({
                "scale": scale, "margin_threshold": threshold,
                "grammar": errors, "wiki_clean": clean,
            })
        scale_results = [result for result in grid if result["scale"] == scale]
        calibrated = _choose_configuration(scale_results, clean_budget)
        _write_predictions(
            args.output / "calibration_candidates.jsonl", rows,
            context=contexts, threshold=calibrated["margin_threshold"], scale=scale,
        )

    chosen = _choose_configuration(grid, clean_budget)
    write_json(args.output / "selection.json", {
        "settings": settings,
        "adapter_fingerprint": _fingerprint(args.adapter_path),
        "selection": chosen,
        "wiki_clean_zero_shot": base_clean_metrics,
        "wiki_clean_max_paragraph_fp": args.wiki_clean_max_paragraph_fp,
        "wiki_clean_max_changed_paragraphs": clean_budget,
        "wiki_grammar_subset": split, "smoke": bool(args.limit),
    })
    write_json(args.output / "calibration_grid.json", grid)


def _choose_configuration(grid, clean_budget):
    eligible = [
        result for result in grid
        if result["wiki_clean"]["paragraphs_changed"] <= clean_budget
        and (result["grammar"].get("edit_precision") or 0.0) >= 0.70
    ]
    if not eligible:
        return next(result for result in grid if result["margin_threshold"] is None)
    return max(eligible, key=lambda result: (
        result["grammar"].get("exact_gold", 0),
        result["grammar"].get("edit_recall") or 0.0,
        -result["wiki_clean"]["paragraphs_changed"],
    ))


def _baseline_predictions(predictor, texts, *, use_adapter: bool):
    from contextlib import nullcontext

    beams = predictor.num_beams
    predictor.num_beams = 4
    try:
        with nullcontext() if use_adapter else predictor.model.disable_adapter():
            predictions, _ = predictor.predict_many(texts)
            return predictions
    finally:
        predictor.num_beams = beams


def decide(args, predictor, frozen):
    records = load_vgec_decision_jsonl(args.vgec)
    if not records or not any(rec.is_clean for rec in records) or all(rec.is_clean for rec in records):
        raise ValueError("VGEC decision must contain clean and error records")
    if args.limit:
        # Keep examples from each label in a tiny smoke run.
        seen = defaultdict(int)
        sampled = []
        for rec in records:
            if seen[rec.label] < args.limit:
                sampled.append(rec)
                seen[rec.label] += 1
        records = sampled
    texts = [rec.text for rec in records]
    zero_shot = _baseline_predictions(predictor, texts, use_adapter=False)
    predictor.set_scale(1.0)
    top1 = _baseline_predictions(predictor, texts, use_adapter=True)
    choice = frozen["selection"]
    predictor.set_scale(choice["scale"])
    rows = predictor.score_many(texts, frozen["settings"]["max_edit_ratio"])
    threshold = choice["margin_threshold"]
    predictions = [select_text(row, threshold) for row in rows]
    _write_predictions(
        args.output / "decision_candidates.jsonl", rows, threshold=threshold, scale=choice["scale"],
        context=[{"record_id": rec.record_id, "label": rec.label} for rec in records],
    )
    zero_metrics = evaluate_vgec_decision(records, zero_shot)
    top1_metrics = evaluate_vgec_decision(records, top1)
    selected_metrics = evaluate_vgec_decision(records, predictions)
    write_json(args.output / "decision_report.json", {
        "selection": choice, "smoke": bool(args.limit or frozen["smoke"]),
        "zero_shot": zero_metrics, "lora_week2_top1": top1_metrics,
        "top_k_oracle": oracle_coverage(records, rows),
        "top_k_after_hard_filter_oracle": oracle_coverage(records, rows, eligible_only=True),
        "selected": selected_metrics,
        "wiki_grammar_subset": frozen["wiki_grammar_subset"],
        "wiki_clean_zero_shot": frozen["wiki_clean_zero_shot"],
        "wiki_clean_max_paragraph_fp": frozen.get("wiki_clean_max_paragraph_fp"),
        "wiki_clean_max_changed_paragraphs": frozen.get("wiki_clean_max_changed_paragraphs"),
    })
    print(json.dumps({
        "exact_gain_over_zero_shot": selected_metrics["errors_overall"]["exact_gold"]
        - zero_metrics["errors_overall"]["exact_gold"],
        "edit_precision": selected_metrics["errors_overall"]["edit_precision"],
        "clean_fp_count": selected_metrics["clean_label_0"]["changed"],
        "clean_count": selected_metrics["clean_label_0"]["n"],
    }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("calibrate", "decide"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--adapter-path", default=DEFAULT_ADAPTER)
        sub.add_argument("--output", type=Path, required=True, help="New output directory")
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        sub.add_argument("--batch-size", type=int, default=4)
        sub.add_argument("--local-files-only", action="store_true")
        sub.add_argument("--limit", type=int, help="Smoke only, limit paragraphs or VGEC rows per label")
    calibration = subparsers.choices["calibrate"]
    calibration.add_argument("--grammar", default="data_vi/wiki_grammar_tune.jsonl")
    calibration.add_argument("--paragraphs", default="data_vi/paragraphs_tune.jsonl")
    calibration.add_argument("--grammar-overlap", help="Week 2 overlap report for non-overlap metrics")
    calibration.add_argument("--wiki-clean-max-paragraph-fp", type=float, default=0.06,
                             help="Absolute fraction of Wiki clean paragraphs allowed to change")
    calibration.add_argument("--model-path", default=DEFAULT_MODEL_ID)
    calibration.add_argument("--revision", default=DEFAULT_REVISION)
    calibration.add_argument("--top-k", type=int, default=5)
    calibration.add_argument("--num-beams", type=int, default=5)
    calibration.add_argument("--length-penalty", type=float, default=1.0)
    calibration.add_argument("--max-new-tokens", type=int, default=128)
    calibration.add_argument("--max-edit-ratio", type=float, default=0.15)
    calibration.add_argument("--scales", nargs="+", type=float, default=DEFAULT_SCALES)
    calibration.add_argument("--margins", nargs="+", type=float, default=DEFAULT_MARGINS)
    decision = subparsers.choices["decide"]
    decision.add_argument("--selection", type=Path, required=True)
    decision.add_argument("--vgec", default="data_vi/vgec_probe_decision.jsonl")

    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and smoke limit must be positive")
    fingerprint = _fingerprint(args.adapter_path)
    if args.command == "calibrate":
        if not 0 <= args.wiki_clean_max_paragraph_fp <= 1:
            parser.error("Expected --wiki-clean-max-paragraph-fp in [0, 1]")
        if not 2 <= args.top_k <= args.num_beams or not 0 < args.max_edit_ratio <= 1:
            parser.error("Expected 2 <= top-k <= num-beams and max-edit-ratio in (0, 1]")
        if (args.max_new_tokens < 1 or not math.isfinite(args.length_penalty)
                or any(not 0 <= scale <= 1 for scale in args.scales)
                or any(not math.isfinite(margin) for margin in args.margins)
                or len(set(args.scales)) != len(args.scales)):
            parser.error("Provide distinct scales in [0, 1], finite penalties/margins and a positive generation limit")
        settings = {key: getattr(args, key) for key in (
            "model_path", "revision", "top_k", "num_beams", "length_penalty",
            "max_new_tokens", "max_edit_ratio",
        )}
    else:
        assert_not_final_or_locked(args.selection)
        assert_not_final_or_locked(args.vgec)
        frozen = json.loads(args.selection.read_text(encoding="utf-8"))
        if frozen["adapter_fingerprint"] != fingerprint:
            parser.error("Adapter differs from calibration")
        if frozen["smoke"] and args.limit is None:
            parser.error("A smoke calibration cannot be used for a full decision run")
        settings = frozen["settings"]
    args.output.mkdir(parents=True, exist_ok=False)
    predictor = ScoredPredictor(
        **{key: value for key, value in settings.items() if key != "max_edit_ratio"},
        adapter_path=args.adapter_path, device=args.device, batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    if args.command == "calibrate":
        calibrate(args, predictor, settings)
    else:
        decide(args, predictor, frozen)


if __name__ == "__main__":
    main()
