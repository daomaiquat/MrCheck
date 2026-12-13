"""Score immutable, already saved predictions using the repository VSEC scorer."""
from itertools import product
from pathlib import Path
import json

from vi.data.gector_tags import tokenize
from vi.evaluation.slot_metrics import VsecScorer
from .contracts import (SNAPSHOTS, code_hashes, index_rows, journal, load_inputs,
                        now, read_rows, row_id, sha256, write_json, write_rows)


def exact_multiref(gold, prediction):
    """Token equality to any legal combination of nonoverlapping character refs.

    The handoff's SentenceOracle module does not exist in this checkout. This
    implements its exact-match contract directly, including no-op alternatives
    and several character slots within one whitespace token.
    """
    expected = tuple(tokenize(prediction, "keep"))
    slots = sorted(gold["noise_slots"], key=lambda s: s["pos"])
    pieces, choices, cursor = [], [], 0
    for slot in slots:
        start, end = slot["pos"]
        if not 0 <= cursor <= start <= end <= len(gold["text"]):
            raise ValueError("Invalid/overlapping gold character slots")
        pieces.append(gold["text"][cursor:start])
        choices.append(tuple(dict.fromkeys([slot["gold"], *(slot.get("gold_alts") or [])])))
        cursor = end
    pieces.append(gold["text"][cursor:])
    for refs in product(*choices):
        target = "".join(piece + ref for piece, ref in zip(pieces, refs)) + pieces[-1]
        if tuple(tokenize(target, "keep")) == expected:
            return True
    return False


def score_rows(gold_rows, prediction_rows):
    gold_by_id, predictions = index_rows(gold_rows), index_rows(prediction_rows)
    if set(predictions) != set(gold_by_id):
        raise ValueError("Missing or extra prediction IDs")
    aligned = []
    for gold in gold_rows:
        predicted = predictions[row_id(gold)]
        if predicted["text"] != gold["text"]:
            raise ValueError(f"Prediction source text mismatch: {row_id(gold)}")
        if not isinstance(predicted.get("prediction"), str) or not predicted["prediction"].strip():
            raise ValueError("Saved prediction must be a nonempty string (fallback included)")
        aligned.append(predicted)
    scorer = VsecScorer(gold_rows, punct_mode="keep")
    tokens = [tokenize(p["prediction"], "keep") for p in aligned]
    metrics = scorer.score(tokens)
    metrics["n_exact_primary"] = metrics.pop("n_exact")
    metrics["n_changed_tokens"] = metrics.pop("n_changed")
    metrics["n_changed"] = sum(p["prediction"] != g["text"] for g, p in zip(gold_rows, aligned, strict=True))
    per_sentence = []
    for i, (gold, predicted) in enumerate(zip(gold_rows, aligned, strict=True)):
        tp, fp, fn, matched = scorer._matches[(i, tuple(tokens[i]))]
        exact = exact_multiref(gold, predicted["prediction"])
        per_sentence.append({**predicted, "tp": tp, "fp": fp, "fn": fn,
            "exact_primary": tuple(tokens[i]) == scorer.targets[i], "exact_multiref": exact,
            "changed": predicted["prediction"] != gold["text"],
            "changed_tokens": tuple(tokens[i]) != scorer.sentences[i],
            "target": gold["target"], "noise_slots": gold["noise_slots"],
            "matched_slot_bits": matched})
    metrics["n_exact_multiref"] = sum(p["exact_multiref"] for p in per_sentence)
    denominator = 1.25 * metrics["tp"] + .25 * metrics["fn"] + metrics["fp"]
    metrics["f0.5"] = 1.25 * metrics["tp"] / denominator if denominator else 0.
    n = len(gold_rows)
    for key in ("exact_primary", "exact_multiref"):
        metrics[key + "_rate"] = metrics["n_" + key] / n
    metrics["change_rate"] = metrics["n_changed"] / n
    metrics["gold_slots"] = sum(len(g["noise_slots"]) for g in gold_rows)
    clean = [row for row in per_sentence if not row["noise_slots"]]
    metrics["n_clean"] = len(clean)
    metrics["clean_change_rate"] = sum(row["changed"] for row in clean) / len(clean) if clean else None
    metrics["clean_note"] = "No clean sentences; clean-change behavior not measured" if not clean else "Measured on unannotated sentences"
    return metrics, per_sentence


def analysis_text(manifest, report, per_sentence):
    metrics, spec = report["metrics"], manifest["model"]
    lines = [f"# {spec['model_id']} — {report['scope']} {report['split'].upper()}", "",
        f"Source: {spec['source_url']}", f"Revision: `{spec['revision']}`; license: {spec['license']}.",
        "", "## Configuration and measured results", "",
        f"N={metrics['n_sentences']}; TP/FP/FN={metrics['tp']}/{metrics['fp']}/{metrics['fn']}; "
        f"P={metrics['precision']:.6f}; R={metrics['recall']:.6f}; "
        f"F0.5={metrics['f0.5']:.6f}; F1={metrics['f1']:.6f}.",
        f"Primary exact={metrics['n_exact_primary']}/{metrics['n_sentences']}; "
        f"multi-reference exact={metrics['n_exact_multiref']}/{metrics['n_sentences']}; "
        f"changed={metrics['n_changed']}/{metrics['n_sentences']}.",
        f"Device={manifest['device']}, dtype={manifest['dtype']}, batch=1, seed=7; "
        f"generation/preprocessing limits are frozen in manifest.json. Status counts: {manifest['counts']}.",
        f"Inference seconds={manifest['timing']['inference_seconds']:.3f}; "
        f"throughput={manifest['timing']['sentences_per_second']:.3f} sentences/s. "
        "Latency includes tokenize/generate/decode and excludes warm-up/model loading.",
        "", "## Evidence and limits", "",
        "Success examples are exact multi-reference outputs; failure examples are all other outputs. "
        "First ten in snapshot order are shown for each group; these examples are not group-level statistics.",
        "Clean-change rate is not measured when the snapshot contains no clean sentences. "
        "Training-data overlap has not been ruled out. SELECT results do not establish quality on "
        "OCR, teencode, document layouts or multi-sentence grammar without representative labelled data."]
    for label, exact in (("Successful examples", True), ("Failure examples", False)):
        selected = [row for row in per_sentence if row["exact_multiref"] == exact][:10]
        lines += ["", f"## {label} ({len(selected)} shown)", ""]
        if not selected:
            lines += ["No examples in this run."]
        for row in selected:
            lines += [f"- ID `{row['para_id']}:{row['sent_idx']}`; TP/FP/FN="
                f"{row['tp']}/{row['fp']}/{row['fn']}; status={row['status']}",
                "  - Input: " + json.dumps(row["text"], ensure_ascii=False),
                "  - Prediction: " + json.dumps(row["prediction"], ensure_ascii=False),
                "  - Primary target: " + json.dumps(row["target"], ensure_ascii=False),
                "  - References: " + json.dumps(row["noise_slots"], ensure_ascii=False)]
    lines += ["", "## Interpretation", "",
        "This is a six-input integration smoke, not a full SELECT benchmark. "
        "There is not enough evidence to rank models or conclude strengths by error category."
        if manifest["limit"] else
        "This full SELECT run measures the frozen top-1 configuration. Per-sentence outputs and "
        "references support further review; semantic preservation and training overlap require separate audits.", ""]
    return "\n".join(lines)


def evaluate(run, gold):
    out = Path(run)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "predictions_saved":
        raise ValueError("Scoring requires saved predictions; do not score incomplete/reused runs")
    split = manifest["split"]
    predictions_path = out / f"{split}.predictions.jsonl"
    if sha256(predictions_path) != manifest["predictions_sha256"]:
        raise ValueError("Saved predictions changed before scoring")
    # Verify snapshot IDs/text and inference code provenance BEFORE opening gold.
    inputs = load_inputs(manifest["input_path"], split, manifest["limit"])
    predictions = read_rows(predictions_path)
    reference = index_rows(inputs)
    if set(index_rows(predictions)) != set(reference) or len(predictions) != manifest["n"]:
        raise ValueError("Saved predictions do not cover every input ID exactly once")
    if any(p["text"] != reference[row_id(p)]["text"] for p in predictions):
        raise ValueError("Saved prediction input text differs from the input snapshot")
    digest = sha256(gold)
    if digest != SNAPSHOTS[split]["gold"]:
        raise ValueError("Wrong gold snapshot SHA256")
    gold_all = read_rows(gold)
    gold_index = index_rows(gold_all)
    # Even a smoke must match the full locked input/gold ID universe.
    all_inputs = load_inputs(manifest["input_path"], split, 0)
    if set(gold_index) != set(index_rows(all_inputs)):
        raise ValueError("Input and gold snapshot ID universes differ")
    if any(gold_index[row_id(row)]["text"] != row["text"] for row in all_inputs):
        raise ValueError("Input and gold snapshot source text differs")
    gold_rows = [gold_index[row_id(row)] for row in inputs]
    metrics, per_sentence = score_rows(gold_rows, predictions)
    report = {"split": split, "scope": manifest["scope"], "limit": manifest["limit"],
        "model_id": manifest["model"]["model_id"], "metrics": metrics,
        "status_counts": manifest["counts"], "timing": manifest["timing"],
        "denominators": {"sentences": len(inputs), "gold_slots": metrics["gold_slots"]},
        "beam_oracle": None, "scoring_code_sha256": code_hashes(),
        "multiref_method": "token equality over all character-slot gold/gold_alts combinations"}
    write_rows(out / f"{split}.per_sentence.jsonl", per_sentence)
    write_json(out / f"{split}.report.json", report)
    (out / "analysis.md").write_text(analysis_text(manifest, report, per_sentence),
                                     encoding="utf-8", newline="\n")
    manifest.update(status="scored", scored_at=now(), gold_path=str(gold), gold_sha256=digest)
    manifest["outputs_sha256"] = {p.relative_to(out).as_posix(): sha256(p) for p in out.rglob("*")
                                  if p.is_file() and p.name != "manifest.json"}
    write_json(out / "manifest.json", manifest)
    journal(f"Run: {out}; {split.upper()}; scope={manifest['scope']}; N={len(inputs)}; "
            f"model={manifest['model_key']}; TP/FP/FN={metrics['tp']}/{metrics['fp']}/{metrics['fn']}; "
            f"P={metrics['precision']:.6f}; R={metrics['recall']:.6f}; "
            f"F0.5={metrics['f0.5']:.6f}; F1={metrics['f1']:.6f}; "
            f"exact-multiref={metrics['n_exact_multiref']}; clean-change={metrics['clean_change_rate']}.")
    return report
