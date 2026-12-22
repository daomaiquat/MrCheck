"""Build, label, fit or replay the Vietnamese edit-based MVP locally."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from common.manifest import file_sha256, write_json
from common.sentence_splitter import split_sentences_with_spans
from vi.spelling_e2e.edit_mvp import (
    CONTEXT_PROFILE, FEATURES_BY_SCHEMA, GUARD_PROFILE, LEGACY_SCHEMA, MODEL_DIR, ROOT, SCHEMA,
    EditProposalBuilder, LogisticSelector, add_mlm_context, select_sentence,
)
from vi.spelling_e2e.edit_ops import apply_edits, edits_conflict
from vi.spelling_e2e.gold_alignment import edit_kind
from vi.spelling_e2e.paragraph_pool import edit_from_record, source_key, text_hash
from vi.spelling_e2e.prepare_data import read_jsonl, write_jsonl


def _build(args, *, predict: bool):
    import torch

    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = args.out_dir
    out.mkdir(parents=True)
    selector = LogisticSelector.load(args.model_dir) if predict else None
    schema = selector.schema if selector else SCHEMA
    builder = EditProposalBuilder(device=args.device, with_context=schema == SCHEMA)
    if selector is not None:
        selector.verify_provenance(builder.provenance)
    inputs = read_jsonl(args.inputs)
    identities = [(row["para_id"], row.get("sent_idx")) for row in inputs]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate proposal input IDs")
    if not predict:
        random.Random(args.seed).shuffle(inputs)
    records = []
    selected = inputs[:args.limit]
    for index, row in enumerate(selected, 1):
        proposals = builder.build(row["text"], row["para_id"], row.get("sent_idx"))
        spans = ([(0, len(row["text"]))] if "sent_idx" in row
                 else split_sentences_with_spans(row["text"]))
        if len(spans) != len(proposals):
            raise ValueError(f"Proposal sentence coverage drift: {row['para_id']}")
        for sent_idx, ((start, end), proposal) in enumerate(zip(spans, proposals, strict=True)):
            original = row["text"][start:end]
            expected = {"para_id": row["para_id"], "sent_idx": row.get("sent_idx", sent_idx)}
            if (proposal["source_sentence_key"] != source_key(expected)
                    or proposal["span"] != [start, end] or proposal["text"] != original
                    or proposal["source_sha256"] != text_hash(original)):
                raise ValueError(f"Proposal sentence identity, offset or text drift: {expected}")
        for proposal in proposals:
            if selector is not None:
                proposal = {**proposal, **select_sentence(proposal, selector)}
            records.append(proposal)
        if index % 250 == 0:
            print(f"Processed {index}/{len(selected)} inputs ({time.perf_counter() - started:.1f}s)", flush=True)
    path = out / ("predictions.jsonl" if predict else "proposals.jsonl")
    write_jsonl(path, records)
    manifest = {"schema": schema, "seed": args.seed, "device": args.device,
                "input_sha256": file_sha256(args.inputs), "rows_sha256": file_sha256(path),
                "provenance": builder.provenance, "rows": len(records), "guard": GUARD_PROFILE,
                "available_inputs": len(inputs), "processed_inputs": len(selected),
                "seconds": time.perf_counter() - started,
                "source_status": _source_counts(records),
                "fallback_sentences": sum(_has_source_failure(row) for row in records)}
    if selector is not None:
        manifest.update(selector_sha256=file_sha256(args.model_dir / "selector.json"),
                        threshold=selector.threshold, margin=selector.margin,
                        decisions=dict(Counter(row["reason"] for row in records)))
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"out_dir": str(out), "rows": len(records), "decisions": manifest.get("decisions")}))


def _source_counts(rows):
    return {family: dict(Counter(row["source_status"][family] for row in rows))
            for family in ("local", "protonx")}


def _has_source_failure(row):
    return any(status != "ok" for status in row["source_status"].values())


def contextualize(args):
    """Reuse the exact saved proposals and add context without running ProtonX again."""
    import torch
    from vi.spelling_e2e.local_candidates import verify_snapshot
    from vi.spelling_e2e.selector_proposals import DETECTOR, RESOURCES, LocalProposalBuilder

    base = args.run_dir
    source = base / "proposals.jsonl"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != LEGACY_SCHEMA or manifest["rows_sha256"] != file_sha256(source):
        raise ValueError("Expected intact legacy MVP proposals")
    torch.set_num_threads(args.threads)
    torch.manual_seed(manifest["seed"])
    mlm_path = verify_snapshot(ROOT / "checkpoints/vi/phobert-base")
    local = LocalProposalBuilder(ROOT / DETECTOR, ROOT / RESOURCES, device=args.device, mlm_path=mlm_path)
    expected = {key: value for key, value in local.provenance.items() if key != "phobert_mlm_source"}
    expected["mlm_manifest_sha256"] = file_sha256(Path(mlm_path) / "manifest.json")
    provenance = manifest["provenance"]
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("Cached proposals were produced with a different local model or resources")

    records = []
    for row in read_jsonl(source)[:args.limit]:
        if all(status == "ok" for status in row["source_status"].values()):
            row = add_mlm_context(row, local.mapper, local.local.fills)
        records.append(row)
    out = args.out_dir
    out.mkdir(parents=True)
    write_jsonl(out / source.name, records)
    write_json(out / "manifest.json", {
        **manifest, "schema": SCHEMA, "device": args.device, "rows": len(records),
        "legacy_rows_sha256": manifest["rows_sha256"], "rows_sha256": file_sha256(out / source.name),
        "provenance": {**provenance, "context_scoring": CONTEXT_PROFILE},
    })
    print(json.dumps({"out_dir": str(out), "rows": len(records)}))


def _fits_reference(text, atoms, records, expected, sent_idx, bounds=None):
    reference = [edit_from_record(record, sent_idx) for record in records]
    remainder = [edit for edit in reference if not any(edits_conflict(atom, edit) for atom in atoms)]
    rebuilt = apply_edits(text, [*atoms, *remainder])
    if bounds is not None:
        start, end = bounds
        tail = len(text) - end
        rebuilt = rebuilt[start:len(rebuilt) - tail]
    return rebuilt == expected


def _label_detail(gold: dict, group: dict) -> tuple[int | None, str | None]:
    text, target, sent_idx = gold["text"], gold["target"], gold["sent_idx"]
    atoms = [edit_from_record(record, sent_idx) for record in group["edits"]]
    if text == target:
        return 0, None
    slots = gold.get("aligned_slots") or []
    if not slots:
        if _fits_reference(text, atoms, gold["edits"], target, sent_idx):
            return 1, None
        return (None, "ambiguous_alignment") if gold.get("alignment_ambiguous") else (0, None)

    assigned: dict[int, list] = {}
    for atom in atoms:
        matches = [i for i, slot in enumerate(slots)
                   if slot["pos"][0] <= atom.start <= atom.end <= slot["pos"][1]]
        if len(matches) != 1:
            return (None, "overlapping_gold_slots") if matches else (0, None)
        assigned.setdefault(matches[0], []).append(atom)
    ambiguous = False
    for index, edits in assigned.items():
        slot = slots[index]
        if any(_fits_reference(text, edits, ref["edits"], ref["replacement"], sent_idx, slot["pos"])
               for ref in slot["references"]):
            continue
        if not any(ref["ambiguous"] for ref in slot["references"]):
            return 0, None
        ambiguous = True
    return (None, "ambiguous_slot_reference") if ambiguous else (1, None)


def group_label(gold: dict, group: dict) -> int | None:
    return _label_detail(gold, group)[0]


def label(args):
    out = args.run_dir
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    source = out / "proposals.jsonl"
    locked = json.loads((args.gold.parent / "manifest.json").read_text(encoding="utf-8"))["output_sha256"]
    if (manifest["schema"] not in FEATURES_BY_SCHEMA or manifest["rows_sha256"] != file_sha256(source)
            or manifest["input_sha256"] != locked["train.inputs.jsonl"]
            or file_sha256(args.gold) != locked["train.gold.jsonl"]):
        raise ValueError("Expected intact proposals from the locked train split")
    gold_rows = read_jsonl(args.gold)
    gold = {source_key(row): row for row in gold_rows}
    if len(gold) != len(gold_rows):
        raise ValueError("Duplicate gold train keys")
    rows = read_jsonl(source)
    keys = {row["source_sentence_key"] for row in rows}
    if len(keys) != len(rows) or len(rows) != manifest["rows"] or not keys <= gold.keys():
        raise ValueError("Proposal train coverage or IDs drifted")
    if args.require_complete and keys != gold.keys():
        raise ValueError("Expected a proposal record for every locked train sentence")
    labels = []
    by_source, by_kind, by_clean = {}, {}, {}
    excluded = Counter()
    for row in rows:
        reference = gold[row["source_sentence_key"]]
        if reference["text"] != row["text"] or text_hash(reference["text"]) != row["source_sha256"]:
            raise ValueError("Train input text drift")
        if _has_source_failure(row):
            excluded["source_fallback"] += len(row["groups"])
            continue
        if len({group["id"] for group in row["groups"]}) != len(row["groups"]):
            raise ValueError(f"Duplicate group IDs: {row['source_sentence_key']}")
        for group in row["groups"]:
            value, reason = _label_detail(reference, group)
            if reason:
                excluded[reason] += 1
            for family in group["ranks"]:
                by_source.setdefault(family, Counter())[str(value)] += 1
            for kind in {edit_kind(edit_from_record(record, row["sent_idx"])) for record in group["edits"]}:
                by_kind.setdefault(kind, Counter())[str(value)] += 1
            clean = "clean" if reference["text"] == reference["target"] else "noisy"
            by_clean.setdefault(clean, Counter())[str(value)] += 1
            labels.append({"para_id": row["para_id"], "source_sentence_key": row["source_sentence_key"],
                           "id": group["id"], "features": group["features"], "label": value,
                           "ambiguity_reason": reason})
    path = out / "labels.jsonl"
    write_jsonl(path, labels)
    counts = dict(Counter(str(row["label"]) for row in labels))
    write_json(out / "labels.manifest.json", {"rows_sha256": file_sha256(path),
               "proposals_sha256": manifest["rows_sha256"], "gold_sha256": file_sha256(args.gold),
               "label_counts": counts, "by_proposal_source": by_source, "by_edit_kind": by_kind,
               "by_clean_sentence": by_clean, "excluded_groups": dict(excluded),
               "processed_sentences": len(rows), "complete_train": keys == gold.keys(),
               "fallback_sentences": sum(_has_source_failure(row) for row in rows),
               "source_status": _source_counts(rows), "seed": manifest["seed"],
               "base_predictions": "in_sample", "provenance": manifest["provenance"]})
    print(json.dumps({"label_counts": counts}))


def fit(args):
    import numpy as np
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    base = args.run_dir
    proposals = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    labeling = json.loads((base / "labels.manifest.json").read_text(encoding="utf-8"))
    labels_path = base / "labels.jsonl"
    schema = proposals["schema"]
    if (schema not in FEATURES_BY_SCHEMA or labeling["rows_sha256"] != file_sha256(labels_path)
            or labeling["proposals_sha256"] != proposals["rows_sha256"]):
        raise ValueError("MVP labels or proposals manifest drift")
    labels = [row for row in read_jsonl(labels_path) if row["label"] is not None]
    ids = sorted({row["para_id"] for row in labels})
    if len(ids) < 2 and not args.all_train:
        raise ValueError("Need at least two train paragraphs with labelable proposals")
    random.Random(args.seed).shuffle(ids)
    held_ids = set() if args.all_train else set(ids[:max(1, len(ids) // 5)])
    train = [row for row in labels if row["para_id"] not in held_ids]
    held = [row for row in labels if row["para_id"] in held_ids]
    if {row["label"] for row in train} != {0, 1}:
        raise ValueError("Both edit classes are required in selector fit; increase the train proposal limit")
    if labeling.get("complete_train") and not args.all_train and {row["label"] for row in held} != {0, 1}:
        raise ValueError("Both edit classes are required in the held paragraphs")
    if any(len(row["features"]) != len(FEATURES_BY_SCHEMA[schema]) or
           not all(map(math.isfinite, row["features"])) for row in labels):
        raise ValueError("Invalid selector training features")
    scaler = StandardScaler()
    matrix = scaler.fit_transform([row["features"] for row in train])
    classifier = LogisticRegression(random_state=args.seed, max_iter=1000)
    classifier.fit(matrix, [row["label"] for row in train])
    out = args.out_dir
    out.mkdir(parents=True)
    artifact = out / "selector.json"
    write_json(artifact, {"schema": schema, "features": FEATURES_BY_SCHEMA[schema], "mean": scaler.mean_.tolist(),
                          "scale": scaler.scale_.tolist(), "coefficients": classifier.coef_[0].tolist(),
                          "intercept": float(classifier.intercept_[0]), "threshold": args.threshold,
                          "margin": args.margin})
    write_json(out / "manifest.json", {
        "selector_sha256": file_sha256(artifact), "provenance": proposals["provenance"],
        "train_input_sha256": proposals["input_sha256"], "labels": labeling,
        "seed": args.seed, "threshold": args.threshold, "margin": args.margin, "base_predictions": "in_sample",
        "schema": schema, "features": FEATURES_BY_SCHEMA[schema],
        "guard": proposals.get("guard", GUARD_PROFILE), "calibrated": False,
        "fit_mode": "all_train" if args.all_train else "paragraph_holdout",
        "fit_paragraphs": sorted(set(ids) - held_ids), "held_paragraphs": sorted(held_ids),
        "fit_groups": len(train), "held_groups": len(held), "scikit_learn": sklearn.__version__,
        "fit_label_counts": dict(Counter(row["label"] for row in train)),
        "held_label_counts": dict(Counter(row["label"] for row in held)),
    })
    scorer = LogisticSelector.load(out, proposals["provenance"])
    sample = held or random.Random(args.seed).sample(train, min(512, len(train)))
    features = [row["features"] for row in sample]
    scores = classifier.predict_proba(scaler.transform(features))[:, 1]
    predicted = [scorer.score(vector) for vector in features]
    np.testing.assert_allclose(predicted, scores, rtol=0, atol=1e-12)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(serialization_parity_groups=len(sample),
                    serialization_max_error=float(np.max(np.abs(predicted - scores))))
    if held:
        from vi.evaluation.slot_metrics import prf

        tp = sum(score >= args.threshold and row["label"] == 1 for score, row in zip(scores, held, strict=True))
        fp = sum(score >= args.threshold and row["label"] == 0 for score, row in zip(scores, held, strict=True))
        manifest["held_group_metrics_at_threshold"] = prf(int(tp), int(fp), sum(row["label"] for row in held) - int(tp))
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"out_dir": str(out), "fit_groups": len(train), "held_groups": len(held),
                      "threshold": args.threshold, "margin": args.margin, "serialization_parity": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, limit in (("propose", 256), ("predict", 6)):
        command = commands.add_parser(name)
        command.add_argument("--inputs", required=True, type=Path)
        command.add_argument("--out-dir", required=True, type=Path)
        command.add_argument("--limit", type=int, default=limit)
        command.add_argument("--seed", type=int, default=7)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--device", default="cpu")
        command.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    replaying = commands.add_parser("contextualize")
    replaying.add_argument("--run-dir", required=True, type=Path)
    replaying.add_argument("--out-dir", required=True, type=Path)
    replaying.add_argument("--limit", type=int, default=256)
    replaying.add_argument("--threads", type=int, default=4)
    replaying.add_argument("--device", default="cpu")
    labeling = commands.add_parser("label")
    labeling.add_argument("--run-dir", required=True, type=Path)
    labeling.add_argument("--gold", required=True, type=Path)
    labeling.add_argument("--require-complete", action="store_true")
    fitting = commands.add_parser("fit")
    fitting.add_argument("--run-dir", required=True, type=Path)
    fitting.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    fitting.add_argument("--seed", type=int, default=7)
    fitting.add_argument("--threshold", type=float, default=0.75)
    fitting.add_argument("--margin", type=float, default=0.05)
    fitting.add_argument("--all-train", action="store_true", help="Fit all eligible groups from the supplied train run")
    args = parser.parse_args()
    if args.command in ("propose", "predict", "contextualize"):
        if args.limit <= 0 or args.threads <= 0:
            parser.error("--limit and --threads must be positive")
        if args.command == "contextualize":
            contextualize(args)
        else:
            _build(args, predict=args.command == "predict")
    elif args.command == "label":
        label(args)
    elif 0 < args.threshold < 1 and 0 <= args.margin <= 1:
        fit(args)
    else:
        parser.error("--threshold must be strictly between 0 and 1, and --margin between 0 and 1")


if __name__ == "__main__":
    main()
