"""Diagnose a locked GECToR model on VSEC SELECT without training."""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

import torch

from vi.data.gector_tags import APPEND_PREFIX, DELETE, KEEP, REPLACE_PREFIX, apply_labels, refine, tokenize
from vi.evaluation.calibrate_gector import Thresholds, clean_dev_records, load_tagger, observed_edit_tags, read_jsonl, sha256
from vi.evaluation.gector_experiment import implementation_hashes, input_hashes, read_json, seen_pairs, write_json
from vi.evaluation.slot_metrics import VsecScorer, _edit_distance, prf

Tokens = tuple[str, ...]
Operation = tuple[int, str]
Step = tuple[Tokens, tuple[Operation, ...]]
GoldPath = tuple[Step, ...]


def split_false_positives(source, prediction, slots, train_pairs) -> tuple[int, int, int, int, int]:
    """Match the official alignment keys, then prefer fewer seen FPs on exact ties."""
    gold_at: dict[int, list] = {}
    for slot_index, (left, right, refs) in enumerate(slots):
        for ref in refs:
            distance = _edit_distance(source[left:right], ref)
            if distance:
                gold_at.setdefault(left, []).append((right, ref, distance, 1 << slot_index))

    n, m = len(source), len(prediction)
    scores = [[(0, 0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i == n and j == m:
                continue
            options = []
            for end, stop in ((i + 1, j), (i, j + 1), (i + 1, j + 1)):
                if end <= n and stop <= m:
                    pair = (source[i:end], prediction[j:stop])
                    edit = int(pair[0] != pair[1])
                    cost, neg_tp, fp, mask, seen_fp = scores[end][stop]
                    options.append((cost + edit, neg_tp, fp + edit, mask, seen_fp + (edit and pair in train_pairs)))
            for end, ref, distance, bit in gold_at.get(i, ()):
                stop = j + len(ref)
                if prediction[j:stop] == ref:
                    cost, neg_tp, fp, mask, seen_fp = scores[end][stop]
                    options.append((cost + distance, neg_tp - 1, fp, mask | bit, seen_fp))
            scores[i][j] = min(options)
    return scores[0][0]


def gold_paths(source: Tokens, left: int, right: int, refs, labels: set[str], max_rounds: int) -> set[GoldPath]:
    """Try the converter and a positional rewrite for each accepted reference."""
    paths = set()
    for ref in refs:
        target = source[:left] + ref + source[right:]
        if target == source:
            continue
        scripts = []
        try:
            scripts.append(refine(list(source), list(target))[0])
        except ValueError:
            pass  # A leading insertion can still have a positional rewrite.
        span = source[left:right]
        replacement = [
            KEEP if token == ref[i] else REPLACE_PREFIX + ref[i]
            for i, token in enumerate(span[:len(ref)])
        ]
        replacement.extend([DELETE] * (len(span) - len(ref)))
        positional = [[KEEP] * left + replacement + [KEEP] * (len(source) - right)]
        for i, token in enumerate(ref[len(span):]):
            anchor = right - 1 + i
            step = [KEEP] * (len(source) + i)
            step[anchor] = APPEND_PREFIX + token
            positional.append(step)
        scripts.append(positional)
        for script in scripts:
            state = source
            path = []
            for tags in script:
                if not set(tags) <= labels:
                    break
                operations = tuple((i, tag) for i, tag in enumerate(tags) if tag != KEEP)
                if not operations:
                    continue
                path.append((state, operations))
                state = tuple(apply_labels(list(state), tags))
            if state == target and 0 < len(path) <= max_rounds:
                paths.add(tuple(path))
    return paths


def first_block(path: GoldPath, bank, thresholds: Thresholds) -> tuple[str, int]:
    for round_index, (state, operations) in enumerate(path, 1):
        scores = bank[state]
        if any(pos >= len(scores) for pos, _ in operations):
            return "truncated", round_index
        if any(scores[pos].detect < thresholds.detect for pos, _ in operations):
            return "detect_gate", round_index
        options = [scores[pos].options for pos, _ in operations]
        gold_prob = [dict(row).get(tag) for (_, tag), row in zip(operations, options, strict=True)]
        if any(prob is None for prob in gold_prob):
            return "outside_top5", round_index
        if any(prob < thresholds.tag for prob in gold_prob):
            return "tag_gate", round_index
        if any(
            row[0][0] != tag or (thresholds.mode == "argmax" and row[0][1] <= scores[pos].keep)
            for (pos, tag), row in zip(operations, options, strict=True)
        ):
            return "ranked_below_top1", round_index
    return "decoder_interaction", len(path)


def pool_hits(paths: set[GoldPath], bank, thresholds: Thresholds) -> set[str]:
    """Test isolated, one-tag candidates on the original sentence."""
    hits = set()
    for path in paths:
        if len(path) != 1 or len(path[0][1]) != 1:
            continue
        state, ((pos, gold),) = path[0]
        if pos >= len(bank[state]):
            continue
        token = bank[state][pos]
        for rank, (tag, probability) in enumerate(token.options, 1):
            if tag != gold:
                continue
            hits.add("top5_without_gates")
            if token.detect >= thresholds.detect and probability >= thresholds.tag:
                hits.update(f"top{k}_with_gates" for k in (1, 3, 5) if k >= rank)
    return hits


def nfc_and_tone_changes(records: list[dict]) -> dict:
    # Same vowel pairs and mark placement as the tone map linked by PhoBERT.
    marks = "\u0300\u0301\u0309\u0303\u0323"
    mappings = {}
    for a, b in ("oa", "oe", "uy"):
        for mark in marks:
            source = unicodedata.normalize("NFC", a + mark) + b
            target = a + unicodedata.normalize("NFC", b + mark)
            mappings.update({source: target, source.title(): target.title(), source.upper(): target.upper()})

    counts: dict[str, Counter] = {}
    for record in records:
        for field in ("text", "target"):
            count = counts.setdefault(field, Counter())
            for token in record[field].split():
                nfc = unicodedata.normalize("NFC", token)
                toned = nfc
                for source, target in mappings.items():
                    toned = toned.replace(source, target)
                count["tokens"] += 1
                count["nfc_changed"] += token != nfc
                count["tone_changed"] += nfc != toned
                count["any_changed"] += token != toned
    return {field: dict(count) for field, count in counts.items()}


def diagnose(experiment_dir: Path, spelling_dir: Path, tags_dir: Path, device: str, batch_size: int) -> dict:
    lock_path = experiment_dir / "selection_lock.json"
    lock = read_json(lock_path)
    config = lock["experiment_config"]
    if input_hashes(spelling_dir, tags_dir) != config["inputs_sha256"]:
        raise ValueError("Input snapshots differ from the selection lock")
    if implementation_hashes() != config["implementation_sha256"]:
        raise ValueError("Scoring code differs from the selection lock")
    checkpoint = experiment_dir / lock["checkpoint_dir"]
    if any(sha256(checkpoint / name) != digest for name, digest in lock["checkpoint_files_sha256"].items()):
        raise ValueError("Checkpoint or tokenizer differs from the selection lock")

    records = read_jsonl(spelling_dir / "select.jsonl")
    train_pairs = seen_pairs(spelling_dir, tags_dir)
    thresholds = Thresholds(**lock["gector_tune"]["thresholds"])
    max_rounds = lock["max_rounds"]
    observed = observed_edit_tags(tags_dir) if thresholds.mask_zero_samples else None
    print(f"[SELECT] Loading {checkpoint}", flush=True)
    tagger, meta = load_tagger(checkpoint, device, batch_size, observed)
    scorer = VsecScorer(records, meta["punct_mode"])
    bank = tagger.masked_scores if observed is not None else tagger.scores
    labels = set(tagger.labels) if observed is None else observed | {KEEP}
    predictions = tagger.decode(scorer.sentences, thresholds, max_rounds)
    overall = scorer.score(predictions, train_pairs)
    expected = lock["gector_tune"]["select"]
    if any(overall[key] != expected[key] for key in ("tp", "fp", "fn", "n_exact", "n_changed", "n_sentences")):
        raise ValueError(f"Inference failed to reproduce locked SELECT scores: {overall}")
    print(f"[SELECT] Reproduced {overall['tp']} TP / {overall['fp']} FP / {overall['fn']} FN", flush=True)

    missed = []
    pool_counts = Counter()
    seen_fp = 0
    rows = zip(records, scorer.sentences, predictions, scorer.slots, strict=True)
    for sentence_index, (record, source, prediction, slots) in enumerate(rows):
        tp, fp, _, matched = scorer._matches[sentence_index, prediction]
        # Re-use the bitset from the official score at this sentence index.
        _, neg_tp, wrong, attributed_mask, row_seen_fp = split_false_positives(source, prediction, slots, train_pairs)
        if (-neg_tp, wrong, attributed_mask) != (tp, fp, matched):
            raise ValueError(f"Alignment differs from the official score in {record['para_id']}")
        seen_fp += row_seen_fp
        for slot_index, (left, right, refs) in enumerate(slots):
            seen = any((source[left:right], ref) in train_pairs for ref in refs)
            group = "seen" if seen else "unseen"
            paths = gold_paths(source, left, right, refs, labels, max_rounds)
            hits = pool_hits(paths, bank, thresholds)
            is_missed = not (matched & (1 << slot_index))
            for key in ("all", group):
                pool_counts[key, "gold_slots"] += 1
                for hit in hits:
                    pool_counts[key, hit] += 1
                    if is_missed:
                        pool_counts[key, hit + "_among_locked_fn"] += 1
            if is_missed:
                missed.append((record["para_id"], slot_index, source[left:right], refs, group, paths))

    print("[SELECT] Scoring intermediate gold states for missed slots", flush=True)
    tagger.prime([state for *_, paths in missed for path in paths for state, _ in path])
    block_order = {
        "truncated": 0, "detect_gate": 1, "outside_top5": 2,
        "tag_gate": 3, "ranked_below_top1": 4, "decoder_interaction": 5,
    }
    groups = {
        "no_gold_path": "not_representable",
        "truncated": "not_detected", "detect_gate": "not_detected",
        "outside_top5": "wrong_tag", "ranked_below_top1": "wrong_tag", "decoder_interaction": "wrong_tag",
        "tag_gate": "top5_below_tag_gate",
    }
    details = []
    for para_id, slot_index, source, refs, pair_group, paths in missed:
        blocks = [first_block(path, bank, thresholds) for path in paths]
        reason, round_index = max(blocks, key=lambda item: (item[1], block_order[item[0]]), default=("no_gold_path", 0))
        details.append({
            "para_id": para_id, "slot_index": slot_index, "source": source, "gold": sorted(refs),
            "pair_group": pair_group, "category": groups[reason], "reason": reason, "oracle_round": round_index,
        })
    if len(details) != overall["fn"]:
        raise ValueError("The diagnosis did not account for all missed slots")

    partition = overall["recall_by_seen_pair"]
    stratified = {}
    for name, fp in (("seen", seen_fp), ("unseen", overall["fp"] - seen_fp)):
        group = partition[name]
        stratified[name] = {**prf(group["tp"], fp, group["gold_slots"] - group["tp"]), "gold_slots": group["gold_slots"]}
    clean = [tuple(tokenize(record["text"], meta["punct_mode"])) for record in clean_dev_records(spelling_dir)]
    tagger.prime(clean)
    clean_counts = {
        f"top{k}": {
            "n_candidates": sum(
                probability >= thresholds.tag
                for sentence in clean for token in bank[sentence] if token.detect >= thresholds.detect
                for _, probability in token.options[:k]
            ),
            "n_sentences_with_candidates": sum(
                any(token.detect >= thresholds.detect and any(p >= thresholds.tag for _, p in token.options[:k])
                    for token in bank[sentence])
                for sentence in clean
            ),
        }
        for k in (1, 3, 5)
    }
    return {
        "split": "VSEC SELECT (TUNE)",
        "selection_lock_sha256": sha256(lock_path),
        "checkpoint": str(checkpoint / "model.pt"),
        "device": device,
        "batch_size": batch_size,
        "overall": overall,
        "by_train_pair": stratified,
        "n_train_pairs": len(train_pairs),
        "miss_categories": dict(Counter(item["category"] for item in details)),
        "miss_reasons": dict(Counter(item["reason"] for item in details)),
        "miss_categories_by_train_pair": {
            name: dict(Counter(item["category"] for item in details if item["pair_group"] == name))
            for name in stratified
        },
        "one_tag_pool_oracle": {
            group: {hit: count for (key, hit), count in pool_counts.items() if key == group}
            for group in ("all", "seen", "unseen")
        },
        "wiki_clean_dev_one_tag_pool": {"n_sentences": len(clean), **clean_counts},
        "normalization": {
            "train": nfc_and_tone_changes(read_jsonl(spelling_dir / "train.jsonl")),
            "select": nfc_and_tone_changes(records),
        },
        "missed_slots": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--tags-dir", type=Path, default=Path("data/vi/generated/spelling_tags"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = diagnose(args.experiment_dir, args.spelling_dir, args.tags_dir, args.device, args.batch_size)
    write_json(args.output, report)
    print(f"[REPORT] {args.output}", flush=True)


if __name__ == "__main__":
    main()
