"""Build auditable grammar v2 pairs from the existing, train-only corpus."""

import argparse
from collections import Counter, defaultdict, deque
from collections.abc import Callable
import csv
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from common.manifest import file_sha256, write_json
from vi.data.grammar_noise_v2 import corruptions, hard_negative
from vi.finetune.train_lora import load_finetune_pairs

DEFAULT_TRAIN = Path("data_vi/grammar_model/train.jsonl")
LABEL_CAPS = {1: 1500, 2: 1500, 3: 1000, 4: 1800}
TEMPLATE_CAPS = {"v2_missing_closer": 240}
# Reviewed targets from the Step 1 audit, keyed by the same hash as the CSV.
AUDIT_EXCLUDED_TARGETS = {
    "863659ad57332d810cdc": "FAIL: sentence fragment",
    "cf78b8aacd41c9821dba": "FAIL: truncated target with unmatched closing parenthesis",
    "bcc00eac6ecd94203a52": "Reviewed: spelling error in the UNESCO target",
}
ROW_FIELDS = (
    "text", "target", "template", "label", "pair_id", "hard_negative", "origin", "split", "pll_gap",
)


def target_pair_id(target: str) -> str:
    return sha256(target.encode("utf-8")).hexdigest()[:20]


def _row(text, target, template, label, origin, gap=None):
    return {
        "text": text, "target": target, "template": template, "label": label,
        "pair_id": target_pair_id(target),
        "hard_negative": text == target and hard_negative(target),
        "origin": origin, "split": "train", "pll_gap": gap,
    }


def _balanced_order(buckets, rng):
    queues = deque()
    for template in sorted(buckets):
        values = buckets[template]
        rng.shuffle(values)
        queues.append(deque(values))
    while queues:
        current = queues.popleft()
        yield current.popleft()
        if current:
            queues.append(current)


def _norm(text):
    return " ".join(text.casefold().split())


def build_v2(pairs, *, seed=42, g6b_cap=1500, min_pll_gap=0.15,
             pll: Callable[[str], float | None] | None = None):
    rng = random.Random(seed)
    eligible_pairs = [pair for pair in pairs if target_pair_id(pair.target) not in AUDIT_EXCLUDED_TARGETS]
    stats = Counter(audit_excluded_input_rows=len(pairs) - len(eligible_pairs))
    pairs = eligible_pairs
    spell = [pair for pair in pairs if pair.template in {"spell_A", "spell_B", "spell_C"}]
    clean_options = sorted({
        pair.target for pair in pairs
        if pair.origin == "wiki_grammar_finetune"
        and not pair.template.endswith("_window") and 6 <= len(pair.target.split()) <= 55
    })
    if not clean_options:
        raise ValueError("Expected clean targets from wiki_grammar_finetune train rows")
    clean_keys = {_norm(text) for text in clean_options}
    clean_keys.update(_norm(pair.target) for pair in pairs)
    text_keys = set()
    noisy = []
    paired_targets = set()

    # Keep established spelling examples, deduplicating conflicting inputs deterministically.
    for pair in spell:
        key = _norm(pair.source)
        if key not in clean_keys and key not in text_keys:
            noisy.append(_row(pair.source, pair.target, pair.template, "spelling", pair.origin))
            text_keys.add(key)

    legacy = sorted(
        (pair for pair in pairs if pair.template in {"G6b", "G6b_window"}),
        key=lambda pair: (pair.source, pair.target, pair.template),
    )
    rng.shuffle(legacy)
    g6b_targets = set()
    for pair in legacy:
        if len(g6b_targets) >= g6b_cap:
            break
        key = _norm(pair.source)
        if key in clean_keys or key in text_keys or len(pair.target.split()) > 55:
            continue
        if pair.target in g6b_targets:
            continue
        noisy.append(_row(pair.source, pair.target, "G6b_retained", "legacy",
                          "wiki_grammar_finetune"))
        text_keys.add(key)
        paired_targets.add(pair.target)
        g6b_targets.add(pair.target)

    candidates = defaultdict(lambda: defaultdict(list))
    for target in clean_options:
        for label, template, text in corruptions(target):
            key = _norm(text)
            if key not in clean_keys and key not in text_keys:
                candidates[label][template].append((text, target, template))
                stats[f"proposed_label_{label}"] += 1

    kept_templates = Counter()
    for label, cap in LABEL_CAPS.items():
        for text, target, template in _balanced_order(candidates[label], rng):
            if stats[f"kept_label_{label}"] >= cap:
                break
            key = _norm(text)
            if key in text_keys or kept_templates[template] >= TEMPLATE_CAPS.get(template, cap):
                continue
            gap = None
            if pll is not None:
                gold_score, corrupt_score = pll(target), pll(text)
                if gold_score is None or corrupt_score is None or gold_score - corrupt_score < min_pll_gap:
                    stats[f"pll_rejected_label_{label}"] += 1
                    continue
                gap = round(gold_score - corrupt_score, 6)
            noisy.append(_row(text, target, template, label, "wiki_grammar_finetune_v2", gap))
            paired_targets.add(target)
            text_keys.add(key)
            stats[f"kept_label_{label}"] += 1
            kept_templates[template] += 1
        if not stats[f"kept_label_{label}"]:
            raise ValueError(f"No examples for label {label}. Check input coverage and PLL settings.")

    retained_clean = {_norm(target): target for target in sorted(paired_targets)}
    fillers = [text for text in clean_options if _norm(text) not in retained_clean]
    rng.shuffle(fillers)
    fillers.sort(key=hard_negative, reverse=True)
    target_clean_count = round(len(noisy) * 0.45 / 0.55)
    for text in fillers:
        if len(retained_clean) >= target_clean_count:
            break
        retained_clean.setdefault(_norm(text), text)
    clean = [
        _row(text, text, "v2_keep", 0, "wiki_grammar_finetune_v2")
        for text in retained_clean.values()
    ]
    clean_ratio = len(clean) / (len(clean) + len(noisy))
    if not 0.40 <= clean_ratio <= 0.50:
        raise ValueError(f"Clean fraction {clean_ratio:.1%} is outside 40–50%; adjust corpus coverage.")
    if sum(bool(row["hard_negative"]) for row in clean) * 2 <= len(clean):
        raise ValueError("Hard negatives must make up more than half of clean controls.")

    rows = noisy + clean
    rng.shuffle(rows)
    return rows, dict(stats)


def sample_audit(rows, seed, size=100):
    """Round-robin audit across clean, new labels, and retained legacy grammar."""
    groups = defaultdict(list)
    for row in rows:
        if row["label"] != "spelling":
            group = "0_hard" if row["hard_negative"] else str(row["label"])
            groups[group].append(row)
    # Prefer pilot coverage across templates within each label.
    rng = random.Random(seed)
    by_group = {}
    for group, group_rows in groups.items():
        by_template = defaultdict(list)
        for row in group_rows:
            by_template[row["template"]].append(row)
        by_group[group] = list(_balanced_order(by_template, rng))
    queues = deque(deque(by_group[group]) for group in sorted(by_group))
    selected = []
    while queues and len(selected) < size:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def load_pll(model_path, batch_size, max_tokens):
    """Use a local masked-LM snapshot on CPU. Supply a raw-text compatible tokenizer."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(model_path, local_files_only=True).to("cpu").eval()
    if tokenizer.mask_token_id is None:
        raise ValueError("PLL needs an MLM tokenizer with a mask token")

    @lru_cache(maxsize=16000)
    def score(text):
        encoded = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True)
        ids = encoded["input_ids"]
        positions = (~encoded["special_tokens_mask"][0].bool()).nonzero().flatten()
        if ids.shape[1] > max_tokens or len(positions) == 0:
            return None
        log_prob = 0.0
        with torch.inference_mode():
            for chunk in positions.split(batch_size):
                batch = ids.repeat(len(chunk), 1)
                index = torch.arange(len(chunk))
                batch[index, chunk] = tokenizer.mask_token_id
                logits = model(input_ids=batch).logits[index, chunk].float()
                log_prob += logits.log_softmax(-1)[index, ids[0, chunk]].sum().item()
        return log_prob / len(positions)

    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--g6b-cap", type=int, default=1500)
    parser.add_argument("--pll-model", type=Path, help="Local masked-LM directory")
    parser.add_argument("--pll-batch-size", type=int, default=16)
    parser.add_argument("--pll-max-tokens", type=int, default=128)
    parser.add_argument("--min-pll-gap", type=float, default=0.15)
    args = parser.parse_args()
    if (args.g6b_cap < 0 or args.pll_batch_size < 1 or args.pll_max_tokens < 2
            or not math.isfinite(args.min_pll_gap) or args.min_pll_gap < 0):
        parser.error("Invalid corpus cap or PLL parameters")
    if args.out_dir.exists() or args.out_dir.is_symlink():
        parser.error(f"Output directory already exists: {args.out_dir}")
    pairs = load_finetune_pairs(args.train_file)
    pll = None
    model_hashes = None
    if args.pll_model is not None:
        if not args.pll_model.is_dir():
            parser.error("--pll-model must be a local model directory")
        pll = load_pll(args.pll_model, args.pll_batch_size, args.pll_max_tokens)
        model_hashes = {
            p.name: file_sha256(p) for p in sorted(args.pll_model.iterdir())
            if p.is_file() and (
                p.suffix in {".json", ".safetensors", ".bin", ".model", ".txt"}
            )
        }
    rows, stats = build_v2(pairs, seed=args.seed, g6b_cap=args.g6b_cap,
                           pll=pll, min_pll_gap=args.min_pll_gap)
    audit = sample_audit(rows, args.seed)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        with (stage / "train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (stage / "audit_100.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=(*ROW_FIELDS, "verdict", "notes"))
            writer.writeheader()
            writer.writerows(audit)
        output_hashes = {
            key: file_sha256(stage / key) for key in ("train.jsonl", "audit_100.csv")
        }
        counts = Counter(str(row["label"]) for row in rows)
        hard_count = sum(bool(row["hard_negative"]) for row in rows)
        summary = {
            "seed": args.seed, "input": str(args.train_file), "input_sha256": file_sha256(args.train_file),
            "rows": len(rows), "by_label": dict(counts),
            "by_template": dict(Counter(row["template"] for row in rows)),
            "clean_ratio": round(counts["0"] / len(rows), 6),
            "hard_negatives": hard_count, "hard_negative_clean_ratio": round(hard_count / counts["0"], 6),
            "g6b_cap": args.g6b_cap, "label_caps": LABEL_CAPS, "template_caps": TEMPLATE_CAPS,
            "audit_excluded_targets": AUDIT_EXCLUDED_TARGETS, "generation": stats,
            "pll": {"mode": "rules_only" if pll is None else "masked_lm_cpu",
                    "new_synthetic_only": True, "row_score": "mean_token_log_prob",
                    "min_gap": args.min_pll_gap, "max_tokens": args.pll_max_tokens,
                    "snapshot_files_sha256": model_hashes},
            "audit_rows": len(audit), "audit_by_label": dict(Counter(str(row["label"]) for row in audit)),
            "audit_status": "pending_human_review", "files_sha256": output_hashes,
        }
        write_json(stage / "dataset_manifest.json", summary)
        if args.out_dir.exists() or args.out_dir.is_symlink():
            raise FileExistsError(args.out_dir)
        stage.rename(args.out_dir)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
