"""Measure and calibrate a frozen GECToR checkpoint on VSEC select."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from vi.data.gector_tags import DELETE, KEEP, MAX_ROUNDS, apply_labels, tokenize
from vi.evaluation.slot_metrics import VsecScorer
from vi.finetune.train_gector import GectorCollator, load_checkpoint, load_train_rounds, wiki_overlap_dev_filter


@dataclass(frozen=True)
class Thresholds:
    mode: str
    detect: float
    tag: float
    mask_zero_samples: bool = False


@dataclass(frozen=True)
class TokenScores:
    detect: float
    keep: float
    options: tuple[tuple[str, float], ...]


class BatchedTagger:
    def __init__(
        self, model, collator, labels: list[str], device: torch.device, batch_size: int,
        observed_tags: set[str] | None = None,
    ):
        if len(labels) < 2 or labels[0] != KEEP:
            raise ValueError("Checkpoint needs KEEP at id 0 and at least one edit tag")
        self.model = model.to(device).eval()
        self.collator = collator
        self.labels = labels
        self.device = device
        self.batch_size = batch_size
        self.scores: dict[tuple[str, ...], list[TokenScores]] = {}
        self.masked_scores: dict[tuple[str, ...], list[TokenScores]] = {}
        self.views = [(self.scores, torch.arange(len(labels), device=device))]
        if observed_tags is not None:
            observed_ids = [i for i, label in enumerate(labels) if label == KEEP or label in observed_tags]
            if len(observed_ids) < 2:
                raise ValueError("Mask needs at least one observed edit tag")
            self.views.append((self.masked_scores, torch.tensor(observed_ids, device=device)))

    @torch.inference_mode()
    def prime(self, sentences: list[tuple[str, ...]]) -> None:
        pending = sorted(set(sentences) - self.scores.keys(), key=lambda tokens: (len(tokens), tokens))
        for start in range(0, len(pending), self.batch_size):
            group = pending[start : start + self.batch_size]
            batch = self.collator([{"tokens": list(tokens)} for tokens in group])
            detect, tags = self.model(
                *(batch[name].to(self.device) for name in ("input_ids", "attention_mask", "first_idx")),
            )
            detect = detect.softmax(-1)[..., 1].cpu().tolist()
            for bank, label_ids in self.views:
                view = tags if bank is self.scores else tags.index_select(-1, label_ids)
                tag_logp = view.log_softmax(-1)
                keep = tag_logp[..., 0].exp().cpu().tolist()
                options, ids = tag_logp[..., 1:].topk(min(5, len(label_ids) - 1), dim=-1)
                options, ids = options.exp().cpu().tolist(), label_ids[ids + 1].cpu().tolist()
                for i, tokens in enumerate(group):
                    bank[tokens] = [
                        TokenScores(detect[i][j], keep[i][j], tuple(
                            (self.labels[k], p) for k, p in zip(ids[i][j], options[i][j], strict=True)
                        ))
                        for j in range(batch["n_included"][i])
                    ]

    def decode(self, sentences: list[tuple[str, ...]], thresholds: Thresholds, rounds: int) -> list[tuple[str, ...]]:
        states = list(sentences)
        seen = [{sentence} for sentence in states]
        active = list(range(len(states)))
        bank = self.masked_scores if thresholds.mask_zero_samples else self.scores
        for _ in range(rounds):
            if not active:
                break
            self.prime([states[i] for i in active])
            next_active = []
            for i in active:
                state = states[i]
                labels = [KEEP] * len(state)
                for pos, token in enumerate(bank[state]):
                    tag, probability = token.options[0]
                    if token.detect >= thresholds.detect and probability >= thresholds.tag:
                        if thresholds.mode == "non_keep" or probability > token.keep:
                            labels[pos] = tag
                if all(label == KEEP for label in labels):
                    continue
                candidate = tuple(apply_labels(list(state), labels))
                if candidate not in seen[i]:
                    states[i] = candidate
                    seen[i].add(candidate)
                    next_active.append(i)
            active = next_active
        return states


def rank_diagnostics(sentences, slots_by_sentence, tagger: BatchedTagger, *, masked: bool = False) -> dict:
    counts: Counter = Counter()
    labels = set(tagger.labels)
    for sentence, slots in zip(sentences, slots_by_sentence, strict=True):
        scores = (tagger.masked_scores if masked else tagger.scores)[sentence]
        for left, right, references in slots:
            if right != left + 1:
                continue
            direct = {
                DELETE if not ref else f"REPLACE_{ref[0]}"
                for ref in references if not ref or (len(ref) == 1 and ref[0] != sentence[left])
            }
            if not direct:
                continue
            counts["one_token_or_delete_gold"] += 1
            if not direct & labels:
                continue
            counts["gold_in_vocab"] += 1
            if left >= len(scores):
                continue
            token = scores[left]
            best, best_p = token.options[0]
            counts["detect_pass_050"] += token.detect >= 0.5
            counts["gold_top1_non_keep"] += best in direct
            counts["gold_top5_non_keep"] += any(tag in direct for tag, _ in token.options)
            if best in direct:
                counts["gold_top1_overall"] += best_p > token.keep
                counts["gold_top1_overall_blocked_by_tag_gate"] += best_p > token.keep and token.detect >= 0.5 and best_p < 0.5
    return dict(counts)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_dev_records(spelling_dir: Path) -> list[dict]:
    dropped = wiki_overlap_dev_filter(spelling_dir)
    return [
        row for row in read_jsonl(spelling_dir / "dev.jsonl")
        if row["source"] == "wiki_clean" and (row["para_id"], row.get("sent_idx", 0)) not in dropped
    ]


def observed_edit_tags(tags_dir: Path) -> set[str]:
    return {
        label for row in load_train_rounds(tags_dir, require_reference_export=False)
        for label in row["labels"] if label != KEEP
    }


def load_tagger(checkpoint_dir: Path, device: str, batch_size: int, observed=None):
    model, labels, payload = load_checkpoint(checkpoint_dir / "model.pt")
    meta = payload["meta"]
    del payload
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    collator = GectorCollator(tokenizer, {label: i for i, label in enumerate(labels)}, meta["max_len"])
    return BatchedTagger(model, collator, labels, torch.device(device), batch_size, observed), meta


def calibrate(checkpoint_dir: Path, spelling_dir: Path, tags_dir: Path, device: str, batch_size: int) -> dict:
    observed = observed_edit_tags(tags_dir)
    tagger, meta = load_tagger(checkpoint_dir, device, batch_size, observed)
    punct_mode = meta["punct_mode"]
    select_path = spelling_dir / "select.jsonl"
    select = read_jsonl(select_path)
    if not select or any(row["source"] != "vsec" for row in select):
        raise ValueError("Select must contain VSEC records")
    scorer = VsecScorer(select, punct_mode)
    sentences = scorer.sentences
    print(f"[SELECT] scoring {len(select)} original sentences", flush=True)
    tagger.prime(sentences)
    print("[SELECT] first-round scores cached", flush=True)

    baseline = Thresholds("argmax", 0.5, 0.5)
    grid = {}
    finalists = [baseline, Thresholds("non_keep", 0.2, 0.05), Thresholds("non_keep", 0.2, 0.05, True)]
    for mode in ("argmax", "non_keep"):
        for mask in (False, True):
            configs = [
                Thresholds(mode, detect, tag, mask) for detect in (0.2, 0.35, 0.5, 0.65, 0.8)
                for tag in (0.05, 0.1, 0.2, 0.3, 0.5)
            ]
            grid.update({config: scorer.score(tagger.decode(sentences, config, 1)) for config in configs})
            ranked = sorted(configs, key=lambda config: (grid[config]["f1"], grid[config]["precision"]), reverse=True)
            finalists.extend(ranked[:2])
            conservative = next((config for config in ranked if grid[config]["precision"] >= grid[baseline]["precision"]), None)
            if conservative is not None:
                finalists.append(conservative)

    clean = [tuple(tokenize(row["text"], punct_mode)) for row in clean_dev_records(spelling_dir)]
    iterations = []
    for config in dict.fromkeys(finalists):
        predictions = tagger.decode(sentences, config, MAX_ROUNDS)
        clean_predictions = tagger.decode(clean, config, MAX_ROUNDS)
        result = {
            "thresholds": asdict(config),
            "select": scorer.score(predictions),
            "wiki_clean_dev": {
                "n_sentences": len(clean),
                "n_changed": sum(pred != orig for pred, orig in zip(clean_predictions, clean, strict=True)),
            },
        }
        iterations.append(result)
        print(json.dumps(result), flush=True)

    return {
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "checkpoint_epoch": meta.get("best_epoch"),
        "checkpoint_sha256": sha256(checkpoint_dir / "model.pt"),
        "select_sha256": sha256(select_path),
        "punct_mode": punct_mode,
        "diagnostics": rank_diagnostics(sentences, scorer.slots, tagger),
        "diagnostics_masked": rank_diagnostics(sentences, scorer.slots, tagger, masked=True),
        "zero_sample_edit_tags": sum(label != KEEP and label not in observed for label in tagger.labels),
        "one_round_grid": [{"thresholds": asdict(config), "select": result} for config, result in grid.items()],
        "iterative_finalists": iterations,
        "best_select_f1": max(iterations, key=lambda row: (row["select"]["f1"], row["select"]["precision"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--tags-dir", type=Path, default=Path("data/vi/generated/spelling_tags"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch-size must be positive")
    torch.set_num_threads(args.threads)
    result = calibrate(args.checkpoint_dir, args.spelling_dir, args.tags_dir, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[REPORT] {args.output}", flush=True)


if __name__ == "__main__":
    main()
