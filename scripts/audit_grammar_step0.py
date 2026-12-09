"""CPU-only audit of grammar training edits grouped by template."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from common.manifest import write_json
from vi.evaluation.grammar_edits import NUMBER, edit_spans, edit_tokens, is_function_word
from vi.finetune.train_lora import load_finetune_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default="data_vi/grammar_model/train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples-per-template", type=int, default=5)
    args = parser.parse_args()
    if args.examples_per_template < 0:
        parser.error("--examples-per-template must be non-negative")

    counts = defaultdict(Counter)
    examples = defaultdict(list)
    pairs = load_finetune_pairs(args.train_file)
    for pair in pairs:
        group = counts[pair.template]
        group["pairs"] += 1
        group["identity_pairs"] += pair.source == pair.target
        source, target = edit_tokens(pair.source), edit_tokens(pair.target)
        lost = Counter(t.casefold() for t in source) - Counter(t.casefold() for t in target)
        for kind, i, j, k, end in edit_spans(source, target):
            group[f"{kind}_spans"] += 1
            removed = Counter(t.casefold() for t in source[i:j]) & lost
            lost -= removed
            if not removed:
                continue
            removed_numbers = sum(count for token, count in removed.items() if NUMBER.search(token))
            removed_function = sum(count for token, count in removed.items() if is_function_word(token))
            removed_content = sum(count for token, count in removed.items()
                                  if token.isalpha() and not is_function_word(token))
            group[f"{kind}_lost_numeric_tokens"] += removed_numbers
            group[f"{kind}_lost_function_tokens"] += removed_function
            group[f"{kind}_lost_other_word_tokens"] += removed_content
            if (removed_numbers or removed_content) and len(examples[pair.template]) < args.examples_per_template:
                examples[pair.template].append({
                    "kind": kind, "lost_tokens": dict(removed), "source": pair.source,
                    "target": pair.target, "replacement": target[k:end],
                })

    write_json(args.output, {
        "train_file": str(args.train_file),
        "pairs": len(pairs),
        "identity_pairs": sum(group["identity_pairs"] for group in counts.values()),
        "token_categories": "Surface heuristics. Other words and compound fragments require manual review.",
        "by_template": {name: dict(group) for name, group in sorted(counts.items())},
        "examples": dict(examples),
    })
    print(json.dumps({"pairs": len(pairs), "output": str(args.output)}))


if __name__ == "__main__":
    main()
