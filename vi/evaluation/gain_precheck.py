"""Build 500 unique clean/noisy TUNE sentence pairs and measure embedding jitter.

This Week-1 check measures a noise floor, not the later candidate-ranking AUC.
Lambda remains zero until both checks have been completed on TUNE.
"""
import argparse
from pathlib import Path
import json
import math
import random
from common.manifest import make_manifest, write_json
from common.sentence_splitter import split_sentences_with_spans


def build_pairs(records, n=500, seed=42):
    from vi.data.wiki_noise import inject_spelling_noise
    eligible = []
    seen = set()
    for record in records:
        if record.split != "tune" or record.origin != "wiki_clean":
            continue
        spans = split_sentences_with_spans(record.text)
        for i, (start, end) in enumerate(spans):
            clean = record.text[start:end]
            if clean in seen or len(clean.split()) < 6 or len(spans) < 2:
                continue
            seen.add(clean)
            ns, ne = spans[i + 1 if i + 1 < len(spans) else i - 1]
            eligible.append((record.para_id, i, clean, record.text[ns:ne]))
    random.Random(seed).shuffle(eligible)
    pairs = []
    for para_id, sent_id, clean, neighbor in eligible:
        level = ("A", "B", "C")[len(pairs) % 3]
        noisy, slots = inject_spelling_noise(clean, level=level, seed=seed + len(pairs))
        if not slots or noisy == clean:
            continue
        pairs.append({"para_id": para_id, "sent_id": sent_id, "split": "tune",
                      "level": level, "clean": clean, "noisy": noisy, "neighbor": neighbor})
        if len(pairs) == n:
            break
    if len(pairs) != n:
        raise ValueError(f"Need {n} unique eligible TUNE sentences; found {len(pairs)}")
    return pairs


def cosine(left, right):
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    norm = math.sqrt(sum(float(a) ** 2 for a in left) * sum(float(b) ** 2 for b in right))
    if not norm:
        raise ValueError("Cannot score a zero vector")
    return max(-1.0, min(1.0, dot / norm))


def describe(values):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected finite non-empty observations")
    values = sorted(values)
    def quantile(p):
        index = (len(values) - 1) * p
        low = math.floor(index)
        high = math.ceil(index)
        return values[low] + (values[high] - values[low]) * (index - low)
    return {"n": len(values), "mean": sum(values) / len(values), "min": values[0],
            "p50": quantile(.5), "p95": quantile(.95), "max": values[-1]}


def measure_jitter(pairs, encoder):
    clean = encoder.encode([p["clean"] for p in pairs])
    noisy = encoder.encode([p["noisy"] for p in pairs])
    neighbors = encoder.encode([p["neighbor"] for p in pairs])
    if not (len(clean) == len(noisy) == len(neighbors) == len(pairs)):
        raise ValueError("Encoder returned wrong number of vectors")
    details = []
    for row, a, b, c in zip(pairs, clean, noisy, neighbors):
        similarity = cosine(a, b)
        drift = cosine(b, c) - cosine(a, c)
        details.append({**row, "clean_noisy_cosine": similarity,
                        "embedding_distance": 1 - similarity,
                        "neighbor_cosine_drift": drift})
    def summary(rows):
        return {"clean_noisy_cosine": describe([r["clean_noisy_cosine"] for r in rows]),
                "embedding_distance": describe([r["embedding_distance"] for r in rows]),
                "absolute_neighbor_drift": describe([abs(r["neighbor_cosine_drift"]) for r in rows])}
    return {"overall": summary(details),
            "by_level": {level: summary([r for r in details if r["level"] == level])
                         for level in ("A", "B", "C") if any(r["level"] == level for r in details)},
            "encoder": encoder.diagnostics(), "lambda": 0,
            "gain_status": "disabled_pending_TUNE_candidate_AUC_and_noise_floor_comparison",
            "details": details}


def ranking_auc(positive_scores, negative_scores):
    """Tie-aware AUC for the later candidate-quality precheck, without sklearn."""
    if not positive_scores or not negative_scores:
        raise ValueError("AUC needs positive and negative candidates")
    return sum((a > b) + .5 * (a == b) for a in positive_scores for b in negative_scores) / (
        len(positive_scores) * len(negative_scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="TUNE paragraphs JSONL, including wiki_clean")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", required=True, choices=["sbert", "fasttext"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--revision", help="Required immutable HF revision for SBERT")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.backend == "sbert" and not args.revision:
        parser.error("SBERT requires --revision")
    from vi.data import read_paragraphs_jsonl
    from vi.embedding_model import VietnameseSBERT, FastTextEmbedding
    pairs = build_pairs(read_paragraphs_jsonl(args.input), n=args.n, seed=args.seed)
    models = {args.backend: {"path": args.model_path, "revision": args.revision}}
    inputs = [args.input]
    if args.backend == "sbert":
        import torch
        torch.manual_seed(args.seed)
        torch.set_num_threads(4)
        encoder = VietnameseSBERT(args.model_path, revision=args.revision,
                                  local_files_only=args.local_files_only)
    else:
        encoder = FastTextEmbedding(args.model_path)
        inputs.append(args.model_path)  # Binary content hash is the FastText revision.
    result = measure_jitter(pairs, encoder)
    write_json(Path(args.output) / "report.json", result)
    write_json(Path(args.output) / "manifest.json", make_manifest(
        run="embedding_jitter", seed=args.seed, inputs=inputs, models=models,
        config={"backend": args.backend, "n": args.n, "pair_sampling": "unique_clean_TUNE_sentences",
                "lambda": 0, "noise_levels": ["A", "B", "C"]}))
    print(json.dumps(result["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
