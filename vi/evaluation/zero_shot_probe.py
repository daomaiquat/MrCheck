"""Run the fixed 20-sentence G1-G5 diagnostic; never use it for tuning."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import random
from common.manifest import make_manifest, write_json


def load_probe(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = {g: sum(r["template"] == g for r in rows) for g in ("G1", "G2", "G3", "G4", "G5")}
    if len(rows) != 20 or set(counts.values()) != {4} or len({r["id"] for r in rows}) != 20:
        raise ValueError("Probe needs exactly four distinct rows per G1-G5 template")
    if any(r["source"] == r["gold"] for r in rows):
        raise ValueError("Probe source must contain an edit")
    return rows


def evaluate_probe(rows, predict):
    details = []
    for row in rows:
        output = predict(row["source"])
        details.append({**row, "prediction": output, "unchanged": output == row["source"],
                        "exact_gold": output == row["gold"]})
    def summary(items):
        n = len(items)
        unchanged = sum(r["unchanged"] for r in items)
        exact = sum(r["exact_gold"] for r in items)
        return {"n": n, "unchanged": unchanged, "unchanged_rate": unchanged / n,
                "exact_gold": exact, "exact_gold_rate": exact / n}
    grouped = defaultdict(list)
    for row in details:
        grouped[row["template"]].append(row)
    return {"overall": summary(details), "by_template": {g: summary(v) for g, v in grouped.items()},
            "interpretation": "Diagnostic only; unchanged rate is not a grammar-quality metric. "
                              "Exact match uses one reference; other valid corrections may exist.",
            "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/vi/fixtures/grammar_probe_20.jsonl")
    parser.add_argument("--output", default="runs/vi/week1_probe")
    parser.add_argument("--model-path", default="bmd1905/vietnamese-correction-v2")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch
    from vi.candidate_generators.bmd1905_generator import Bmd1905Generator, MODEL_ID
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rows = load_probe(args.input)
    generator = Bmd1905Generator(args.model_path, revision=args.revision,
                                num_beams=args.num_beams, device=args.device,
                                local_files_only=args.local_files_only)
    result = evaluate_probe(rows, lambda text: generator.generate(text)[0])
    out = Path(args.output)
    write_json(out / "report.json", result)
    write_json(out / "manifest.json", make_manifest(
        run="zero_shot_probe", seed=args.seed, inputs=[args.input],
        models={MODEL_ID: {"revision": args.revision, "path": args.model_path,
                           "tokenizer_revision": args.revision}},
        config={"num_beams": args.num_beams, "K": 1, "length_penalty": 1.0,
                "max_new_tokens": 128, "device": args.device, "normalization": "I.4.3"}))
    print(json.dumps(result["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
