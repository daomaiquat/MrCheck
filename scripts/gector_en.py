from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from en.data.m2_loader import detokenize         
except ImportError:                                  
    from en.data.m2_dev_loader import detokenize

DATA = ROOT / "data" / "processed" / "en"
OUT = ROOT / "outputs" / "evaluation" / "gector_en"
MODEL = "gotutiyan/gector-roberta-base-5k"
KEEP_GRID = (0.0, 0.2, 0.4)
MINERR_GRID = (0.0, 0.2, 0.4, 0.6)
AUTHOR = (0.3, 0.6)                           
EXTENSION = tuple((k, m) for k in (0.4, 0.5, 0.6, 0.7) for m in (0.6, 0.7, 0.8))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def merge(text, spans, choices):
    out, pos = [], 0
    for (s, e), c in zip(spans, choices):
        out.append(text[pos:s])
        out.append(c)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def tag(kc: float, me: float) -> str:
    return f"kc{kc:.1f}_me{me:.1f}"


def main():
    ap = argparse.ArgumentParser(description="GECToR on TUNE/FINAL for a grid of thresholds")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--verb-file", type=Path, default=ROOT / "data" / "verb-form-vocab.txt")
    ap.add_argument("--splits", nargs="+", default=["tune", "final"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-iteration", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="first N paragraphs per split (testing)")
    args = ap.parse_args()

    import spacy
    import torch
    from gector.modeling import GECToR
    from gector.predict import load_verb_dict, predict
    from transformers import AutoTokenizer

    if not args.verb_file.exists():
        sys.exit(f"Missing {args.verb_file}. Download: "
                 "https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  model={args.model}", flush=True)
    model = GECToR.from_pretrained(args.model).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encode, decode = load_verb_dict(str(args.verb_file))
    nlp = spacy.blank("en")                          

    configs = sorted({(k, m) for k in KEEP_GRID for m in MINERR_GRID} | {AUTHOR} | set(EXTENSION))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"model": args.model, "n_iteration": args.n_iteration, "batch_size": args.batch_size,
                "tokenizer": "spacy.blank('en')", "spacy": spacy.__version__, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                "grid": [tag(k, m) for k, m in configs],
                "grid_note": "13 base settings + extension towards high kc/me (optimum of the first TUNE run was at "
                             "the corner kc0.4_me0.6); widened before any FINAL scoring",
                "runs": {}}

    for split in args.splits:
        paras = read_jsonl(DATA / f"{split}.paragraphs.jsonl")
        if args.limit:
            paras = paras[: args.limit]
        if paras and "-p" not in paras[0]["para_id"]:
            sys.exit(f"{DATA} does not hold the exported data (para_id {paras[0]['para_id']!r}).")
        sents, where = [], []
        for p in paras:
            for k, (s, e) in enumerate(p["sent_spans"]):
                sents.append(p["text"][s:e])
                where.append(p["para_id"])
        toks = [[t.text for t in nlp(s) if not t.is_space] for s in sents]
        srcs = [" ".join(t) for t in toks]
        print(f"\n[{split}] {len(paras)} paragraphs, {len(sents)} sentences", flush=True)

        for kc, me in configs:
            t0 = time.time()
            with torch.inference_mode():
                hyps = predict(model, tokenizer, srcs, encode, decode, keep_confidence=kc,
                               min_error_prob=me, n_iteration=args.n_iteration, batch_size=args.batch_size)
            outs, changed = [], 0
            for s, src, h in zip(sents, srcs, hyps):
                if h.split() == src.split():
                    outs.append(s)                 
                else:
                    outs.append(detokenize(h.split()))
                    changed += 1
            by_para = {}
            for pid, o in zip(where, outs):
                by_para.setdefault(pid, []).append(o)
            rows = [{"para_id": p["para_id"],
                     "text": merge(p["text"], [tuple(x) for x in p["sent_spans"]], by_para[p["para_id"]])}
                    for p in paras]
            name = f"{split}.{tag(kc, me)}"
            write_jsonl(OUT / f"{name}.jsonl", rows)
            manifest["runs"][name] = {"sentences": len(sents), "sentences_changed": changed,
                                      "seconds": round(time.time() - t0, 1)}
            print(f"  {tag(kc, me)}: changed {changed}/{len(sents)} sentences  ({time.time() - t0:.0f}s)",
                  flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
