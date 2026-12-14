"""Compare real v3/v4 pipelines on diagnostics or VGEC decision and Wiki tune."""
import argparse
import json
from pathlib import Path
from common.manifest import write_json
from vi.pipeline import VietnamesePipeline, BartphoGrammarGenerator
from vi.syntax_trial import load_parser
from vi.evaluation.semantic_trial import SharedPool, evaluate


def diagnostic(generator, parser, root, out):
    shared = SharedPool(generator)
    pipes = {k: VietnamesePipeline(shared, semantic_trial=True, protect_terms=True,
                                   structure_trial=True, syntax_parser=p)
             for k, p in (("v3", None), ("v4", parser))}
    rows = []
    summary = {}
    for size, filename in [(32, "syntax_v4_probe.json"), (48, "syntax_v4_48.json")]:
        items = json.loads((root / filename).read_text(encoding="utf-8-sig"))["items"]
        if len(items) != size:
            raise ValueError(filename)
        for item in items:
            text = item["source"]
            key = f"{size}_{item['id']}"
            pair = {k: pipe.process_paragraph(text, para_id=key) for k, pipe in pipes.items()}
            a, b = (pair[k]["corrected_text"] for k in ("v3", "v4"))
            gold = item["gold"]
            clean = text == gold
            stats = summary.setdefault(str(size), dict(errors=0, clean=0, v3_exact=0,
                v4_exact=0, v3_clean_changed=0, v4_clean_changed=0, gained=0, lost=0))
            if clean:
                stats["clean"] += 1
                stats["v3_clean_changed"] += a != text
                stats["v4_clean_changed"] += b != text
            else:
                stats["errors"] += 1
                stats["v3_exact"] += a == gold
                stats["v4_exact"] += b == gold
                stats["gained"] += a != gold and b == gold
                stats["lost"] += a == gold and b != gold
            rows.append(dict(id=key, gold=gold, **pair))
            if a != b:
                print(key, a, "=>", b, flush=True)
    write_json(out / "diagnostic_80.json", dict(summary=summary, items=rows))
    print(summary)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--full", action="store_true", help="Run decision and Wiki tune instead")
    opts = args.parse_args()
    root = Path("runs/vi/semantic_audit")
    out = root / "context_v4"
    out.mkdir(parents=True, exist_ok=True)
    parser = load_parser()
    generator = BartphoGrammarGenerator(device="cpu", local_files_only=True)
    if opts.full:
        evaluate(generator, out, syntax_parser=parser)
    else:
        diagnostic(generator, parser, root, out)
    print(out.resolve())
