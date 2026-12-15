"""Development only. Preserve every reference and original scoring."""
import argparse
from collections import Counter
import csv
import json
from vi.evaluation.v6_compare import ROOT, decision, wiki, model, evaluate_vgec_decision
from vi.evaluation.lora_vs_zeroshot import normalize_nfc, tokenize, token_edits
from vi.semantic_v61 import suggest, SemanticV61


def misses(report):
    rows = report["error_items"]
    counts = Counter(x["source"] for x in rows)
    for x in rows:
        def tokens(s):
            return tokenize(normalize_nfc(s), "keep")
        src = tokens(x["source"])
        gold = token_edits(src, tokens(x["nearest_ref"]))
        left = gold - token_edits(src, tokens(x["prediction"]))
        if len(left) != x["fn"]:
            raise ValueError(x["para_id"])
        for i, j, replacement in sorted(left):
            op = "insert" if i == j else "delete" if not replacement else "replace"
            yield dict(id=x["para_id"], label=x["label_name"], op=op, start=i, end=j,
                       before=" ".join(src[i:j]), after=" ".join(replacement),
                       review_note=x["nearest_ref"].lstrip().startswith("("),
                       repeated_source=counts[x["source"]] > 1, source=x["source"],
                       v6=x["prediction"], nearest=x["nearest_ref"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="store_true", help="Recheck only the proposed changes on CPU")
    args = p.parse_args()
    records, rows = decision(ROOT)
    clean = wiki(ROOT)
    changes = []
    for row in rows + clean:
        row["v61"], rule = suggest(row["source"], row["v6"])
        if row["v61"] != row["v6"]:
            changes.append(dict(row, new_rule=rule))
    if args.model:
        pipe = SemanticV61(model())
        for row in changes:
            actual = pipe.process_paragraph(row["source"], row["id"])["corrected_text"]
            if actual != row["v61"]:
                raise ValueError("CPU mismatch " + row["id"])
        print("CPU changes verified", len(changes))
    out = ROOT/"context_v61"
    out.mkdir(exist_ok=True, parents=True)
    result = dict(changes=changes, checked_on_cpu=args.model)
    for name in ("v6", "v61"):
        report = evaluate_vgec_decision(records, [r[name] for r in rows])
        e = report["errors_overall"]
        result[name] = dict(e, clean_changed=report["clean_label_0"]["changed"],
                            wiki_changed=sum(r[name] != r["source"] for r in clean))
        print(name, result[name])
        if name == "v6":
            edits = list(misses(report))
            if len(edits) != e["fn"]:
                raise ValueError("Missing edit count mismatch")
            print("FN by operation", Counter(x["op"] for x in edits))
            print("FN by label", Counter(x["label"] for x in edits))
            with (out/"misses.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(edits[0]))
                w.writeheader()
                w.writerows(edits)
    for row in changes:
        print(row["id"], row["new_rule"], row["v61"])
    (out/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(out.resolve())


if __name__ == "__main__":
    main()
