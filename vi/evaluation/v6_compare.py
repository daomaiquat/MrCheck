"""Offline comparison. Only use the decision and tune splits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from common.paragraph_merger import merge_sentence_spans
from vi.data import read_paragraphs_jsonl
from vi.evaluation.v56_replay import ROOT, read, load_vgec_decision_jsonl, evaluate_vgec_decision
from vi.semantic_v56 import choose, safe_parts
from vi.semantic_v6 import replay, SemanticV6


def guarded(s, base, provider=None):
    t, _ = choose(s, base, provider)
    return base if t != base and safe_parts(s, t) is None else t


def model():
    from vi.pipeline import VietnamesePipeline, BartphoGrammarGenerator
    from vi.syntax_trial import load_parser
    gen = BartphoGrammarGenerator(device="cpu", local_files_only=True)
    return SemanticV6(VietnamesePipeline(gen, semantic_trial=True, protect_terms=True,
                                        structure_trial=True, syntax_parser=load_parser()))


def decision(root):
    records = load_vgec_decision_jsonl("data_vi/vgec_probe_decision.jsonl")
    reports = read(root/"context_v52_decision/331b0c2e008a15cc/comparison_v52.json")["reports"]
    extra = read(root/"context_v55/8dee36ef3e66cb29/full204.json")
    pairs = {r["id"]: r for r in extra["items"]}
    ids = [f"vgec_{r.record_id:05d}" for r in records]

    def index(d):
        rows = d["clean_items"] + d["error_items"]
        lookup = {r["para_id"]: r for r in rows}
        if (len(rows) != 228 or set(lookup) != set(ids)
                or any(lookup[k]["source"] != r.text for k, r in zip(ids, records))):
            raise ValueError("Decision cache mismatch")
        return {k: v["prediction"] for k, v in lookup.items()}

    base, first, second = [index(reports[k]) for k in ("V4", "V5", "V5.2_raw")]
    saved = index(extra["reports"]["v54"])
    if (len(set(ids)) != 228 or len(records) != 228 or len(pairs) != 204
            or len(extra["items"]) != 204
            or set(pairs) != {k for k, r in zip(ids, records) if saved[k] == r.text}):
        raise ValueError("Unexpected decision split or fallback coverage")
    items = []
    for k, r in zip(ids, records):
        s, b = r.text, base[k]
        if k in pairs and pairs[k]["source"] != s:
            raise ValueError("Source mismatch " + k)

        def provider(stage, text):
            if stage == "context":
                return first[k], second[k]
            return pairs[k]["a"], pairs[k]["b"]

        if choose(s, b, lambda stage, text: provider(stage, text) if stage == "context" else None)[0] != saved[k]:
            raise ValueError("Intermediate cache mismatch " + k)
        t, why = replay(s, b)
        items.append(dict(id=k, source=s, v4=b, local56=guarded(s, b),
                          cached56=guarded(s, b, provider), v6=t, rule=why))
    return records, items


def wiki(root):
    saved = defaultdict(list)
    for item in read(root/"context_v4/wiki_trial.json")["sentence_items"]:
        saved[item["para_id"]].append(item)
    items = []
    for r in read_paragraphs_jsonl("data_vi/paragraphs_tune.jsonl"):
        if r.origin != "wiki_clean" or r.split != "tune":
            continue
        parts = sorted(saved[r.para_id], key=lambda v: v["sent_id"])
        if ([x["source"] for x in parts] != [r.text[a:b] for a, b in r.sent_spans]
                or [x["sent_id"] for x in parts] != list(range(len(parts)))):
            raise ValueError("Wiki mismatch " + r.para_id)
        b = merge_sentence_spans(r.text, r.sent_spans, [p["prediction"] for p in parts])
        t, why = replay(r.text, b)
        items.append(dict(id=r.para_id, source=r.text, v4=b, local56=guarded(r.text, b), v6=t, rule=why))
    if len(items) != 478 or len(saved) != 478:
        raise ValueError("Unexpected wiki size")
    return items


def probes(root):
    result = {}
    for name, path in [("diagnostic80", root/"context_v4/diagnostic_80.json"),
                       ("probe40", root/"context_v54/probe_v4.json")]:
        if not path.exists():
            continue
        counts = dict(errors=0, clean=0, v4_exact=0, v6_exact=0, v4_changed=0, v6_changed=0)
        for r in read(path)["items"]:
            if name == "probe40":
                s, b = r["source"], r["v4"]
            else:
                s, b = r["v4"]["source_text"], r["v4"]["corrected_text"]
            t, _ = replay(s, b)
            if s == r["gold"]:
                counts["clean"] += 1
                counts["v4_changed"] += b != s
                counts["v6_changed"] += t != s
            else:
                counts["errors"] += 1
                counts["v4_exact"] += b == r["gold"]
                counts["v6_exact"] += t == r["gold"]
        result[name] = counts
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", action="store_true", help="Also run V6 on CPU with cached weights")
    parser.add_argument("--demo", action="store_true", help="Interactive CPU demo, no evaluation data")
    args = parser.parse_args()
    if args.demo:
        pipe = model()
        while True:
            try:
                text = input("Nhập câu (Enter để thoát)> ")
            except EOFError:
                return
            if not text.strip():
                return
            result = pipe.process_paragraph(text)
            print(result["corrected_text"], [r.get("gen_source") for r in result["selections"]])
    records, rows = decision(args.root)
    clean = wiki(args.root)
    if args.model:
        pipe = model()
        for i, row in enumerate(rows + clean, 1):
            row["cpu"] = pipe.process_paragraph(row["source"], row["id"])["corrected_text"]
            if i % 10 == 0 or i == 706:
                print(i, "/706", flush=True)
    summary = {}
    for name in ["v4", "local56", "cached56", "v6"] + (["cpu"] if args.model else []):
        report = evaluate_vgec_decision(records, [r[name] for r in rows])
        e = report["errors_overall"]
        stats = {k: e[k] for k in ("exact_gold", "tp", "fp", "fn", "edit_precision", "edit_recall", "edit_f1")}
        stats["clean_changed"] = report["clean_label_0"]["changed"]
        stats["wiki_changed"] = None if name == "cached56" else sum(r[name] != r["source"] for r in clean)
        summary[name] = stats
        print(name, stats)
    changes = [r for r in rows + clean if any(r[k] != r["v6"] for k in ("v4","local56","cached56","cpu") if k in r)]
    diffs = dict(v6_vs_cached56=sum(r["v6"] != r["cached56"] for r in rows),
                 cpu_vs_replay=sum(r["v6"] != r["cpu"] for r in rows+clean) if args.model else None)
    checks = probes(args.root)
    print(diffs, checks)
    out = args.root/"context_v6"/("cpu.json" if args.model else "replay.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, differences=diffs, probes=checks, changes=changes),
                              ensure_ascii=False, indent=2), encoding="utf8")
    print(out.resolve())


if __name__ == "__main__":
    main()
