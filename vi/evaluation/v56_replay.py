"""Validate V5.6 against saved development predictions. No API or inference."""
import argparse
import json
from pathlib import Path
from vi.semantic_v56 import choose, safe_parts
from vi.evaluation.lora_vs_zeroshot import evaluate_vgec_decision, load_vgec_decision_jsonl

ROOT = Path("runs/vi/semantic_audit")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    dataset = load_vgec_decision_jsonl("data_vi/vgec_probe_decision.jsonl")
    v52 = read(root/"context_v52_decision/331b0c2e008a15cc/comparison_v52.json")
    v55 = read(root/"context_v55/8dee36ef3e66cb29/full204.json")
    pairs = {r["id"]:r for r in v55["items"]}
    ids = [f"vgec_{x.record_id:05d}" for x in dataset]
    if len(set(ids)) != 228 or len(dataset) != 228 or len(pairs) != 204:
        raise ValueError("Unexpected decision split")

    def index(report):
        rows = report["clean_items"] + report["error_items"]
        lookup = {r["para_id"]:r for r in rows}
        if (len(rows) != 228 or set(lookup) != set(ids)
                or any(lookup[k]["source"] != x.text for k,x in zip(ids,dataset))):
            raise ValueError("Mismatched cache")
        return {k:r["prediction"] for k,r in lookup.items()}

    base, first, second = (index(v52["reports"][k]) for k in ("V4","V5","V5.2_raw"))
    saved = index(v55["reports"]["v54"])
    if set(pairs) != {k for k,r in zip(ids,dataset) if saved[k] == r.text}:
        raise ValueError("Fallback coverage mismatch")
    raw, guarded, blocked = [], [], []
    for k,r in zip(ids,dataset):
        def provider(stage, text):
            if stage == "context":
                return first[k], second[k]
            if k not in pairs or pairs[k]["source"] != text:
                raise ValueError("Source mismatch")
            return pairs[k]["a"], pairs[k]["b"]
        if k in pairs and pairs[k]["source"] != r.text:
            raise ValueError("Source mismatch")
        initial, _ = choose(r.text,base[k],lambda stage,t: provider(stage,t) if stage=="context" else None)
        if initial != saved[k]:
            raise ValueError("V5.4 mismatch at " + k)
        t,why = choose(r.text,base[k],provider)
        raw.append(t)
        if t != base[k] and safe_parts(r.text,t) is None:
            blocked.append(dict(id=k,rule=why,source=r.text,proposal=t))
            t = base[k]
        guarded.append(t)
    summary = {}
    for name,values in [("v4",[base[k] for k in ids]),("replay",raw),("guarded",guarded)]:
        report = evaluate_vgec_decision(dataset,values)
        summary[name] = dict(report["errors_overall"],clean=report["clean_label_0"]["changed"])
        print(name,summary[name])
    print("Blocked", [x["id"] for x in blocked])
    folder = root/"context_v56"
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/"boundary_check.json"
    path.write_text(json.dumps(dict(summary=summary,blocked=blocked),ensure_ascii=False,indent=2),encoding="utf8")
    print(path.resolve())


if __name__ == "__main__":
    main()
