"""Replay context_v1 outputs. VGEC uses a conservative whole-record approximation."""
import json
from pathlib import Path
from vi.semantic_trial import term_risk
from vi.evaluation.grammar_step0 import load_vgec_decision_jsonl, evaluate_vgec_decision


def main():
    root = Path("runs/vi/semantic_audit/context_v1")
    decision = json.loads((root / "decision_trial.json").read_text(encoding="utf8"))
    wiki = json.loads((root / "wiki_trial.json").read_text(encoding="utf8"))
    rows = wiki["sentence_items"]
    records = load_vgec_decision_jsonl("data_vi/vgec_probe_decision.jsonl")
    data = decision["error_items"] + decision["clean_items"]
    index = {x["para_id"]: x for x in data}
    if (len(records), len(index), len(data), len(rows), len({x["para_id"] for x in rows}),
            len({(x["para_id"], x["sent_id"]) for x in rows})) != (228,228,228,1726,478,1726):
        raise ValueError("Unexpected v1 report sizes or duplicate IDs")
    blocked = []

    def replay(x, dataset):
        risk = term_risk(x["source"], x["prediction"])
        if risk:
            blocked.append(dict(x, reason=risk, dataset=dataset))
            return x["source"]
        return x["prediction"]

    preds = []
    for record in records:
        x = index[f"vgec_{record.record_id:05d}"]
        if x["source"] != record.text:
            raise ValueError(x["para_id"])
        preds.append(replay(x, "decision"))
    scores = evaluate_vgec_decision(records, preds)
    remaining = []
    for row in rows:
        pred = replay(row, "wiki")
        if row["changed"] and pred != row["source"]:
            remaining.append(row)
    summary = dict(errors=scores["errors_overall"], clean=scores["clean_label_0"],
                   wiki_changed=len({x["para_id"] for x in remaining}),
                   wiki_blocked=sum(x["dataset"] == "wiki" for x in blocked),
                   decision_blocked=sum(x["dataset"] == "decision" for x in blocked))
    out = root.parent / "context_v2_replay.json"
    out.write_text(json.dumps(dict(summary=summary, blocked=blocked, remaining_wiki=remaining),
                              ensure_ascii=False, indent=2), encoding="utf8")
    print(summary)
    print(out.resolve())


if __name__ == "__main__":
    main()
