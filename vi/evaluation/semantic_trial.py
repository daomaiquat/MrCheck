"""Paired evaluation with one model call per paragraph. Development sets only."""
import argparse
from pathlib import Path
from common.manifest import write_json
from vi.pipeline import VietnamesePipeline, BartphoGrammarGenerator
from vi.data import read_paragraphs_jsonl
from vi.evaluation.grammar_step0 import (
    evaluate_clean_paragraphs, evaluate_vgec_decision, load_vgec_decision_jsonl,
)


class SharedPool:
    def __init__(self, generator):
        self.generator = generator
        self.max_edit_ratio = generator.max_edit_ratio
        self.last = None
        self.pool = None

    def candidate_pool(self, paragraph):
        if self.last != paragraph:
            self.pool = self.generator.candidate_pool(paragraph)
            self.last = paragraph
        return self.pool


def evaluate(generator, out, compare_terms=False, structure=False, syntax_parser=None):
    shared = SharedPool(generator)
    syntax = syntax_parser is not None
    pipes = [VietnamesePipeline(shared, semantic_trial=syntax or structure or compare_terms or flag,
                                protect_terms=syntax or structure or (compare_terms and flag),
                                structure_trial=syntax or (structure and flag),
                                syntax_parser=syntax_parser if flag else None) for flag in (False, True)]
    records = load_vgec_decision_jsonl("data_vi/vgec_probe_decision.jsonl")
    wiki = [x for x in read_paragraphs_jsonl("data_vi/paragraphs_tune.jsonl")
            if x.origin == "wiki_clean" and x.split == "tune"]
    if (len(records), len(wiki)) != (228, 478):
        raise ValueError("Expected 228 decision and 478 clean Wiki paragraphs")
    diffs = []
    summary = {"comparison": "v3_vs_v4" if syntax else "v2_vs_v3" if structure else "v1_vs_v2" if compare_terms else "original_vs_v1"}
    for name, rows in (("decision", records), ("wiki", wiki)):
        predictions = [[], []]
        for i, row in enumerate(rows, 1):
            key = f"vgec_{row.record_id:05d}" if name == "decision" else row.para_id
            pair = [pipe.process_paragraph(row.text, para_id=key) for pipe in pipes]
            for target, result in zip(predictions, pair):
                if name == "decision":
                    target.append(result["corrected_text"])
                else:
                    choices = result["selections"]
                    if [s["source"] for s in choices] != [row.text[a:b] for a,b in row.sent_spans]:
                        raise ValueError(f"Sentence alignment mismatch: {key}")
                    target.extend(s["chosen"] for s in choices)
            if pair[0]["corrected_text"] != pair[1]["corrected_text"]:
                diffs.append(dict(dataset=name, id=key, baseline=pair[0], trial=pair[1]))
            if i % 10 == 0 or i == len(rows):
                print(name, i, "/", len(rows), flush=True)
        for mode, values in zip(("baseline", "trial"), predictions):
            tag = name + "_" + mode
            if name == "decision":
                report = evaluate_vgec_decision(rows, values)
                summary[tag] = dict(report["errors_overall"], clean=report["clean_label_0"]["changed"])
            else:
                report = evaluate_clean_paragraphs(rows, values)
                summary[tag] = report["all"]["paragraphs_changed"]
            write_json(out / (tag + ".json"), report)
            print(tag, summary[tag])
        write_json(out / "comparison.json", dict(summary=summary, differences=diffs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-terms", action="store_true")
    group.add_argument("--compare-structure", action="store_true")
    args = parser.parse_args()
    out = Path("runs/vi/semantic_audit") / ("context_v3" if args.compare_structure else "context_v2" if args.compare_terms else "context_v1")
    out.mkdir(exist_ok=True, parents=True)
    evaluate(BartphoGrammarGenerator(device=args.device, local_files_only=args.local_files_only), out, args.compare_terms, args.compare_structure)
    print((out / "comparison.json").resolve())
