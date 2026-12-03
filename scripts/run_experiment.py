"""Week-1 identity baseline: python -m scripts.run_experiment --run A ..."""
import argparse
from pathlib import Path
import json
from common.invariants import check_invariants
from common.manifest import make_manifest, write_json
from common.paragraph_merger import merge_sentence_spans
from common.schema import ParagraphRecord, SelectionItem, SelectionRecord
from common.sentence_splitter import split_sentences_with_spans
from vi.data.schema import validate_prepared_text


def run_a(input_path, output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = sentences = 0
    ids = set()
    with Path(input_path).open(encoding="utf-8") as source, \
            (output_dir / "selection.jsonl").open("w", encoding="utf-8", newline="\n") as selections, \
            (output_dir / "paragraphs_corrected.jsonl").open("w", encoding="utf-8", newline="\n") as outputs:
        for line in source:
            if not line.strip():
                continue
            record = ParagraphRecord.model_validate_json(line)
            validate_prepared_text(record)
            if record.para_id in ids:
                raise ValueError(f"Duplicate para_id: {record.para_id}")
            ids.add(record.para_id)
            spans = split_sentences_with_spans(record.text)
            if [tuple(span) for span in spans] != record.sent_spans:
                raise ValueError(f"Stale sentence spans: {record.para_id}")
            chosen = [record.text[s:e] for s, e in spans]
            corrected = merge_sentence_spans(record.text, spans, chosen)
            check_invariants(record.text, spans, chosen, corrected)
            selection = SelectionRecord(
                para_id=record.para_id,
                selections=[
                    SelectionItem(sent_id=i, chosen=text, reason="run_A_original", n_filtered=0)
                    for i, text in enumerate(chosen)
                ],
            )
            selections.write(selection.model_dump_json() + "\n")
            outputs.write(json.dumps({"para_id": record.para_id, "text": corrected}, ensure_ascii=False) + "\n")
            count += 1
            sentences += len(spans)
    if count == 0:
        raise ValueError("Run A needs at least one record")
    summary = {"run": "A", "paragraphs": count, "sentences": sentences,
               "identity_passed": count, "invariants_passed": count}
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "manifest.json", make_manifest(
        run="A", seed=seed, inputs=[input_path], config={"selection": "original"}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["A"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_a(args.input, args.output, args.seed), ensure_ascii=False))
