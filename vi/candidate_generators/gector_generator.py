"""Export top-1 CPU candidates from a checksum-locked GECToR inference bundle."""
import argparse
from collections import Counter
import json
import importlib.metadata
from pathlib import Path

from common.jsonl import read_jsonl, write_jsonl
from common.manifest import file_sha256, make_manifest, write_json
from common.schema import CandidateRecord, ParagraphRecord


def read_decoder(checkpoint):
    checkpoint = Path(checkpoint)
    lock = json.loads((checkpoint / "decoder.json").read_text(encoding="utf-8"))
    files = lock["checkpoint_files_sha256"]
    if set(files) != {"model.pt", "tokenizer_config.json", "vocab.txt", "bpe.codes", "added_tokens.json"}:
        raise ValueError("Expected complete checkpoint/tokenizer hashes")
    for name, expected in files.items():
        if file_sha256(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint/tokenizer hash mismatch: {name}")
    if lock["thresholds"].get("mask_zero_samples"):
        raise ValueError("Masked decoding requires the original observed-tag inventory")
    if not 1 <= lock["max_rounds"] <= 5:
        raise ValueError("Expected one to five locked decoding rounds")
    return lock


def export_candidates(paragraphs_path, checkpoint, output, *, source="gector_keep_0p5_e8",
                      batch_size=8, threads=2, seed=42):
    import torch
    from vi.data.gector_tags import tokenize
    from vi.evaluation.calibrate_gector import Thresholds, load_tagger
    from vi.data.schema import validate_prepared_text
    from common.sentence_splitter import split_sentences_with_spans
    if source == "original" or not source or min(batch_size, threads) < 1:
        raise ValueError("A unique generated source and positive batch/threads are required")
    paragraphs = read_jsonl(paragraphs_path, ParagraphRecord)
    if not paragraphs or any(p.lang != "vi" or p.split != "tune" for p in paragraphs):
        raise ValueError("Candidate export accepts Vietnamese TUNE paragraphs only")
    if len({p.para_id for p in paragraphs}) != len(paragraphs):
        raise ValueError("Duplicate paragraph IDs")
    sentences = []
    for paragraph in paragraphs:
        validate_prepared_text(paragraph)
        if paragraph.sent_spans != [tuple(s) for s in split_sentences_with_spans(paragraph.text)]:
            raise ValueError("Stale input sentence spans")
        sentences.extend((paragraph.para_id, i, paragraph.text[s:e])
                         for i, (s, e) in enumerate(paragraph.sent_spans))
    checkpoint, out = Path(checkpoint), Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh candidate-export directory")
    lock = read_decoder(checkpoint)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    manifest = make_manifest(run="vi_gector_top1_TUNE", seed=seed,
        inputs=[paragraphs_path, checkpoint / "decoder.json"],
        config={"gen_source": source, "device": "cpu", "threads": threads,
                "batch_size": batch_size, "top_k": 1, "decoder": lock,
                "split": "tune", "scores": "not_exported"})
    manifest["status"] = "prepared_before_inference"
    manifest["checkpoint"] = lock
    manifest["libraries"]["pydantic"] = importlib.metadata.version("pydantic")
    write_json(out / "manifest.json", manifest)
    tagger, meta = load_tagger(checkpoint, "cpu", batch_size)
    if meta["max_len"] != lock["max_input_subwords"] or meta["punct_mode"] != lock["punct_mode"]:
        raise ValueError("Decoder metadata differs from checkpoint")
    tokens = [tuple(tokenize(text, meta["punct_mode"])) for _, _, text in sentences]
    # Count truncation using the same collator as inference (no approximate token count).
    too_long = []
    for start in range(0, len(tokens), batch_size):
        group = tokens[start:start + batch_size]
        batch = tagger.collator([{"tokens": list(t)} for t in group])
        too_long.extend(start + i for i, (t, n) in enumerate(zip(group, batch["n_included"], strict=True)) if len(t) > n)
    predictions = tagger.decode(tokens, Thresholds(**lock["thresholds"]), lock["max_rounds"])
    rows, counts = [], Counter()
    for (para_id, sent_id, text), before, after in zip(sentences, tokens, predictions, strict=True):
        if before == after:
            counts["unchanged_decode"] += 1
            continue
        # GECToR là tagger mức token: chuỗi token sau giải mã đã là dạng chuẩn —
        # không áp normalize_generated của I.4.3 (sinh văn tự do) vì phép gộp
        # "dấu câu rời" làm méo token và phá tái lập SELECT đã khóa.
        candidate = " ".join(after)
        if not candidate.strip():
            counts["empty"] += 1
            continue
        if len(split_sentences_with_spans(candidate)) != 1:
            counts["sentence_count"] += 1
            continue
        if candidate == text:
            counts["unchanged_after_join"] += 1
            continue
        rows.append(CandidateRecord(para_id=para_id, sent_id=sent_id, source_text=text,
            candidate_text=candidate, gen_source=source, beam_rank=0))
    write_jsonl(paragraphs, out / "paragraphs.jsonl")
    write_jsonl(rows, out / "candidates.jsonl")
    manifest["status"] = "completed_TUNE"
    manifest["counts"] = {"paragraphs": len(paragraphs), "sentences": len(sentences),
        "candidate_rows": len(rows), "over_limit_sentences": len(too_long),
        "over_limit_positions": [{"para_id": sentences[i][0], "sent_id": sentences[i][1]} for i in too_long],
        "decode": dict(counts)}
    manifest["files_sha256"] = {name: file_sha256(out / name) for name in ("paragraphs.jsonl", "candidates.jsonl")}
    write_json(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paragraphs", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="gector_keep_0p5_e8")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(export_candidates(args.paragraphs, args.checkpoint, args.output,
        source=args.source, batch_size=args.batch_size, threads=args.threads)["counts"], ensure_ascii=False))
