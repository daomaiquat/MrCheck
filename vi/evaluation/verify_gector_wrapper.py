"""Bước 0 — wrapper GECToR tái lập số SELECT khóa 482/290/1185.

Kiểm chứng ``vi/candidate_generators/gector_generator.py`` theo next_step.md mục
"Kiểm chứng trên SELECT": đóng gói 1.393 dòng VSEC SELECT thành paragraph I.3,
chạy wrapper xuất ứng viên top-1, ghép ứng viên lại thành câu bằng
``merge_sentence_spans`` rồi chấm bằng đúng ``VsecScorer`` của lượt khóa. Chạy
thêm decoder khóa trực tiếp trên token của từng dòng (đúng đường
``calibrate_gector``) để tách hai nguồn lệch:

1. ``direct != lock``  — môi trường/checkpoint lệch, dừng trước khi kết luận gì;
2. ``wrapper != direct`` — lệch do wrapper: tách câu giữa dòng, chuẩn hóa đầu ra
   làm méo token, hoặc ứng viên bị lọc.

Chạy (từ gốc repo, CPU):
    python -X utf8 -m vi.evaluation.verify_gector_wrapper \
        --checkpoint-dir checkpoints/vi/gector_followup/keep_0p5 \
        --selection-lock checkpoints/vi/gector_followup/selection_lock.json \
        --work-dir runs/vi/gector_wrapper_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common.jsonl import read_jsonl, write_jsonl
from common.manifest import file_sha256, write_json
from common.paragraph_merger import merge_sentence_spans
from common.schema import CandidateRecord, ParagraphRecord
from common.sentence_splitter import split_sentences_with_spans
from vi.candidate_generators.gector_generator import export_candidates
from vi.data.gector_tags import tokenize
from vi.evaluation.calibrate_gector import Thresholds, load_tagger
from vi.evaluation.calibrate_gector import read_jsonl as read_rows
from vi.evaluation.gector_experiment import SELECT_SHA256
from vi.evaluation.slot_metrics import VsecScorer

EXPECTED = {"tp": 482, "fp": 290, "fn": 1185}
GEN_SOURCE = "gector_keep_0p5_e8"


def ensure_decoder(checkpoint: Path, lock_path: Path) -> dict:
    """Sinh ``decoder.json`` cạnh checkpoint từ selection_lock.json (idempotent)."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    train_manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    decoder = {
        "checkpoint_files_sha256": lock["checkpoint_files_sha256"],
        "thresholds": lock["gector_tune"]["thresholds"],
        "max_rounds": lock["max_rounds"],
        "max_input_subwords": train_manifest["config"]["max_len"],
        "punct_mode": "keep",
    }
    path = checkpoint / "decoder.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != decoder:
            raise SystemExit("decoder.json differs from the selection lock")
        return decoder
    for name, digest in decoder["checkpoint_files_sha256"].items():
        if file_sha256(checkpoint / name) != digest:
            raise SystemExit(f"Checkpoint/tokenizer hash mismatch: {name}")
    path.write_text(json.dumps(decoder, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return decoder


def build_paragraphs(select: list[dict], out: Path) -> Path:
    """Mỗi dòng SELECT → một paragraph I.3 (split=tune, origin=vsec)."""
    paragraphs = []
    for row in select:
        spans = split_sentences_with_spans(row["text"])
        if not spans:
            raise SystemExit(f"Row {row['para_id']} has no sentence span")
        paragraphs.append(ParagraphRecord(
            para_id=row["para_id"], lang="vi", text=row["text"], split="tune",
            origin=row["source"], sent_spans=[list(s) for s in spans],
            noise_slots=[
                {k: v for k, v in slot.items() if k != "gold_alts" or v}
                for slot in row.get("noise_slots") or []
            ],
        ))
    if len({p.para_id for p in paragraphs}) != len(paragraphs):
        raise SystemExit("Duplicate paragraph IDs from SELECT")
    write_jsonl(paragraphs, out / "paragraphs.jsonl")
    return out / "paragraphs.jsonl"


def wrapper_predictions(select: list[dict], export: Path) -> list[str]:
    """Ghép ứng viên của wrapper lại thành dự đoán cho từng dòng SELECT."""
    by_para: dict[str, dict[int, str]] = {}
    for candidate in read_jsonl(export / "candidates.jsonl", CandidateRecord):
        by_para.setdefault(candidate.para_id, {})[candidate.sent_id] = candidate.candidate_text
    predictions = []
    for row in select:
        spans = split_sentences_with_spans(row["text"])
        replacements = [
            by_para.get(row["para_id"], {}).get(i, row["text"][start:end])
            for i, (start, end) in enumerate(spans)
        ]
        predictions.append(merge_sentence_spans(row["text"], spans, replacements))
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="smoke: chỉ N dòng đầu (0 = toàn bộ)")
    parser.add_argument("--force", action="store_true", help="xóa thư mục export cũ trước khi chạy")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.limit < 0:
        parser.error("threads/batch-size dương, limit không âm")
    torch.set_num_threads(args.threads)

    select_path = args.spelling_dir / "select.jsonl"
    select = read_rows(select_path)
    if args.limit:
        select = select[:args.limit]
    elif file_sha256(select_path) != SELECT_SHA256:
        raise SystemExit(f"SELECT does not match the locked snapshot ({file_sha256(select_path)[:12]}…)")
    lock = json.loads(args.selection_lock.read_text(encoding="utf-8"))
    decoder = ensure_decoder(args.checkpoint_dir, args.selection_lock)
    thresholds = Thresholds(**decoder["thresholds"])

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    paragraphs_path = build_paragraphs(select, work)
    export = work / "export"
    if args.force and export.exists():
        for path in sorted(export.iterdir()):
            path.unlink()
    if export.exists() and any(export.iterdir()):
        raise SystemExit(f"Export dir not empty: {export} (use --force)")
    manifest = export_candidates(paragraphs_path, args.checkpoint_dir, export,
                                 source=GEN_SOURCE, batch_size=args.batch_size,
                                 threads=args.threads)
    print(f"[WRAPPER] {manifest['counts']}", flush=True)

    scorer = VsecScorer(select)
    predictions = wrapper_predictions(select, export)
    wrapper_score = scorer.score([tokenize(text) for text in predictions])

    tagger, meta = load_tagger(args.checkpoint_dir, args.device, args.batch_size)
    if meta["punct_mode"] != "keep":
        raise SystemExit("Lock uses punct_mode=keep")
    direct = tagger.decode(scorer.sentences, thresholds, decoder["max_rounds"])
    direct_score = scorer.score(direct)

    predictions = wrapper_predictions(select, export)
    diffs = []
    for i, row in enumerate(select):
        direct_tokens = direct[i]
        wrapper_tokens = tuple(tokenize(predictions[i]))
        if wrapper_tokens != tuple(direct_tokens):
            diffs.append({
                "para_id": row["para_id"],
                "n_spans": len(split_sentences_with_spans(row["text"])),
                "direct": " ".join(direct_tokens),
                "wrapper": predictions[i],
            })
    reproduced = all(wrapper_score[k] == v for k, v in EXPECTED.items())
    direct_ok = all(direct_score[k] == v for k, v in EXPECTED.items())

    report = {
        "run": "verify_gector_wrapper",
        "gen_source": GEN_SOURCE,
        "n_select_rows": len(select),
        "select_sha256": file_sha256(select_path),
        "checkpoint_sha256": file_sha256(args.checkpoint_dir / "model.pt"),
        "thresholds": decoder["thresholds"],
        "max_rounds": decoder["max_rounds"],
        "expected": EXPECTED,
        "direct_decode": direct_score,
        "wrapper": wrapper_score,
        "wrapper_manifest_counts": manifest.get("counts"),
        "n_rows_differ": len(diffs),
        "diffs": diffs[:20],
        "direct_reproduces_lock": direct_ok,
        "wrapper_reproduces_lock": reproduced,
    }
    write_json(work / "report.json", report)
    print(f"[DIRECT] {direct_score}", flush=True)
    print(f"[WRAPPER] {wrapper_score}", flush=True)
    print(f"[RESULT] direct_ok={direct_ok} wrapper_ok={reproduced} row_diffs={len(diffs)}", flush=True)
    print(f"[REPORT] {work / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
