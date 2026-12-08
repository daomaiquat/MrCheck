"""VLSP 2026 VGEC corpus loader and sentence-level probe scoring (Plan V.3.5).

The VGEC 2026 corpus (native + non-native Vietnamese learner sentences with
expert corrections) is used ONLY as an out-of-distribution probe / validation
set — never as TUNE/FINAL evaluation data and never for hyper-parameter
tuning. It therefore does not carry the ``split`` field of the I.3 paragraph
schema.

Key corpus facts (verified on ``VGEC 2026_v2.json``):
- 457 records: 200 clean sentences (label 0, ``Fixed Sentence`` is ``[]`` or
  ``null``) and 257 error sentences with ``Error_Type_Id`` in {1,2,3,4}.
- 56 error records carry >= 2 alternative corrections (multi-reference).
- ~89% of the fixes change the token count, so slot/position-based scoring is
  not applicable: scoring is sentence-level exact-match against ANY reference.

Scoring convention (probe):
- ``fp_changed_rate``: fraction of clean (label 0) sentences the system changed
  at all — lower is better (over-correction control).
- ``recall_*``: fraction of error sentences whose system output exactly matches
  at least one reference (NFC + casefold + whitespace-normalized).

Two-part protocol (locked before the first model run touches the probe):
- ``split_vgec_probe`` stratifies by label into a **decision** part (may be
  inspected repeatedly: zero-shot probes, go/no-go fine-tune decisions) and a
  **locked** part (scored exactly once in the final report, after every
  configuration choice is frozen). Both parts are sha256-locked in
  ``data/vi/benchmarks/split_lock.json``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from vi.data import normalize_nfc

VGEC_ERROR_TYPE_NAMES: dict[int, str] = {
    0: "clean",
    1: "redundant_function_word",
    2: "sentence_structure",
    3: "dangling_subject",
    4: "punctuation",
}


@dataclass
class VGECRecord:
    """One VGEC probe record with full multi-reference corrections."""

    record_id: int
    text: str
    label: int
    references: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.label == 0 or not self.references

    def to_dict(self) -> dict[str, Any]:
        return {
            "para_id": f"vgec_{self.record_id:05d}",
            "lang": "vi",
            "text": self.text,
            "origin": "vgec",
            "label": self.label,
            "label_name": VGEC_ERROR_TYPE_NAMES.get(self.label, f"label_{self.label}"),
            "is_clean": self.is_clean,
            "references": list(self.references),
        }


def _extract_references(output: Any) -> list[str]:
    """Extract the full reference list from a VGEC ``Output`` blob."""
    fixed = output.get("Fixed Sentence", [])
    if fixed is None:
        return []
    if isinstance(fixed, str):
        return [normalize_nfc(fixed)] if fixed else []
    refs = [normalize_nfc(str(item)) for item in fixed]
    return [ref for ref in refs if ref]


def load_vgec_records(source_path: str | Path) -> list[VGECRecord]:
    """Load VGEC 2026 raw data (JSON array or JSONL, v1 or v2 format)."""
    path = Path(source_path)
    raw_items: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        content = fh.read().strip()
    if not content:
        return []
    if content.startswith("["):
        raw_items = json.loads(content)
    else:
        raw_items = [json.loads(line) for line in content.split("\n") if line.strip()]

    records: list[VGECRecord] = []
    for idx, obj in enumerate(raw_items):
        rec_id = int(obj.get("ID", idx + 1))
        text = normalize_nfc(str(obj["Input"])).strip()
        output = obj.get("Output", {}) or {}
        label = int(output.get("Error_Type_Id", 0))
        references = _extract_references(output)
        if label == 0:
            references = []
        records.append(VGECRecord(record_id=rec_id, text=text, label=label, references=references))
    return records


def export_vgec_probe(records: Iterable[VGECRecord], output_path: str | Path) -> int:
    """Write the probe file ``vgec_probe.jsonl`` used by zero-shot/validation runs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def split_vgec_probe(
    records: Sequence[VGECRecord],
    decision_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[list[VGECRecord], list[VGECRecord]]:
    """Stratify the probe by label into a decision part and a locked part.

    Protocol (Plan V.3.5): the **decision** part may be inspected repeatedly
    (zero-shot probes, go/no-go fine-tune decisions); the **locked** part is
    scored exactly once in the final report, after every configuration choice
    is frozen. Export both files and sha256-lock them in
    ``data/vi/benchmarks/split_lock.json`` before the first model run touches any probe
    sentence. Assignment is deterministic given the input order and ``seed``.
    """
    if not 0.0 < decision_ratio < 1.0:
        raise ValueError(f"decision_ratio must be in (0, 1), got {decision_ratio!r}")
    rng = random.Random(seed)
    by_label: dict[int, list[VGECRecord]] = defaultdict(list)
    for rec in records:
        by_label[rec.label].append(rec)
    decision: list[VGECRecord] = []
    locked: list[VGECRecord] = []
    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        k = int(round(len(group) * decision_ratio))
        decision.extend(group[:k])
        locked.extend(group[k:])
    return decision, locked


def _norm_match(a: str, b: str) -> bool:
    return " ".join(normalize_nfc(a).casefold().split()) == " ".join(normalize_nfc(b).casefold().split())


def score_vgec_probe(
    system_outputs: Sequence[str],
    records: Sequence[VGECRecord],
) -> dict[str, Any]:
    """Score a probe run: FP-rate on clean sentences and per-label recall."""
    if len(system_outputs) != len(records):
        raise ValueError(
            f"Got {len(system_outputs)} outputs for {len(records)} records — they must be index-aligned"
        )
    clean_total = 0
    clean_changed = 0
    per_label_total: dict[int, int] = {}
    per_label_correct: dict[int, int] = {}
    for output, rec in zip(system_outputs, records):
        out = normalize_nfc(str(output)).strip()
        if rec.is_clean:
            clean_total += 1
            if not _norm_match(out, rec.text):
                clean_changed += 1
        else:
            per_label_total[rec.label] = per_label_total.get(rec.label, 0) + 1
            if any(_norm_match(out, ref) for ref in rec.references):
                per_label_correct[rec.label] = per_label_correct.get(rec.label, 0) + 1

    per_label_recall = {
        label: (per_label_correct.get(label, 0) / per_label_total[label]) if per_label_total.get(label) else None
        for label in sorted(per_label_total)
    }
    error_total = sum(per_label_total.values())
    error_correct = sum(per_label_correct.values())
    return {
        "n_records": len(records),
        "n_clean": clean_total,
        "fp_changed_rate": (clean_changed / clean_total) if clean_total else None,
        "n_error": error_total,
        "recall_overall": (error_correct / error_total) if error_total else None,
        "recall_per_label": per_label_recall,
        "label_names": {k: VGEC_ERROR_TYPE_NAMES.get(k, str(k)) for k in sorted(per_label_total)},
    }


def summarize_records(records: Sequence[VGECRecord]) -> dict[str, Any]:
    """Basic corpus statistics for logging and the manifest."""
    per_label: dict[int, int] = {}
    multi_ref = 0
    for rec in records:
        per_label[rec.label] = per_label.get(rec.label, 0) + 1
        if not rec.is_clean and len(rec.references) >= 2:
            multi_ref += 1
    return {
        "n_records": len(records),
        "per_label": {k: per_label[k] for k in sorted(per_label)},
        "multi_reference_records": multi_ref,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``python -m vi.data.vgec_loader <input_json> <output_probe_jsonl>``."""
    import argparse

    parser = argparse.ArgumentParser(description="Load VGEC 2026 corpus and export the probe JSONL")
    parser.add_argument("source", help="Path to VGEC 2026_v1.json or VGEC 2026_v2.json")
    parser.add_argument("output", nargs="?", default="data/vi/benchmarks/vgec_probe.jsonl", help="Probe JSONL output path")
    args = parser.parse_args(argv)

    records = load_vgec_records(args.source)
    n = export_vgec_probe(records, args.output)
    print(json.dumps({"written": n, "path": str(args.output), **summarize_records(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "VGECRecord",
    "VGEC_ERROR_TYPE_NAMES",
    "load_vgec_records",
    "export_vgec_probe",
    "split_vgec_probe",
    "score_vgec_probe",
    "summarize_records",
]
