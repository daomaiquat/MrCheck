"""Input-only H1 graph adapter. Candidate IDs and verbatim offsets are immutable."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from common.manifest import file_sha256
from vi.spelling_e2e.edit_ops import EditOp, Evidence, apply_edits
from vi.spelling_e2e.pool import PoolCandidate

SCHEMA_VERSION = "h1_graph_v1"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_key(row: dict) -> str:
    if "source_sentence_key" in row:
        return row["source_sentence_key"]
    return json.dumps([row.get("dataset", ""), row["para_id"], row["sent_idx"]],
                      ensure_ascii=False, separators=(",", ":"))


def edit_from_record(row: dict, sent_id: int) -> EditOp:
    if row.get("sent_id", sent_id) != sent_id:
        raise ValueError("Edit sentence identity drift")
    return EditOp(sent_id, row["start"], row["end"], row["before"], row["replacement"],
                  tuple(row.get("sources", ())), tuple(Evidence(**e) for e in row.get("evidence", ())))


@dataclass(frozen=True)
class SentenceGraph:
    source_sentence_key: str
    sent_idx: int
    text: str
    top8: tuple[PoolCandidate, ...]
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ParagraphGraph:
    paragraph_id: str
    text: str
    sent_spans: tuple[tuple[int, int], ...]
    sentences: tuple[SentenceGraph, ...]


def sentence_from_record(row: dict) -> SentenceGraph:
    """Allowlist only; never forward target/noise_slots/labels to inference."""
    if any(c.get("sent_id", row["sent_idx"]) != row["sent_idx"] for c in row["top8"]):
        raise ValueError("Candidate sentence identity drift")
    candidates = tuple(PoolCandidate(
        candidate_id=c["candidate_id"], sent_id=row["sent_idx"], text=c["text"],
        edits=tuple(edit_from_record(e, row["sent_idx"]) for e in c["edits"]),
        sources=tuple(c.get("sources", ())), group_keys=(), score=c.get("score", 0.0),
        origins=tuple(c.get("origins", ())), flags=tuple(c.get("flags", ())),
    ) for c in row["top8"])
    return SentenceGraph(source_key(row), row["sent_idx"], row["text"], candidates, row.get("fallback_reason"))


def validate_sentence(sentence: SentenceGraph) -> None:
    prefix = sentence.source_sentence_key
    if not 1 <= len(sentence.top8) <= 8:
        raise ValueError(f"{prefix}: top8 size must be 1..8")
    ids = [c.candidate_id for c in sentence.top8]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{prefix}: duplicate candidate ID")
    keeps = [c for c in sentence.top8 if c.text == sentence.text]
    if len(keeps) != 1 or keeps[0].candidate_id != "C0" or keeps[0].edits:
        raise ValueError(f"{prefix}: expected exactly one unchanged C0")
    for candidate in sentence.top8:
        if candidate.sent_id != sentence.sent_idx or any(e.sent_id != sentence.sent_idx for e in candidate.edits):
            raise ValueError(f"{prefix}: sentence ID drift")
        if any(e.before == e.replacement for e in candidate.edits):
            raise ValueError(f"{prefix}: no-op atom")
        if apply_edits(sentence.text, candidate.edits) != candidate.text:
            raise ValueError(f"{prefix}: candidate {candidate.candidate_id} reconstruction drift")


def validate_graph(graph: ParagraphGraph) -> None:
    if len(graph.sent_spans) != len(graph.sentences):
        raise ValueError("Sentence/span count drift")
    keys = [s.source_sentence_key for s in graph.sentences]
    if len(keys) != len(set(keys)) or len({s.sent_idx for s in graph.sentences}) != len(keys):
        raise ValueError("Duplicate source sentence keys/indices")
    cursor = 0
    for (start, end), sentence in zip(graph.sent_spans, graph.sentences, strict=True):
        if not cursor <= start <= end <= len(graph.text) or graph.text[start:end] != sentence.text:
            raise ValueError(f"{sentence.source_sentence_key}: source span/text drift")
        cursor = end
        validate_sentence(sentence)
        for c in sentence.top8:
            for edit in c.edits:
                for evidence in edit.evidence:
                    original = next((s for s in graph.sentences if s.sent_idx == evidence.sent_id), None)
                    if original is None or not 0 <= evidence.start <= evidence.end <= len(original.text):
                        raise ValueError(f"{sentence.source_sentence_key}: evidence outside original context")


def load_proposals(directory: Path, limit: int = 0) -> list[ParagraphGraph]:
    """Import checksum-locked P0 as single-sentence paragraphs; no invented context."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "shortlists.jsonl"
    expected = manifest["output_sha256"][path.name]
    if file_sha256(path) != expected:
        raise ValueError("P0 shortlists checksum drift")
    inputs = None
    for name, checksum in manifest.get("inputs_sha256", {}).items():
        if name.replace("\\", "/").endswith("select.inputs.jsonl"):
            input_path = Path(name.replace("\\", "/"))
            if file_sha256(input_path) != checksum:
                raise ValueError("P0 original inputs checksum drift")
            rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
            inputs = {(r["para_id"], r["sent_idx"]): r["text"] for r in rows}
            if len(inputs) != len(rows):
                raise ValueError("Duplicate original input keys")
    result, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if inputs is not None and inputs.get((row["para_id"], row["sent_idx"])) != row["text"]:
                raise ValueError(f"P0 original input identity/text drift: {row['para_id']}")
            sentence = sentence_from_record(row)
            if sentence.source_sentence_key in seen:
                raise ValueError(f"Duplicate source key: {sentence.source_sentence_key}")
            seen.add(sentence.source_sentence_key)
            graph = ParagraphGraph(str(row["para_id"]), sentence.text, ((0, len(sentence.text)),), (sentence,))
            validate_graph(graph)
            result.append(graph)
    if inputs is not None and len(result) != len(inputs):
        raise ValueError("P0 original input count drift")
    return result[:limit] if limit else result
