"""CPU Run B over saved candidates; no model loading or synthetic scores.

Run each source independently before comparing sources. Coverage and duplicate
counts are computed on raw rows, before the shared pool deduplicates texts.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable

from common.candidate_pool import build_candidate_pool
from common.constraints import CandidateFeatures, ConstraintConfig, filter_candidate_pool
from common.invariants import check_invariants, validate_paragraph_selection
from common.jsonl import read_jsonl
from common.paragraph_merger import merge_paragraph, validate_spans
from common.schema import CandidateRecord, ParagraphRecord, SelectionItem, SelectionRecord
from common.sentence_splitter import split_sentences_with_spans
from common.text_normalizer import normalize_generated, normalize_nfc
from vi.ner_extractor import extract_entities, multiset_signature


@dataclass(frozen=True)
class BaselineConfig:
    preserve_entities: bool = True
    preserve_numbers: bool = True
    protect_initial_capital: bool = True


@dataclass
class ParagraphResult:
    paragraph: ParagraphRecord
    selection: SelectionRecord
    corrected_text: str
    diagnostics: dict
    candidate_pool: dict[int, list[CandidateRecord]] = field(repr=False)
    filtered_pool: dict[int, list[CandidateRecord]] = field(repr=False)


def paragraph_from_text(text: str, *, para_id="inference", split="tune", origin="user"):
    """NFC is applied only at new-text ingestion, before computing any offsets."""
    text = normalize_nfc(text)
    return ParagraphRecord(para_id=para_id, lang="vi", split=split, origin=origin,
                           text=text, sent_spans=split_sentences_with_spans(text))


def _signature(text, protect_initial):
    signature = multiset_signature(text)
    # The legacy regex NER skips a sentence-initial single capitalized token.
    # Conservatively protect it here too (e.g. Lan -> Hoa). This can filter valid
    # capitalization/first-word edits; report it as a baseline limitation.
    if protect_initial:
        match = re.match(r'\s*["“\(\[]?([^\W\d_]+)', text)
        if match and match[1][0].isupper():
            value = match[1].lower()
            already_extracted = any(e.start == match.start(1) and e.label not in {"NUM", "DATE"}
                                    for e in extract_entities(text))
            if not already_extracted:
                signature[("ENTITY", value)] += 1
    return signature


def _features(source, candidate, protect_initial):
    left = _signature(source, protect_initial)
    right = _signature(candidate, protect_initial)
    def values(signature, group):
        # Counter.elements preserves repeated names, dates and numbers.
        return tuple(value for (kind, value) in signature.elements() if kind == group)
    return CandidateFeatures(source_entities=values(left, "ENTITY"),
        candidate_entities=values(right, "ENTITY"), source_numbers=values(left, "NUM_DATE"),
        candidate_numbers=values(right, "NUM_DATE"))


class VietnamesePipeline:
    def __init__(self, config: BaselineConfig | None = None):
        self.config = config or BaselineConfig()

    def process_paragraph(self, paragraph: ParagraphRecord,
                          candidates: Iterable[CandidateRecord], *, source: str) -> ParagraphResult:
        if not source or source == "original":
            raise ValueError("Run B requires a named generated source")
        if paragraph.lang != "vi":
            raise ValueError("Vietnamese pipeline requires lang=vi")
        if paragraph.text != normalize_nfc(paragraph.text):
            raise ValueError("Saved paragraph must already be NFC; do not invalidate offsets")
        validate_spans(paragraph.text, paragraph.sent_spans)
        if paragraph.sent_spans != [tuple(s) for s in split_sentences_with_spans(paragraph.text)]:
            raise ValueError(f"Stale sentence spans: {paragraph.para_id}")
        originals = [paragraph.text[s:e] for s, e in paragraph.sent_spans]
        raw = list(candidates)
        # Validate all rows, even those belonging to a different requested source.
        for item in raw:
            if item.para_id != paragraph.para_id or item.sent_id >= len(originals):
                raise ValueError("Candidate has an unknown paragraph or sentence position")
            if item.source_text != originals[item.sent_id]:
                raise ValueError("Candidate source_text differs from the exact source span")
            if item.gen_source != "original" and item.beam_rank is None:
                raise ValueError("Run B requires beam_rank for each generated candidate")
        generated = [row for row in raw if row.gen_source == source]
        raw_keys = [(r.sent_id, r.candidate_text) for r in generated]
        accepted = []
        rejected = Counter()
        rejected_at = Counter()
        features = {}
        for row in generated:
            text = normalize_generated(row.candidate_text, row.source_text)
            reason = None
            if not text.strip():
                reason = "empty"
            elif len(split_sentences_with_spans(text)) != 1:
                reason = "sentence_count"
            else:
                trial = originals.copy()
                trial[row.sent_id] = text
                selection = SelectionRecord(para_id=paragraph.para_id, selections=[
                    SelectionItem(sent_id=i, chosen=t, reason="boundary_check", n_filtered=0)
                    for i, t in enumerate(trial)])
                try:
                    check_invariants(paragraph.text, paragraph.sent_spans, trial,
                                     merge_paragraph(paragraph, selection))
                except (ValueError, AssertionError):
                    reason = "paragraph_boundary"
            if reason:
                rejected[reason] += 1
                rejected_at[row.sent_id] += 1
                continue
            item = row.model_copy(update={"candidate_text": text})
            feature = _features(item.source_text, text, self.config.protect_initial_capital)
            features[(item.sent_id, text)] = feature
            accepted.append(item)
        pool = build_candidate_pool(paragraph, accepted)
        constraints = ConstraintConfig(preserve_entities=self.config.preserve_entities,
                                       preserve_numbers=self.config.preserve_numbers)
        filtered = filter_candidate_pool(pool, features, constraints)
        # Attribute hard-filter reasons before dedup, so provenance isn't lost.
        valid_raw = []
        for row in accepted:
            f = features[(row.sent_id, row.candidate_text)]
            reasons = []
            if self.config.preserve_entities and Counter(f.source_entities) != Counter(f.candidate_entities):
                reasons.append("entity_multiset")
            if self.config.preserve_numbers and Counter(f.source_numbers) != Counter(f.candidate_numbers):
                reasons.append("number_date_multiset")
            if reasons:
                rejected.update(reasons)
            else:
                valid_raw.append(row)
        selected = {}
        for sent_id, items in filtered.pool.items():
            choices = [r for r in items if r.gen_source != "original"]
            selected[sent_id] = min(choices, key=lambda r: r.beam_rank) if choices else items[0]
        validate_paragraph_selection(filtered.pool, selected)
        selection = SelectionRecord(para_id=paragraph.para_id, selections=[
            SelectionItem(sent_id=i, chosen=row.candidate_text,
                          reason="kept_original" if row.gen_source == "original" else f"run_B:{source}",
                          n_filtered=filtered.filtered_counts[i] + rejected_at[i])
            for i, row in sorted(selected.items())])
        result = merge_paragraph(paragraph, selection)
        check_invariants(paragraph.text, paragraph.sent_spans,
                         [s.chosen for s in selection.selections], result)
        diagnostics = {"source": source, "sentences": len(originals), "raw_rows": len(generated),
            "raw_covered_positions": len({r.sent_id for r in generated}),
            "valid_covered_positions": len({r.sent_id for r in valid_raw}),
            "raw_duplicate_rows": len(raw_keys) - len(set(raw_keys)),
            "normalized_duplicate_rows": len(accepted) - len({(r.sent_id, r.candidate_text) for r in accepted}),
            "pool_generated_rows": sum(len(items) - 1 for items in pool.values()),
            "selected_changes": sum(item.chosen != originals[item.sent_id] for item in selection.selections),
            "rejections": dict(rejected)}
        return ParagraphResult(paragraph, selection, result, diagnostics, pool, filtered.pool)

    def process_files(self, paragraphs_path: str | Path, candidates_path: str | Path,
                      *, source: str) -> list[ParagraphResult]:
        paragraphs = read_jsonl(paragraphs_path, ParagraphRecord)
        candidates = read_jsonl(candidates_path, CandidateRecord)
        ids = [p.para_id for p in paragraphs]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate para_id in paragraphs")
        if not paragraphs:
            raise ValueError("At least one paragraph is required")
        grouped = defaultdict(list)
        known_ids = set(ids)
        for row in candidates:
            if row.para_id not in known_ids:
                raise ValueError(f"Candidate refers to unknown paragraph: {row.para_id}")
            grouped[row.para_id].append(row)
        return [self.process_paragraph(p, grouped[p.para_id], source=source) for p in paragraphs]
