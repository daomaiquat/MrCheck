"""Bounded sentence search with C0, full beams, composition and stage traces."""

from __future__ import annotations

from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
import unicodedata

from vi.spelling_e2e.beam_branch import content_flags
from vi.spelling_e2e.edit_ops import EditGroup, EditOp, apply_edits, edits_conflict
from vi.spelling_e2e.pool import PoolCandidate, _union, merge_groups

RANKINGS = ("legacy", "spelling_v2")
RANKING_CONFIG = {
    "version": "spelling_v2", "support": "mean .5*reciprocal rank + .35 per extra source family",
    "rank_weight": 0.5,
    "edit_cost": 0.15, "local_base_character_similarity": 0.5,
    "spacing_only_cost": 0.65, "case_only_cost": 0.5,
    "punctuation_only_cost": 0.15, "whole_beam_rank_bonus": 0.2,
}


@dataclass(frozen=True)
class WholeBeam:
    text: str
    edits: tuple[EditOp, ...]
    rank: int
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoolStages:
    before_filter: tuple[PoolCandidate, ...]
    after_filter: tuple[PoolCandidate, ...]
    shortlist: tuple[PoolCandidate, ...]
    search_pruned: int
    beam_width: int
    top_k: int


def source_family(source: str) -> str:
    label = source.split(":")[0]
    return "rule" if label in ("ngram", "confusion", "rule") else label


def _base_characters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(c) and not c.isspace()).replace("đ", "d")


@lru_cache(maxsize=32768)
def _edit_quality(edit: EditOp) -> float:
    before, after = edit.before, edit.replacement
    base_before, base_after = _base_characters(before), _base_characters(after)
    similarity = SequenceMatcher(None, base_before, base_after, autojunk=False).ratio()
    # These are ranking costs, not hard vetoes: real join/split repairs stay in the pool.
    spacing_only = before != after and "".join(before.split()) == "".join(after.split())
    case_only = before != after and before.casefold() == after.casefold()
    punctuation_only = not any(c.isalnum() for c in before + after)
    return (0.5 * similarity - 0.65 * spacing_only - 0.5 * case_only - 0.15 * punctuation_only)


def _score(source, edits, ranks, ranking="spelling_v2"):
    # Average support so that adding an unrelated edit cannot earn a whole
    # extra positive rank reward. Otherwise noisy compositions bury good singles.
    rank_weight = 0.5 if ranking == "spelling_v2" else 1.0
    support = sum(rank_weight / (1 + ranks.get((e.sent_id, *e.key), 0)) +
                  0.35 * max(len({source_family(s) for s in e.sources}) - 1, 0) for e in edits) / max(len(edits), 1)
    if ranking == "spelling_v2":
        quality = sum(_edit_quality(e) for e in edits) / max(len(edits), 1)
        return support + quality - 0.15 * len(edits)
    text = apply_edits(source, edits)
    return support - 0.15 * len(edits) - 0.5 * (1 - SequenceMatcher(None, source, text).ratio())


def _order(candidate):
    return (-candidate.score, len(candidate.edits), candidate.text,
            tuple(e.key for e in candidate.edits))


def _dedupe(candidates):
    merged = {}
    for candidate in sorted(candidates, key=_order):
        kept = merged.get(candidate.text)
        if kept is None:
            merged[candidate.text] = candidate
        else:
            merged[candidate.text] = replace(
                kept, sources=_union(kept.sources, candidate.sources),
                group_keys=_union(kept.group_keys, candidate.group_keys),
                origins=_union(kept.origins, candidate.origins),
            )
    return sorted(merged.values(), key=_order)


def build_bounded_pool(sent_id: int, source: str, groups: list[EditGroup],
                       whole_beams: list[WholeBeam] = (), *, beam_width=16, top_k=8,
                       ranks: dict | None = None, ranking="spelling_v2") -> PoolStages:
    """Beam search on the original sentence; retain skip at every group.

    `before_filter` is the bounded search output plus every full beam and
    single group, not the unbounded power set. `search_pruned` makes this
    distinction explicit. Content heuristics never label a sentence correct.
    """
    if beam_width < 2 or top_k < 2:
        raise ValueError("beam_width and top_k must be at least 2 (including C0)")
    if ranking not in RANKINGS:
        raise ValueError(f"Unknown ranking: {ranking}")
    ranks = ranks or {}
    merged = merge_groups(groups)
    for group in merged:
        if any(e.sent_id != sent_id for e in group.edits):
            raise ValueError("Edit sent_id differs from pool sentence")
        apply_edits(source, group.edits)

    def make(edits, path, origins):
        return PoolCandidate("", sent_id, apply_edits(source, edits), edits,
                             _union(*(e.sources for e in edits)), (path,),
                             _score(source, edits, ranks, ranking), origins)

    original = make((), (), ("original",))
    states = [original]
    singles = []
    pruned = 0
    merged.sort(key=lambda g: (-_score(source, g.edits, ranks, ranking), g.key))
    for group in merged:
        singles.append(make(group.edits, (group.key,), ("single_group",)))
        expanded = list(states)  # explicit skip path, including C0
        for state in states:
            # Identical edits shared by groups may co-occur once, retaining dependencies.
            incoming = [e for e in group.edits if e.key not in {old.key for old in state.edits}]
            if any(edits_conflict(a, b) for a in incoming for b in state.edits):
                continue
            if not incoming:
                continue
            edits = tuple(sorted((*state.edits, *incoming), key=lambda e: e.key))
            for path in state.group_keys:
                expanded.append(make(edits, (*path, group.key),
                                     ("recombined",) if state.edits else ("single_group",)))
        unique = _dedupe(expanded)
        changed = [c for c in unique if c.text != source]
        pruned += max(len(changed) - (beam_width - 1), 0)
        retained = changed[:beam_width - 1]
        composed = next((c for c in changed if "recombined" in c.origins and not content_flags(source, c.text)), None)
        if composed and not any("recombined" in c.origins and not content_flags(source, c.text) for c in retained):
            retained = [*retained[:beam_width - 2], composed]
        states = [original, *retained]

    full = []
    for beam in whole_beams:
        if any(e.sent_id != sent_id for e in beam.edits):
            raise ValueError("Beam edit sent_id differs from pool sentence")
        if apply_edits(source, beam.edits) != beam.text:
            raise ValueError("Full beam edits do not reconstruct beam")
        candidate = make(beam.edits, (), (f"bmd1905:{beam.rank}",))
        bonus = 0.2 if ranking == "spelling_v2" else 1.0
        full.append(replace(candidate, score=candidate.score + bonus / (beam.rank + 1), flags=beam.flags))

    before = []
    for c in _dedupe([original, *singles, *states, *full]):
        flags = content_flags(source, c.text)
        # Never re-admit an incomplete beam merely by rebuilding its own edits.
        matching = [b for b in whole_beams if b.text == c.text]
        if matching and c.text != source and all("generation_limit" in b.flags for b in matching):
            flags += ("generation_limit",)
        before.append(replace(c, flags=flags))
    c0 = replace(original, candidate_id="C0")
    after = [c0, *[c for c in before if c.text != source and not c.flags]]
    result = PoolStages(tuple(before), tuple(after), (), pruned, beam_width, top_k)
    return resize_shortlist(result, top_k)


def resize_shortlist(stages: PoolStages, top_k: int) -> PoolStages:
    """Compare budgets on exactly the same search output and filtering."""
    if top_k < 2:
        raise ValueError("top_k must include C0 and at least one changed candidate")
    after = stages.after_filter
    selected = list(after[:top_k])
    composed = next((c for c in after[1:] if "recombined" in c.origins), None)
    if composed and not any("recombined" in c.origins for c in selected):
        selected = [*selected[:top_k - 1], composed]
    selected = [replace(c, candidate_id=f"C{i}") for i, c in enumerate(selected)]
    return replace(stages, shortlist=tuple(selected), top_k=top_k)
