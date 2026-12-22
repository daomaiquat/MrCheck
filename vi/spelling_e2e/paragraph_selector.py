"""H1 rerank8 and source-only baselines. Gold is never an inference input."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

from vi.spelling_e2e.beam_branch import content_flags
from vi.spelling_e2e.edit_ops import apply_edits, paragraph_ids_for_spans
from vi.spelling_e2e.lm_scoring import ScoreRequest
from vi.spelling_e2e.paragraph_pool import ParagraphGraph, text_hash, validate_graph
from vi.spelling_e2e.selector_features import PROFILE, SpellingContext


@dataclass(frozen=True)
class SelectorConfig:
    beta: float = 1.0
    edit_cost: float = 0.0
    margin: float = 0.0
    tie_tolerance: float = 1e-6

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()) or self.beta == 0:
            raise ValueError("Selector values must be finite and nonnegative; beta > 0")


def score_states(sentence, results, config: SelectorConfig, context: SpellingContext | None = None,
                 previous: str = "", following: str = "") -> list[dict]:
    """Compare each fixed target to C0 and retain its separate score components."""
    by_id = {r.request_id: r for r in results}
    if len(by_id) != len(results) or set(by_id) != {c.candidate_id for c in sentence.top8}:
        raise RuntimeError("Scorer result IDs differ from requests")
    for result in results:
        if result.reason:
            raise RuntimeError(result.reason)
        if (result.n_tokens < 1 or result.mean_logp is None or result.sum_logp is None
                or not math.isfinite(result.mean_logp) or not math.isfinite(result.sum_logp)
                or not math.isclose(result.sum_logp / result.n_tokens, result.mean_logp, abs_tol=1e-5)):
            raise RuntimeError("non_finite_or_empty_lm_score")
    base = by_id["C0"].mean_logp
    scores = []
    for c in sentence.top8:
        result = by_id[c.candidate_id]
        cost = len({(e.sent_id, e.start, e.end, e.before, e.replacement) for e in c.edits})
        delta = result.mean_logp - base
        support = context.support(sentence.text, c, previous, following) if context else 0
        q = config.beta * delta - config.edit_cost * cost
        flags = list(content_flags(sentence.text, c.text))
        if context and any(e.end == len(sentence.text.rstrip()) and not e.before.strip(".,;:…")
                           and "!" in e.replacement and set(e.sources) == {"bmd1905"}
                           for e in c.edits):
            flags.append("unsupported_final_exclamation")
        scores.append({"candidate_id": c.candidate_id, "q": result.mean_logp, "delta": delta, "Q": q,
                       "feature_contribution": 0.0, "context_support": support,
                       "cost": cost, "sum_logp": result.sum_logp,
                       "n_tokens": result.n_tokens, "cache_hit": result.cache_hit,
                       "context_dropped": result.context_dropped,
                       "guard_flags": flags})
    return scores


def _choose(scores, config):
    eligible = [s for s in scores if not s["guard_flags"]]
    best_q = max((s["Q"] for s in eligible), default=0.0)
    tied = [s for s in eligible if best_q - s["Q"] <= config.tie_tolerance]
    if tied:
        best = min(tied, key=lambda s: (s["candidate_id"] != "C0", s["cost"], s["candidate_id"]))
        if best["candidate_id"] != "C0" and best["Q"] > config.margin + config.tie_tolerance:
            return best["candidate_id"], "selected"
    if any(s["Q"] > config.margin and s["guard_flags"] for s in scores):
        return "C0", "final_guard_keep"
    return "C0", "below_margin"


def _verify_nonword(sentence, scores, config, scorer, previous, following):
    supported = {s["candidate_id"] for s in scores if s["context_support"] and not s["guard_flags"]}
    candidates = tuple(c for c in sentence.top8 if c.candidate_id == "C0" or c.candidate_id in supported)
    spans = {(e.start, e.end) for c in candidates for e in c.edits}
    if len(spans) != 1:
        return []
    start, end = spans.pop()
    masked = sentence.text[:start] + "___" + sentence.text[end:]
    requests = [ScoreRequest(c.candidate_id, sentence.source_sentence_key, masked, c.text, previous, following)
                for c in candidates]
    return score_states(replace(sentence, top8=candidates), scorer.score(requests), config)


def select_paragraph(graph: ParagraphGraph, mode: str = "rerank8", config: SelectorConfig | None = None,
                     scorer=None, context: SpellingContext | None = None, *, use_neighbors: bool = True) -> dict:
    validate_graph(graph)  # structural corruption is fatal, outside runtime fallback
    config = config or SelectorConfig()
    if mode not in ("rerank8", "keep", "score_v2"):
        raise ValueError(f"Unsupported selector mode: {mode}")
    if mode == "rerank8" and scorer is None:
        raise ValueError("rerank8 requires a teacher-forced scorer")
    predictions = []
    blocks = paragraph_ids_for_spans(graph.text, graph.sent_spans)
    for index, sentence in enumerate(graph.sentences):
        chosen = next(c for c in sentence.top8 if c.candidate_id == "C0")
        scores, verified, reason = [], [], "keep_baseline"
        if sentence.fallback_reason:
            reason = "proposal_fallback:" + sentence.fallback_reason
        elif not sentence.text.strip():
            reason = "empty_input"
        elif mode == "rerank8":
            previous = following = ""
            if use_neighbors and index and blocks[index - 1] == blocks[index]:
                previous = graph.sentences[index - 1].text
            if use_neighbors and index + 1 < len(blocks) and blocks[index + 1] == blocks[index]:
                following = graph.sentences[index + 1].text
            requests = [ScoreRequest(c.candidate_id, sentence.source_sentence_key, sentence.text,
                                     c.text, previous, following) for c in sentence.top8]
            try:
                scores = score_states(sentence, scorer.score(requests), config, context, previous, following)
                reason = "below_margin"
            except (RuntimeError, MemoryError) as error:
                reason = "lm_fallback:" + str(error)
        elif mode == "score_v2":
            base = chosen.score
            scores = [{"candidate_id": c.candidate_id, "Q": c.score - base, "cost": len(c.edits),
                       "guard_flags": list(content_flags(sentence.text, c.text))} for c in sentence.top8]
            reason = "below_margin"
        if scores:
            chosen_id, reason = _choose(scores, config)
            if mode == "rerank8" and context and chosen_id == "C0":
                try:
                    verified = _verify_nonword(sentence, scores, config, scorer, previous, following)
                    if verified:
                        chosen_id, _ = _choose(verified, config)
                        reason = "context_verified" if chosen_id != "C0" else "verification_keep"
                except (RuntimeError, MemoryError) as error:
                    reason = "lm_fallback:verification:" + str(error)
            chosen = next(c for c in sentence.top8 if c.candidate_id == chosen_id)
        # Reconstruct once more rather than trusting generated model text.
        target = apply_edits(sentence.text, chosen.edits)
        predictions.append({"source_sentence_key": sentence.source_sentence_key, "sent_idx": sentence.sent_idx,
                            "source_text": sentence.text, "source_sha256": text_hash(sentence.text),
                            "corrected_text": target, "candidate_id": chosen.candidate_id,
                            "edits": [asdict(e) for e in chosen.edits], "reason": reason,
                            "score_kind": "conditional_mean_logp_delta" if mode == "rerank8" else mode,
                            "feature_profile": PROFILE if context and mode == "rerank8" else "none",
                            "verification_scores": verified, "scores": scores, "margin": config.margin})
    corrected = graph.text
    for (start, end), row in reversed(list(zip(graph.sent_spans, predictions, strict=True))):
        corrected = corrected[:start] + row["corrected_text"] + corrected[end:]
    return {"paragraph_id": graph.paragraph_id, "source_sha256": text_hash(graph.text),
            "corrected_text": corrected, "mode": mode, "sentences": predictions}
