"""Optional offline-compatible last pass for VietnamesePipeline."""
from copy import deepcopy

from common.invariants import check_invariants
from common.paragraph_merger import merge_sentence_spans
from common.sentence_splitter import split_sentences_with_spans as split
from vi.semantic_trial import semantic_risk, term_risk
from vi.semantic_v56_rules import cautious, local, pick


def choose(source, baseline, provider=None):
    """Provider(stage, source) returns two strings or None. Never pass labels."""
    chosen, reason = local(source, baseline)
    if chosen != source or provider is None:
        return chosen, reason
    for stage in ("context", "pair"):
        try:
            options = provider(stage, source)
        except (OSError, ValueError, RuntimeError):
            return baseline, "provider_error"
        if options is None:
            continue
        if not (isinstance(options, (list, tuple)) and len(options) == 2
                and all(isinstance(t, str) and t.strip() for t in options)):
            return baseline, "invalid_options"
        if stage == "context":
            chosen, reason = cautious(source, source, options)
        else:
            chosen, reason = pick(source, *options)
        if chosen != source:
            return chosen, reason
    return baseline, "unchanged"


def safe_parts(source, target):
    spans = split(source)
    other = split(target)
    if len(spans) != len(other):
        return None
    parts = [target[a:b] for a,b in other]
    try:
        check_invariants(source, spans, parts, target)
    except (AssertionError, ValueError):
        return None
    for (a,b), part in zip(spans, parts):
        text = source[a:b]
        if semantic_risk(text, part) or term_risk(text, part):
            return None
    return parts


class SemanticV56:
    """Wrap an existing pipeline. Only unchanged paragraphs qualify for remote suggestions."""
    def __init__(self, pipeline, provider=None):
        self.pipeline = pipeline
        self.provider = provider

    def process_paragraph(self, text, para_id="inference"):
        result = self.pipeline.process_paragraph(text, para_id=para_id)
        baseline = result["corrected_text"]
        target, reason = choose(text, baseline, self.provider)
        if target == baseline:
            return result
        parts = safe_parts(text, target)
        spans = split(text)
        rows = result["selections"]
        if parts is None or len(rows) != len(spans):
            return result
        if any(r["source"] != text[a:b] for r,(a,b) in zip(rows, spans)):
            return result
        if merge_sentence_spans(text, spans, [r["chosen"] for r in rows]) != baseline:
            return result
        result = deepcopy(result)
        for row, part in zip(result["selections"], parts):
            if row["chosen"] != part:
                row["chosen"] = part
                row["gen_source"] = "vi_v56_" + reason
                row["eligible_alternatives"] += 1
        result["corrected_text"] = target
        return result
