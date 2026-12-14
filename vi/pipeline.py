"""Vietnamese grammar candidate selection and paragraph smoke CLI."""

import argparse
import json

from vi.structure_trial import structure_candidate
from vi.semantic_trial import semantic_risk, subject_candidate, term_risk
from common.invariants import check_invariants, validate_paragraph_selection
from common.paragraph_merger import merge_sentence_spans
from common.schema import CandidateRecord, ParagraphRecord
from common.sentence_splitter import split_sentences_with_spans
from vi.candidate_generators.bartpho_generator import DEFAULT_HANDOFF, BartphoGrammarGenerator
from vi.evaluation.grammar_edits import edit_spans, edit_tokens, is_function_word


def _rewrites_content_span(source: str, candidate: str) -> bool:
    """Reject a single replacement that rewrites two or more content tokens."""
    src, dst = edit_tokens(source), edit_tokens(candidate)
    return any(
        kind == "replace" and sum(
            token.isalpha() and not is_function_word(token) for token in src[start:end]
        ) >= 2
        for kind, start, end, _, _ in edit_spans(src, dst)
    )


class VietnamesePipeline:
    def __init__(self, generator: BartphoGrammarGenerator, *, semantic_trial=False, protect_terms=False, structure_trial=False,
                 syntax_parser=None):
        if syntax_parser is not None and not structure_trial:
            raise ValueError("Syntax trial requires the v3 pipeline")
        self.syntax_parser = syntax_parser
        if structure_trial and not (semantic_trial and protect_terms):
            raise ValueError("Structure trial requires both v2 guards")
        self.structure_trial = structure_trial
        self.protect_terms = protect_terms
        self.semantic_trial = semantic_trial
        self.generator = generator

    def process_paragraph(self, text: str, para_id: str = "inference") -> dict:
        paragraph = ParagraphRecord(
            para_id=para_id, lang="vi", text=text, origin="user", split="tune",
            sent_spans=split_sentences_with_spans(text),
        )
        pool = self.generator.candidate_pool(paragraph)
        if self.semantic_trial:
            # Fallback only. Never outrank an eligible model suggestion.
            pool = {key: list(value) for key, value in pool.items()}
            for sid, options in pool.items():
                if len(options) == 1:
                    src = options[0].source_text
                    proposal = subject_candidate(src, self.generator.max_edit_ratio)
                    origin = "vi_subject_trial"
                    if not proposal and self.structure_trial:
                        extra = structure_candidate(src, self.generator.max_edit_ratio)
                        if self.syntax_parser is not None:
                            from vi.syntax_trial import refine
                            extra = refine(src, extra, self.syntax_parser, self.generator.max_edit_ratio)
                        if extra:
                            rule, proposal = extra
                            origin = "vi_structure_" + rule
                    if proposal:
                        options.append(CandidateRecord(
                            para_id=para_id, sent_id=sid, source_text=src,
                            candidate_text=proposal, gen_source=origin,
                        ))
        selected = {sent_id: candidates[0] for sent_id, candidates in pool.items()}
        rejected = {sent_id: [] for sent_id in pool}
        replacements = [record.candidate_text for record in selected.values()]

        for sent_id, candidates in pool.items():
            ranked = sorted(candidates[1:], key=lambda item: item.logp_tok, reverse=True)
            for candidate in ranked:
                if self.semantic_trial:
                    risk = semantic_risk(candidate.source_text, candidate.candidate_text)
                    if risk:
                        rejected[sent_id].append({"text": candidate.candidate_text, "reason": risk})
                        # Abstain instead of substituting a weaker beam.
                        break
                if _rewrites_content_span(candidate.source_text, candidate.candidate_text):
                    rejected[sent_id].append({"text": candidate.candidate_text, "reason": "content_span_rewrite"})
                    continue
                replacements[sent_id] = candidate.candidate_text
                try:
                    merged = merge_sentence_spans(text, paragraph.sent_spans, replacements)
                    check_invariants(text, paragraph.sent_spans, replacements, merged)
                except (ValueError, AssertionError):
                    replacements[sent_id] = selected[sent_id].candidate_text
                    rejected[sent_id].append({"text": candidate.candidate_text, "reason": "sentence_boundaries"})
                    continue
                if self.protect_terms:
                    reason = term_risk(candidate.source_text, candidate.candidate_text)
                    if reason:
                        replacements[sent_id] = candidate.source_text
                        rejected[sent_id].append({"text": candidate.candidate_text, "reason": reason})
                        break
                selected[sent_id] = candidate
                break

        validate_paragraph_selection(pool, selected)
        return {
            "para_id": para_id,
            "source_text": text,
            "corrected_text": merge_sentence_spans(text, paragraph.sent_spans, replacements),
            "selections": [
                {
                    "sent_id": sent_id,
                    "source": choice.source_text,
                    "chosen": choice.candidate_text,
                    "gen_source": choice.gen_source,
                    "eligible_alternatives": len(pool[sent_id]) - 1,
                    "pipeline_rejections": rejected[sent_id],
                }
                for sent_id, choice in selected.items()
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--handoff", default=DEFAULT_HANDOFF)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    generator = BartphoGrammarGenerator(
        args.handoff, device=args.device, batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    result = VietnamesePipeline(generator).process_paragraph(args.text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
