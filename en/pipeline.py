
import re
from decimal import Decimal, InvalidOperation

from common.constraints import CandidateFeatures, ConstraintConfig
from common.paragraph_merger import merge_paragraph
from common.run_template import RunConfig, run_paragraph
from common.schema import (
    CandidateRecord,
    ParagraphRecord,
    SelectionItem,
    SelectionRecord,
)
from common.schema import CandidateRecord
from common.scoring import ScoringConfig
from common.selection import SelectionConfig
from common.sentence_splitter import split_sentences

from en.candidate_generators.t5_generator import T5Generator
from en.embedding_model import EmbeddingModel
from en.fluency_scorer import FluencyScorer
from en.ner_extractor import NERExtractor


class EnglishPipeline:
    def __init__(
        self,
        generator: T5Generator | None = None,
        fluency_scorer: FluencyScorer | None = None,
        embedding_model: EmbeddingModel | None = None,
        ner_extractor: NERExtractor | None = None,
    ):
        self.generator = generator or T5Generator()
        self.fluency_scorer = fluency_scorer or FluencyScorer()
        self.embedding_model = embedding_model or EmbeddingModel()
        self.ner_extractor = ner_extractor or NERExtractor()

    def process_sentence(
        self,
        text: str,
        num_beams: int = 5,
        num_return_sequences: int = 3,
    ) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            return {
                "source_text": text,
                "candidates": [],
                "source_entities": [],
            }

        candidates = self.generator.generate(
            text,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
        )

        records = [
            self._make_candidate_record(text, candidate, rank)
            for rank, candidate in enumerate(candidates)
        ]

        fluency_scores = self.fluency_scorer.score_records(records)
        similarity_scores = self.embedding_model.similarities(
            text, candidates
        )
        source_entities = self.ner_extractor.extract(text)

        candidate_results = []

        for candidate, fluency, similarity in zip(
            candidates, fluency_scores, similarity_scores
        ):
            candidate_results.append({
                "text": candidate,
                "seq_logp": fluency.seq_logp,
                "logp_tok": fluency.logp_tok,
                "pll_tok": fluency.pll_tok,
                "similarity": similarity,
                "entities": self.ner_extractor.extract(candidate),
            })

        return {
            "source_text": text,
            "candidates": candidate_results,
            "source_entities": source_entities,
        }

    def process_paragraph(
        self,
        text: str,
        para_id: str = "inference",
        split: str = "tune",
        origin: str = "user",
        num_beams: int = 5,
        num_return_sequences: int = 3,
        config: RunConfig | None = None,
    ) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        spans = split_sentences(text)

        paragraph = ParagraphRecord(
            para_id=para_id,
            lang="en",
            text=text,
            split=split,
            origin=origin,
            sent_spans=spans,
        )

        if not spans:
            selection = SelectionRecord(
                para_id=para_id,
                selections=[],
            )
            return {
                "paragraph": paragraph,
                "selection": selection,
                "corrected_text": text,
                "run_result": None,
            }

        sentence_records = {}
        all_records = []

        for sent_id, (start, end) in enumerate(spans):
            source = text[start:end]

            original = CandidateRecord(
                para_id=para_id,
                sent_id=sent_id,
                source_text=source,
                candidate_text=source,
                gen_source="original",
            )

            generated = self.generator.generate_records(
                para_id=para_id,
                sent_id=sent_id,
                text=source,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
            )

            records = [original, *generated]
            sentence_records[sent_id] = records
            all_records.extend(records)

        scored_records = self.fluency_scorer.score_records(all_records)

        scored_by_sentence = {
            sent_id: [
                record
                for record in scored_records
                if record.sent_id == sent_id
            ]
            for sent_id in sentence_records
        }

        features = {}

        for sent_id, records in scored_by_sentence.items():
            source = records[0].source_text
            source_entities = tuple(
                entity["text"]
                for entity in self.ner_extractor.extract(source)
            )
            source_numbers = self._extract_numbers(source)

            generated_records = [
                record
                for record in records
                if record.gen_source != "original"
            ]

            generated_texts = [
                record.candidate_text
                for record in generated_records
            ]

            similarities = self.embedding_model.similarities(
                source,
                generated_texts,
            )

            similarity_by_text = dict(
                zip(generated_texts, similarities)
            )

            for record in records:
                candidate = record.candidate_text

                if record.gen_source == "original":
                    similarity = 1.0
                else:
                    similarity = similarity_by_text[candidate]

                candidate_entities = tuple(
                    entity["text"]
                    for entity in self.ner_extractor.extract(candidate)
                )

                features[(sent_id, candidate)] = CandidateFeatures(
                    source_entities=source_entities,
                    candidate_entities=candidate_entities,
                    source_numbers=source_numbers,
                    candidate_numbers=self._extract_numbers(candidate),
                    similarity=similarity,
                )

        if config is None:
            config = RunConfig(
                constraints=ConstraintConfig(
                    preserve_entities=True,
                    preserve_numbers=True,
                ),
                scoring=ScoringConfig(
                    logp_weight=1.0,
                    pll_weight=0.0,
                ),
                selection=SelectionConfig(
                    transition_weight=0.0,
                    change_budget=None,
                ),
            )

        run_result = run_paragraph(
            paragraph=paragraph,
            candidates=scored_records,
            features=features,
            config=config,
        )

        selections = []

        for sent_id, candidate in sorted(
            run_result.selection.selected.items()
        ):
            reason = (
                "kept_original"
                if candidate.gen_source == "original"
                else f"selected_{candidate.gen_source}"
            )

            selections.append(
                SelectionItem(
                    sent_id=sent_id,
                    chosen=candidate.candidate_text,
                    reason=reason,
                    n_filtered=run_result.filtered_counts.get(
                        sent_id, 0
                    ),
                )
            )

        selection = SelectionRecord(
            para_id=para_id,
            selections=selections,
        )

        corrected_text = merge_paragraph(paragraph, selection)

        return {
            "paragraph": paragraph,
            "selection": selection,
            "corrected_text": corrected_text,
            "run_result": run_result,
        }

    @staticmethod
    def _make_candidate_record(source_text, candidate_text, rank):
        return CandidateRecord(
            para_id="inference",
            sent_id=0,
            source_text=source_text,
            candidate_text=candidate_text,
            gen_source="t5",
            beam_rank=rank,
        )

    @staticmethod
    def _extract_numbers(text: str) -> tuple[str, ...]:
        matches = re.findall(
            r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?:%|[A-Za-z]+)?",
            text,
        )

        normalized = []

        for match in matches:
            number_match = re.fullmatch(r"([\d.,]+)(.*)", match)
            number, suffix = number_match.groups()

            if "," in number and "." in number:
                number = number.replace(",", "")
            elif "," in number:
                decimal_part = number.rsplit(",", 1)[-1]
                number = (
                    number.replace(",", "")
                    if len(decimal_part) == 3
                    else number.replace(",", ".")
                )
            elif "." in number:
                decimal_part = number.rsplit(".", 1)[-1]
                if len(decimal_part) == 3:
                    number = number.replace(".", "")

            try:
                number = str(Decimal(number).normalize())
            except InvalidOperation:
                pass

            normalized.append(f"{number}{suffix.casefold()}")

        return tuple(normalized)