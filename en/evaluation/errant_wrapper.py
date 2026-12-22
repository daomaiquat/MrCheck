from collections.abc import Sequence

import errant


class ERRANTScorer:
    def __init__(self, language="en"):
        self.annotator = errant.load(language)

    def score_sentence(self, source, prediction, reference):
        source_doc = self.annotator.parse(source, tokenise=True)
        prediction_doc = self.annotator.parse(prediction, tokenise=True)
        reference_doc = self.annotator.parse(reference, tokenise=True)

        predicted_edits = self.annotator.annotate(
            source_doc,
            prediction_doc,
        )
        reference_edits = self.annotator.annotate(
            source_doc,
            reference_doc,
        )

        predicted = {
            (edit.o_start, edit.o_end, edit.c_str)
            for edit in predicted_edits
        }
        gold = {
            (edit.o_start, edit.o_end, edit.c_str)
            for edit in reference_edits
        }

        true_positive = len(predicted & gold)
        false_positive = len(predicted - gold)
        false_negative = len(gold - predicted)

        return {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        }

    def score_corpus(
        self,
        sources: Sequence[str],
        predictions: Sequence[str],
        references: Sequence[str],
    ):
        if not (
            len(sources) == len(predictions) == len(references)
        ):
            raise ValueError(
                "sources, predictions and references must have equal lengths"
            )

        totals = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }

        for source, prediction, reference in zip(
            sources,
            predictions,
            references,
        ):
            result = self.score_sentence(
                source,
                prediction,
                reference,
            )

            for key in totals:
                totals[key] += result[key]

        precision = (
            totals["tp"] / (totals["tp"] + totals["fp"])
            if totals["tp"] + totals["fp"] > 0
            else 0.0
        )

        recall = (
            totals["tp"] / (totals["tp"] + totals["fn"])
            if totals["tp"] + totals["fn"] > 0
            else 0.0
        )

        beta_squared = 0.25
        denominator = (
            beta_squared * precision + recall
        )

        f05 = (
            (1 + beta_squared) * precision * recall / denominator
            if denominator > 0
            else 0.0
        )

        return {
            **totals,
            "precision": precision,
            "recall": recall,
            "f0.5": f05,
        }