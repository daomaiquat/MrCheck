from collections.abc import Iterable

from common.schema import CandidateRecord, ParagraphRecord


def build_candidate_pool(
    paragraph: ParagraphRecord,
    candidates: Iterable[CandidateRecord],
) -> dict[int, list[CandidateRecord]]:
    grouped: dict[int, list[CandidateRecord]] = {
        sent_id: []
        for sent_id in range(len(paragraph.sent_spans))
    }

    for candidate in candidates:
        if candidate.para_id != paragraph.para_id:
            raise ValueError("Candidate para_id does not match paragraph")

        if candidate.sent_id not in grouped:
            raise ValueError("Candidate sent_id is outside paragraph")

        start, end = paragraph.sent_spans[candidate.sent_id]
        source_text = paragraph.text[start:end]

        if candidate.source_text != source_text:
            raise ValueError("Candidate source_text does not match paragraph")

        if (
            candidate.gen_source == "original"
            and candidate.candidate_text != source_text
        ):
            raise ValueError("Original candidate must equal source_text")

        grouped[candidate.sent_id].append(candidate)

    pools = {}

    for sent_id, items in grouped.items():
        start, end = paragraph.sent_spans[sent_id]
        source_text = paragraph.text[start:end]

        originals = [
            item for item in items
            if item.gen_source == "original"
        ]

        if len(originals) > 1:
            raise ValueError("Multiple original candidates for one sentence")

        original = originals[0] if originals else CandidateRecord(
            para_id=paragraph.para_id,
            sent_id=sent_id,
            source_text=source_text,
            candidate_text=source_text,
            gen_source="original",
        )

        ordered = sorted(
            (item for item in items if item.gen_source != "original"),
            key=lambda item: (
                item.beam_rank is None,
                item.beam_rank if item.beam_rank is not None else 0,
            ),
        )

        pool = [original]
        seen = {source_text}

        for item in ordered:
            if item.candidate_text in seen:
                continue

            pool.append(item)
            seen.add(item.candidate_text)

        pools[sent_id] = pool

    return pools