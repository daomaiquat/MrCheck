from difflib import SequenceMatcher

from common.sentence_splitter import split_sentences
from en.data.m2_loader import M2Example


def _normalize(text: str) -> str:
    return " ".join(text.split())


def align_sentences(
    text: str,
    examples: list[M2Example],
) -> dict:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not isinstance(examples, list):
        raise TypeError("examples must be a list")

    spans = split_sentences(text)
    sentences = [text[start:end].strip() for start, end in spans]
    m2_sentences = [example.source.strip() for example in examples]

    normalized_sentences = [_normalize(sentence) for sentence in sentences]
    normalized_m2 = [_normalize(sentence) for sentence in m2_sentences]

    matcher = SequenceMatcher(
        None,
        normalized_sentences,
        normalized_m2,
        autojunk=False,
    )

    matched_pairs = []
    mismatches = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                matched_pairs.append({
                    "split_index": i,
                    "m2_index": j,
                    "sentence": sentences[i],
                })
        else:
            mismatches.append({
                "type": tag,
                "split_indices": list(range(i1, i2)),
                "m2_indices": list(range(j1, j2)),
                "split_sentences": sentences[i1:i2],
                "m2_sentences": m2_sentences[j1:j2],
            })

    matched_count = len(matched_pairs)
    split_count = len(sentences)
    m2_count = len(m2_sentences)

    return {
        "split_count": split_count,
        "m2_count": m2_count,
        "matched_count": matched_count,
        "mismatch_count": split_count + m2_count - 2 * matched_count,
        "exact_match_rate": (
            matched_count / m2_count if m2_count else 0.0
        ),
        "split_match_rate": (
            matched_count / split_count if split_count else 0.0
        ),
        "matched_pairs": matched_pairs,
        "mismatches": mismatches,
    }


def evaluate_m2_segmentation(examples: list[M2Example]) -> dict:
    if not isinstance(examples, list):
        raise TypeError("examples must be a list")

    single_sentence = 0
    multiple_sentences = 0
    empty = 0
    mismatches = []

    for index, example in enumerate(examples):
        spans = split_sentences(example.source)

        if not spans:
            empty += 1
        elif len(spans) == 1:
            single_sentence += 1
        else:
            multiple_sentences += 1
            mismatches.append({
                "index": index,
                "source": example.source,
                "split_sentences": [
                    example.source[start:end]
                    for start, end in spans
                ],
            })

    total = len(examples)

    return {
        "total": total,
        "single_sentence": single_sentence,
        "multiple_sentences": multiple_sentences,
        "empty": empty,
        "boundary_agreement_rate": (
            single_sentence / total if total else 0.0
        ),
        "mismatches": mismatches,
    }
