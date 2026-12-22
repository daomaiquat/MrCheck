"""Context evidence for a corroborated, whole-word spelling substitution."""
from __future__ import annotations

from dataclasses import dataclass
from unicodedata import normalize

from common.term_normalizer import edit_distance_at_most_one
from vi.candidate_generators.spelling_rules import strip_tone
from vi.data.syllable_inventory import decompose
from vi.spelling_e2e.pool import PoolCandidate

PROFILE = "nonword_context_verify_v1"
EDGE_PUNCT = ".,;:!?…()[]{}\"'“”‘’"


def _words(text: str) -> list[str]:
    return [normalize("NFC", token.strip(EDGE_PUNCT)).casefold() for token in text.split()]


@dataclass(frozen=True)
class SpellingContext:
    frequency: dict[str, int]
    bigrams: dict[str, dict[str, int]]

    def support(self, source: str, candidate: PoolCandidate, previous: str, following: str) -> int:
        if len(candidate.edits) != 1:
            return 0
        edit = candidate.edits[0]
        before = normalize("NFC", edit.before)
        after = normalize("NFC", edit.replacement)
        if not ({"mlm", "bmd1905"}.issubset(edit.sources)
                and before.isalpha() and after.isalpha() and before.islower() and after.islower()
                and before not in self.frequency and after in self.frequency
                and not decompose(before) and decompose(after)
                and edit_distance_at_most_one(strip_tone(before), strip_tone(after))):
            return 0

        # Require the complete word. Exclude pieces of handles, codes and URLs.
        left, right = source[:edit.start], source[edit.end:]
        left_piece = left.split()[-1] if left and not left[-1].isspace() else ""
        right_piece = right.split()[0] if right and not right[0].isspace() else ""
        if left_piece.strip(EDGE_PUNCT) or right_piece.strip(EDGE_PUNCT):
            return 0
        left_words = _words(left.removesuffix(left_piece))
        right_words = _words(right.removeprefix(right_piece))
        pairs = []
        if left_words:
            pairs.append((left_words[-1], after))
        if right_words:
            pairs.append((after, right_words[0]))

        neighbors = [_words(previous), _words(following)]
        if any(before in words for words in neighbors):
            return 0
        neighbor_pairs = {pair for words in neighbors for pair in zip(words, words[1:])}
        return max((self.bigrams.get(a, {}).get(b, 0) + int((a, b) in neighbor_pairs)
                    for a, b in pairs), default=0)
