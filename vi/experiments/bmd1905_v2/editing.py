"""GECToR edit tags with a start position and windows for this benchmark."""

from vi.data.gector_tags import APPEND_PREFIX, DELETE, KEEP, REPLACE_PREFIX, apply_labels, refine
from vi.finetune.train_gector import IGNORE, GectorCollator

START = "<gector-start>"


def edit_rounds(source, target):
    """Return an edit plan that reconstructs the target, including prefix insertions."""
    if START in source or START in target:
        raise ValueError("Reserved start position appeared in the dataset")
    original, gold = [START, *source], [START, *target]
    rounds, converged, _ = refine(original, gold)
    if converged:
        return rounds, False

    # Positional edits always retain the common prefix position and append
    # any remaining target tokens one per round.
    shared = min(len(original), len(gold))
    labels = [
        KEEP if token == expected else REPLACE_PREFIX + expected
        for token, expected in zip(original[:shared], gold[:shared], strict=True)
    ]
    labels += [DELETE] * (len(original) - shared)
    if shared < len(gold):
        if labels[-1] == KEEP:
            labels[-1] = APPEND_PREFIX + gold[shared]
            shared += 1
    rounds = [labels]
    for position in range(shared, len(gold)):
        rounds.append([KEEP] * (position - 1) + [APPEND_PREFIX + gold[position]])
    return rounds, True


class WindowCollator(GectorCollator):
    """Use PhoBERT's BOS representation for the synthetic GECToR start position."""

    def encode_sample(self, tokens, labels):
        if not tokens or tokens[0] != START:
            raise ValueError("Window must begin with the synthetic start position")
        row = super().encode_sample(tokens[1:], labels[1:] if labels is not None else None)
        row["first_idx"].insert(0, 0)
        start_label = labels[0] if labels is not None else None
        row["tag_ids"].insert(0, self.label_to_id.get(start_label, IGNORE))
        row["detect_ids"].insert(0, IGNORE if start_label is None else int(start_label != KEEP))
        return row

    def window_ends(self, tokens):
        """Yield token offsets for windows within the encoder subword budget."""
        budget, used = self.max_len - 2, 0
        for i, token in enumerate(tokens):
            size = min(len(self._encode_token(token)), budget)
            if used + size > budget:
                yield i
                used = 0
            used += size
        yield len(tokens)

    def windows(self, state, tags=None):
        begin = 0
        for end in self.window_ends(state[1:]):
            chunk = {"tokens": [START, *state[1 + begin:1 + end]]}
            if tags is not None:
                chunk["labels"] = [tags[0] if begin == 0 else KEEP, *tags[1 + begin:1 + end]]
            yield chunk
            begin = end


def apply_round(state, labels):
    if labels[0] != KEEP and not labels[0].startswith(APPEND_PREFIX):
        labels = [KEEP, *labels[1:]]
    return apply_labels(state, labels)
