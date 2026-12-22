"""Compare replacement and original spellings in a fixed masked PhoBERT context."""
from __future__ import annotations

import math

import torch

MAX_SPAN_PIECES = 8
BATCH_SIZE = 8


def _span_window(encoding, edit):
    """Expand to complete original words so BPE pieces never straddle the mask."""
    if not edit.before.strip() or not edit.replacement.strip():
        return None
    touched = [i for i, (_, start, end) in enumerate(encoding.tokens)
               if start < edit.end and edit.start < end]
    if not touched:
        return None
    lo = max(edge for edge in encoding.word_edges if edge <= touched[0])
    hi = min(edge for edge in encoding.word_edges if edge > touched[-1])
    start = min(edit.start, encoding.tokens[lo][1])
    end = max(edit.end, encoding.tokens[hi - 1][2])
    return start, end, encoding.pieces[lo][0], encoding.pieces[hi - 1][1]


@torch.inference_mode()
def score_replacements(text, edits, mapper, fills) -> dict:
    """Score each side using identical outside tokens, with one mask per target piece."""
    encoding = mapper.encode(text)
    if encoding.over_limit:
        return {}
    tokenizer = fills.tokenizer
    jobs, comparisons = {}, {}
    for edit in edits:
        window = _span_window(encoding, edit)
        if window is None:
            continue
        start, end, left, right = window
        candidate = text[start:edit.start] + edit.replacement + text[edit.end:end]
        original_ids = tuple(encoding.ids[left:right])
        candidate_ids = tuple(mapper.encode(candidate).ids[1:-1])
        targets = (original_ids, candidate_ids)
        if any(not ids or len(ids) > MAX_SPAN_PIECES or tokenizer.unk_token_id in ids
               or len(encoding.ids) - (right - left) + len(ids) > mapper.max_length for ids in targets):
            continue
        keys = []
        for target in targets:
            masked = (*encoding.ids[:left], *([tokenizer.mask_token_id] * len(target)), *encoding.ids[right:])
            job = masked, left, len(target)
            jobs.setdefault(job, set()).add(target)
            keys.append((job, target))
        comparisons[edit.key] = keys

    scores = {}
    keys = list(jobs)
    for offset in range(0, len(keys), BATCH_SIZE):
        batch = keys[offset:offset + BATCH_SIZE]
        width = max(len(masked) for masked, _, _ in batch)
        input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for index, (masked, _, _) in enumerate(batch):
            input_ids[index, :len(masked)] = torch.tensor(masked)
            attention[index, :len(masked)] = 1
        # PhoBERT uses the RoBERTa MLM head. Project only the masked states.
        hidden = fills.model.base_model(
            input_ids=input_ids.to(fills.device), attention_mask=attention.to(fills.device)
        ).last_hidden_state
        states = torch.cat([hidden[index, left:left + size] for index, (_, left, size) in enumerate(batch)])
        log_probs = fills.model.lm_head(states).float().log_softmax(dim=-1)
        cursor = 0
        for job in batch:
            _, _, size = job
            targets = sorted(jobs[job])
            ids = torch.tensor(targets, device=log_probs.device).T
            values = log_probs[cursor:cursor + size].gather(1, ids).mean(dim=0).tolist()
            scores.update(((job, target), value) for target, value in zip(targets, values, strict=True))
            cursor += size

    result = {}
    for key, (original, candidate) in comparisons.items():
        base, proposed = scores[original], scores[candidate]
        if math.isfinite(base) and math.isfinite(proposed):
            result[key] = (proposed - base, proposed)
    return result
