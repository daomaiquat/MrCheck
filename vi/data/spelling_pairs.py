"""Locked spelling-pair reconstruction and train/dev overlap checks."""

EXCLUDED_TRAIN_PAIR = ("vilexnorm_train_07737", 0)


def rebuild_clean_text(text: str, slots: list[dict]) -> str:
    """Áp gold từng slot vào text (gold rỗng = xóa span), từ cuối về đầu.

    ``slots`` là dict dạng I.3 (``pos``, ``gold``). Slot chồng lấn → ValueError.
    """
    edits = sorted(slots, key=lambda s: s["pos"][0])
    prev_end = -1
    for s in edits:
        start, end = s["pos"]
        if not (0 <= start < end <= len(text)) or start < prev_end:
            raise ValueError(f"slot chồng lấn hoặc sai lệch: pos={s['pos']}, text len={len(text)}")
        prev_end = end
    out = text
    for s in sorted(edits, key=lambda s: s["pos"][0], reverse=True):
        start, end = s["pos"]
        out = out[:start] + s["gold"] + out[end:]
    return out


def wiki_overlap_dev_ids(train: list[dict], dev: list[dict]) -> set[tuple[str, int]]:
    """IDs of Wiki dev rows whose whitespace-normalized target is in Wiki train."""
    wiki_sources = {"wiki_spell", "wiki_clean"}
    targets = {" ".join(row["target"].split()) for row in train if row["source"] in wiki_sources}
    return {
        (row["para_id"], row.get("sent_idx", 0))
        for row in dev
        if row["source"] in wiki_sources and " ".join(row["target"].split()) in targets
    }
