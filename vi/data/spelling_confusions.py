"""Train-only syllable confusion counts used by E2E proposals."""

from collections import Counter, defaultdict

from vi.data.tokenization import tokenize_with_offsets

def split_token_edges(token: str) -> tuple[str, str, str]:
    start, end = 0, len(token)
    while start < end and not token[start].isalpha():
        start += 1
    while end > start and not token[end - 1].isalpha():
        end -= 1
    return token[:start], token[start:end], token[end:]


def build_confusion_table(train_pairs: list[dict]) -> dict[str, Counter[str]]:
    """Bảng correct_core → Counter[wrong_core], chỉ từ cặp VSEC train.

    Bỏ slot xóa (gold rỗng), slot chạm nhiều token và slot mà gold nhiều hơn
    một âm tiết — bảng phục vụ phép thay một âm tiết.
    """
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_pairs:
        if row["source"] != "vsec":
            continue
        spans = tokenize_with_offsets(row["text"], "keep")
        for slot in row.get("noise_slots") or []:
            if not slot["gold"]:
                continue
            start, end = slot["pos"]
            touched = [i for i, (_, a, b) in enumerate(spans) if a < end and b > start]
            if len(touched) != 1:
                continue
            wrong_core = split_token_edges(spans[touched[0]][0])[1]
            gold_parts = slot["gold"].split()
            if len(gold_parts) != 1 or not wrong_core:
                continue
            gold_core = split_token_edges(gold_parts[0])[1]
            if not gold_core or wrong_core.lower() == gold_core.lower():
                continue
            table[gold_core.lower()][wrong_core.lower()] += 1
    return {key: Counter(value) for key, value in table.items() if value}
