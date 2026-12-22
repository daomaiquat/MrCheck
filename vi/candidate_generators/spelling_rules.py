"""Local spelling rules and train-only continuation counts."""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from vi.data.syllable_inventory import VN_LETTERS, load_inventory
from vi.data.spelling_confusions import build_confusion_table, split_token_edges

STANDARD_CONF = [
    ("ch", "tr"), ("tr", "ch"), ("s", "x"), ("x", "s"), ("d", "gi"), ("gi", "d"),
    ("r", "d"), ("d", "r"), ("gi", "r"), ("r", "gi"), ("c", "k"), ("k", "c"),
    ("q", "c"), ("c", "q"), ("n", "l"), ("l", "n"), ("nh", "ng"), ("ng", "nh"),
    ("t", "c"), ("b", "p"),
]


def strip_tone(text: str) -> str:
    """Khung chữ: bỏ thanh + dấu phụ, bỏ hoa/thường."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    flat = unicodedata.normalize("NFC", kept)
    return flat.translate(str.maketrans("ăâêơưđĐÂÊƠƯĂ", "aaeoudDAEOUA")).lower()


class RuleCandidates:
    """Ứng viên quy tắc cho token nguồn, lọc qua kho âm tiết — mục 2.1 doc.

    skeleton  — cùng khung chữ (bỏ thanh + dấu phụ), lấy từ kho âm tiết;
    confusion — bảng 1.855 cặp VSEC train đảo chiều + cặp phụ âm đầu chuẩn;
    edit1     — thay/xoá/chèn 1 ký tự trên core, lọc qua kho;
    copy_case — chép token đổi hoa/thường.
    Mọi ứng viên gắn lại dấu câu dính mép + chép khối hoa của token nguồn.
    """

    def __init__(self, inventory_path: Path, spelling_train: Path) -> None:
        data = load_inventory(inventory_path)
        with spelling_train.open(encoding="utf-8") as stream:
            pairs = [json.loads(line) for line in stream if line.strip()]
        self._configure(data["syllables"], build_confusion_table(pairs))

    @classmethod
    def from_train_resources(cls, resources: dict) -> RuleCandidates:
        rules = cls.__new__(cls)
        rules._configure(set(resources["lexicon_target_counts"]), resources["confusion_correct_to_wrong"])
        return rules

    def _configure(self, legal: set[str], confusion: dict) -> None:
        self.legal = legal
        self.stripped: dict[str, list[str]] = defaultdict(list)
        for syllable in self.legal:
            self.stripped[strip_tone(syllable)].append(syllable)
        reverse: dict[str, set[str]] = defaultdict(set)
        for correct, wrongs in confusion.items():
            for wrong in wrongs:
                reverse[wrong].add(correct)
        self.reverse = reverse
        self.alphabet = sorted(VN_LETTERS)
        self._cache: dict[str, dict[str, list[str]]] = {}

    @staticmethod
    def _form(prefix: str, candidate: str, core: str, suffix: str) -> str:
        if core.isupper() and len(core) > 1:
            form = candidate.upper()
        elif core[:1].isupper():
            form = candidate.capitalize()
        else:
            form = candidate
        return prefix + form + suffix

    def for_token(self, token: str) -> dict[str, list[str]]:
        if token in self._cache:
            return self._cache[token]
        prefix, core, suffix = split_token_edges(token)
        lower = core.lower()
        out: dict[str, list[str]] = {"skeleton": [], "confusion": [],
                                     "edit1": [], "copy_case": []}
        for candidate in self.stripped.get(strip_tone(lower), ()):
            if candidate != lower:
                out["skeleton"].append(self._form(prefix, candidate, core, suffix))
        confusions = set(self.reverse.get(lower, ()))
        for head_a, head_b in STANDARD_CONF:
            for source_head, target_head in ((head_a, head_b), (head_b, head_a)):
                if lower.startswith(source_head) and len(lower) > len(source_head):
                    confusions.add(target_head + lower[len(source_head):])
        for candidate in sorted(confusions):
            if candidate != lower and candidate in self.legal:
                out["confusion"].append(self._form(prefix, candidate, core, suffix))
        seen = {lower}
        for i in range(len(lower)):
            for letter in self.alphabet:
                if letter != lower[i]:
                    candidate = lower[:i] + letter + lower[i + 1:]
                    if candidate not in seen and candidate in self.legal:
                        seen.add(candidate)
                        out["edit1"].append(self._form(prefix, candidate, core, suffix))
            candidate = lower[:i] + lower[i + 1:]
            if candidate not in seen and candidate in self.legal:
                seen.add(candidate)
                out["edit1"].append(self._form(prefix, candidate, core, suffix))
        for i in range(len(lower) + 1):
            for letter in self.alphabet:
                candidate = lower[:i] + letter + lower[i:]
                if candidate not in seen and candidate in self.legal:
                    seen.add(candidate)
                    out["edit1"].append(self._form(prefix, candidate, core, suffix))
        for variant in (core.lower(), core.capitalize(), core.upper()):
            formed = prefix + variant + suffix
            if formed != token:
                out["copy_case"].append(formed)
        self._cache[token] = out
        return out


class BigramContinuation:
    """N-gram tiếp nối cho slot thiếu — doc mục 2.2: hậu tố thường gặp của
    tiền ngữ cảnh. Index bigram dựng từ nguồn train-only."""

    def __init__(self, texts, top_n: int = 20) -> None:
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for text in texts:
            tokens = text.split()
            for left, right in zip(tokens, tokens[1:]):
                key = split_token_edges(left)[1].lower()
                cont = split_token_edges(right)[1].lower()
                if key and cont:
                    self.counts[key][cont] += 1
        self._top = {key: [token for token, _ in counter.most_common(top_n)]
                     for key, counter in self.counts.items()}

    def insertions(self, anchor: str, sentence: tuple[str, ...], pos: int,
                   legal: set[str], top_n: int = 20) -> list[tuple[str, int]]:
        key = split_token_edges(anchor)[1].lower()
        next_core = (split_token_edges(sentence[pos + 1])[1].lower()
                     if pos + 1 < len(sentence) else None)
        out = []
        for rank, cont in enumerate(self._top.get(key, ())[:top_n], 1):
            if cont not in legal or cont == key or cont == next_core:
                continue
            out.append((cont, rank))
        return out
