"""Suy luận chính tả tiếng Việt bằng checkpoint GECToR đã khóa.

Tái dùng decoder khóa trong `checkpoints/vi/gector_followup/keep_0p5/decoder.json`
(đối chiếu sha256 checkpoint + tokenizer) và `BatchedTagger.decode` của nhánh hiệu
chỉnh, đúng cấu hình SELECT đã GO. Track ngữ pháp tiếng Việt chưa có checkpoint
local nên API hiện chỉ sửa chính tả cho tiếng Việt.
"""

import os
from pathlib import Path

from api.text_diff import DiffReasons, diff_issues, tokenize_with_offsets as ws_offsets

REPO_ROOT = Path(__file__).resolve().parents[1]
VI_CHECKPOINT = REPO_ROOT / "checkpoints" / "vi" / "gector_followup" / "keep_0p5"

VI_REASONS = DiffReasons(
    replace="Mô hình chính tả GECToR đề xuất thay âm tiết này.",
    delete="Mô hình chính tả GECToR đề xuất bỏ âm tiết thừa.",
    insert="Mô hình chính tả GECToR đề xuất bổ sung âm tiết còn thiếu.",
)


class ViSpellingCorrector:
    def __init__(
        self,
        checkpoint_dir: str | Path = VI_CHECKPOINT,
        *,
        batch_size: int = 4,
        threads: int | None = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.batch_size = batch_size
        self.threads = threads or min(4, os.cpu_count() or 1)
        self.tagger = None
        self.meta = None
        self.lock = None

    @property
    def ready(self) -> bool:
        return self.tagger is not None

    @property
    def model_name(self) -> str:
        return "gector_keep_0p5_e8"

    def load(self):
        if self.ready:
            return

        import torch

        from vi.serving.gector import read_decoder
        from vi.serving.gector import load_tagger

        lock = read_decoder(self.checkpoint_dir)
        torch.manual_seed(42)
        torch.set_num_threads(self.threads)
        tagger, meta = load_tagger(self.checkpoint_dir, "cpu", self.batch_size)
        if meta["max_len"] != lock["max_input_subwords"]:
            raise ValueError("Checkpoint max_len lệch với decoder khóa")
        if meta["punct_mode"] != lock["punct_mode"]:
            raise ValueError("Checkpoint punct_mode lệch với decoder khóa")

        self.tagger = tagger
        self.meta = meta
        self.lock = lock

    def correct_sentences(self, sentences: list[str]) -> list[list[dict]]:
        """Trả danh sách issue (span theo ký tự trong từng câu) cho mỗi câu vào."""
        if not self.ready:
            raise RuntimeError("ViSpellingCorrector chưa nạp model")

        from vi.data.tokenization import tokenize
        from vi.serving.gector import Thresholds

        punct_mode = self.lock["punct_mode"]
        max_tokens = self.lock["max_input_subwords"]

        token_rows = [tokenize_with_offsets_cached(text) for text in sentences]
        eligible = [
            i
            for i, (tokens, _) in enumerate(token_rows)
            if tokens and len(tokens) <= max_tokens
        ]

        predictions: dict[int, list[str]] = {}
        if eligible:
            batch = [tuple(token_rows[i][0]) for i in eligible]
            thresholds = Thresholds(**self.lock["thresholds"])
            decoded = self.tagger.decode(batch, thresholds, self.lock["max_rounds"])
            predictions.update(
                {i: list(after) for i, after in zip(eligible, decoded, strict=True)}
            )

        results: list[list[dict]] = []
        for index, (tokens, offsets) in enumerate(token_rows):
            after = predictions.get(index, tokens)
            if after == tokens:
                results.append([])
                continue
            results.append(
                diff_issues(
                    tokens,
                    after,
                    offsets,
                    base=0,
                    sentence_index=index,
                    sentence_end=len(sentences[index]),
                    default_category="spelling",
                    reasons=VI_REASONS,
                    id_prefix="vi",
                )
            )
        return results


def tokenize_with_offsets_cached(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Token theo quy ước tag của GECToR kèm offset ký tự trong câu."""
    from vi.data.tokenization import tokenize_with_offsets

    rows = tokenize_with_offsets(text, "keep")
    tokens = [row[0] for row in rows]
    if tokens != [row[0] for row in ws_offsets(text)]:
        raise ValueError("Token GECToR lệch token whitespace của api.text_diff")
    return tokens, [(row[1], row[2]) for row in rows]
