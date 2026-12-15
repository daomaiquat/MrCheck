# -*- coding: utf-8 -*-
"""
en/margin_pipeline.py — Pipeline tiếng Anh hoàn chỉnh cho một đoạn văn (plan I.2, E.1)

    đoạn văn -> tách câu (offset) -> T5 sinh K ứng viên/câu -> pool (lọc, thêm câu gốc)
             -> T5 chấm logp_tok + GPT-2 chấm pll_tok -> tầng chọn (cấu hình KHÓA từ TUNE)
             -> ghép đoạn giữ nguyên khoảng trắng

Dùng cho demo và cho api/dispatcher.py:
    from en.margin_pipeline import EnglishPipeline
    pipe = EnglishPipeline()                    # lần đầu tải T5 (~900 MB) + GPT-2 (~500 MB)
    out = pipe.correct("He go to school yesterday. She like it.")
    out["corrected"], out["sentences"]
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from common.beam_pool import build_pool
from common.span_merger import merge
from common.margin_selection import SelectionConfig, select
from common.span_splitter import split_spans

ROOT = Path(__file__).resolve().parents[1]
LOCKED_CONFIG = ROOT / "en" / "run_c.locked.json"


def load_locked_config(path: Path = LOCKED_CONFIG) -> SelectionConfig:
    chosen = json.loads(Path(path).read_text(encoding="utf-8"))["chosen"]
    if chosen.get("tau") is None:
        chosen["tau"] = float("-inf")
    return SelectionConfig(**chosen)


class EnglishPipeline:
    def __init__(self, generator=None, scorer=None, config: Optional[SelectionConfig] = None,
                 k: int = 5, device: Optional[str] = None):
        if generator is None:
            from en.candidate_generators.t5_beam_generator import T5Generator
            generator = T5Generator(num_beams=k, num_return=k, device=device, batch_size=8)
        if scorer is None:
            from en.gpt2_fluency import GPT2Scorer
            scorer = GPT2Scorer(device=device)
        self.gen, self.scorer = generator, scorer
        self.cfg = config or load_locked_config()

    def correct(self, text: str) -> Dict[str, object]:
        spans = split_spans(text)
        sources = [text[s:e] for s, e in spans]
        if not sources:
            return {"original": text, "corrected": text, "top1": text, "sentences": []}

        raw = self.gen.generate(sources)
        pools: List[List[dict]] = []
        for src, cands in zip(sources, raw):
            pool, _ = build_pool(src, {self.gen.name: cands})
            pools.append([asdict(c) for c in pool])

        flat = [(i, c) for i, p in enumerate(pools) for c in p]
        logps = self.gen.score([sources[i] for i, _ in flat], [c["candidate_text"] for _, c in flat])
        plls = self.scorer.score([c["candidate_text"] for _, c in flat], progress=False)
        for (_, c), (s, n), pl in zip(flat, logps, plls):
            c["seq_logp"], c["logp_tok"], c["pll_tok"] = round(s, 4), round(s / max(n, 1), 4), pl

        chosen, top1, info = [], [], []
        for src, (s, e), pool in zip(sources, spans, pools):
            j, reason, n_filtered = select(pool, self.cfg)
            pick = pool[j]
            top = next((c for c in pool if c["beam_rank"] == 0), None)
            chosen.append(None if pick["gen_source"] == "original" else pick["candidate_text"])
            top1.append(top["candidate_text"] if top else None)
            info.append({"start": s, "end": e, "source": src,
                         "top1": top["candidate_text"] if top else src,
                         "chosen": pick["candidate_text"], "reason": reason,
                         "beam_rank": pick["beam_rank"], "n_candidates": len(pool) - 1,
                         "n_filtered": n_filtered, "candidates": pool})
        return {"original": text, "corrected": merge(text, spans, chosen),
                "top1": merge(text, spans, top1), "sentences": info, "config": self.cfg.to_dict()}
