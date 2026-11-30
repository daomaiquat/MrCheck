# -*- coding: utf-8 -*-
"""
en/fluency_scorer.py — Điểm trôi chảy GPT-2 cho ứng viên (plan I.5.4, E.2)

pll_tok = log-prob trung bình mỗi token của câu dưới GPT-2 (cao hơn = trôi chảy hơn).
Nhánh Anh dùng GPT-2 (mô hình nhân quả) thay cho pseudo-log-likelihood của MLM như nhánh Việt,
nhưng vẫn ghi vào trường `pll_tok` của schema I.3 để tầng chọn dùng chung.

Chạy trên laptop CPU (GPT-2 small, khoảng 5–10 phút cho 11.500 ứng viên):
    python -m en.fluency_scorer --cands runs/en/candidates/t5.tune.jsonl
File ứng viên được ghi đè, điền trường pll_tok; cấu hình ghi vào <file>.pll.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

MODEL_NAME = "openai-community/gpt2"


class GPT2Scorer:
    def __init__(self, model_name: str = MODEL_NAME, device: Optional[str] = None, batch_size: int = 32,
                 max_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.name, self.batch_size, self.max_tokens = model_name, batch_size, max_tokens
        self.bos = self.tokenizer.bos_token_id          # GPT-2: <|endoftext|>

    def score(self, texts: Sequence[str], progress: bool = True) -> List[float]:
        """Log-prob trung bình mỗi token. Thêm BOS ở đầu để token đầu tiên cũng được chấm."""
        F = self.torch.nn.functional
        ids = [[self.bos] + self.tokenizer(t)["input_ids"][:self.max_tokens] for t in texts]
        out = [0.0] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        batches = range(0, len(order), self.batch_size)
        if progress:
            try:
                from tqdm import tqdm
                batches = tqdm(batches, desc="GPT-2 chấm trôi chảy")
            except ImportError:
                pass
        for b in batches:
            chunk = order[b:b + self.batch_size]
            L = max(len(ids[i]) for i in chunk)
            inp = self.torch.full((len(chunk), L), self.bos, dtype=self.torch.long)
            mask = self.torch.zeros((len(chunk), L), dtype=self.torch.long)
            for j, i in enumerate(chunk):
                inp[j, :len(ids[i])] = self.torch.tensor(ids[i])
                mask[j, :len(ids[i])] = 1
            inp, mask = inp.to(self.device), mask.to(self.device)
            with self.torch.no_grad():
                logits = self.model(input_ids=inp, attention_mask=mask).logits
            logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
            tgt = inp[:, 1:]
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
            n = mask[:, 1:].sum(dim=1).clamp(min=1)
            for j, i in enumerate(chunk):
                out[i] = round(float(tok_lp[j].sum() / n[j]), 4)
        return out


def fill_candidates(path: Path, scorer, progress: bool = True) -> Dict[str, object]:
    """Điền pll_tok cho mọi dòng của candidates.jsonl (chấm mỗi chuỗi duy nhất một lần)."""
    path = Path(path)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    uniq = sorted({r["candidate_text"] for r in rows})
    t0 = time.time()
    scores = dict(zip(uniq, scorer.score(uniq, progress=progress)))
    for r in rows:
        r["pll_tok"] = scores[r["candidate_text"]]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)
    info = {"model": scorer.name, "rows": len(rows), "unique_texts": len(uniq),
            "seconds": round(time.time() - t0, 1), "device": getattr(scorer, "device", "?")}
    path.with_suffix(".pll.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Điền pll_tok (GPT-2) vào candidates.jsonl")
    ap.add_argument("--cands", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)
    info = fill_candidates(args.cands, GPT2Scorer(batch_size=args.batch_size))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
