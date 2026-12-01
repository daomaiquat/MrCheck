# -*- coding: utf-8 -*-
"""
en/candidate_generators/t5_generator.py — Sinh ứng viên bằng T5 (plan E.2, I.5) -> run B

Việc file này làm
-----------------
1. Đọc câu của một split từ `runs/en/data/sentences.jsonl` (do m2_loader tạo).
2. T5 (`vennify/t5-base-grammar-correction`, tiền tố "grammar: ") sinh K ứng viên bằng beam search.
3. Gom pool qua common/candidate_pool.py (chuẩn hóa, lọc trùng/rỗng/vỡ câu, thêm câu gốc).
4. Chấm lại MỌI ứng viên trong pool (kể cả câu gốc) bằng teacher forcing dưới cùng mô hình:
   seq_logp = tổng log-prob, logp_tok = trung bình theo token (plan I.5.3).
5. Ghi:
     runs/en/candidates/t5.<split>.jsonl      candidates.jsonl đúng schema I.3
     runs/en/candidates/t5.<split>.manifest.json  cấu hình chạy
     runs/en/hyp/t5_top1.<split>.txt           top-1 mỗi câu -> chấm run B bằng errant_wrapper
6. In chẩn đoán pool (plan I.5.6): top-1 giữ nguyên, độ đa dạng, Oracle khớp gold.

Chạy (nên chạy trên Colab/Kaggle GPU; laptop CPU chỉ nên thử --limit 30):
    python -m en.candidate_generators.t5_generator --split tune --k 5
Rồi chấm trên laptop:
    python -m en.evaluation.errant_wrapper --hyp runs/en/hyp/t5_top1.tune.txt --split tune --name t5_top1
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from common.candidate_pool import Candidate, build_pool

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "runs" / "en" / "data"
CAND_DIR = ROOT / "runs" / "en" / "candidates"
HYP_DIR = ROOT / "runs" / "en" / "hyp"
MODEL_NAME = "vennify/t5-base-grammar-correction"
PREFIX = "grammar: "
_WS = re.compile(r"\s+")


class T5Generator:
    def __init__(self, model_name: str = MODEL_NAME, prefix: str = PREFIX, device: Optional[str] = None,
                 batch_size: int = 16, max_input_tokens: int = 256, num_beams: int = 5,
                 num_return: int = 5, length_penalty: float = 1.0):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # T5 chạy fp16 dễ ra NaN -> giữ fp32 (t5-base nhỏ, T4 dư sức)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        self.name, self.prefix = model_name, prefix
        self.batch_size, self.max_input_tokens = batch_size, max_input_tokens
        self.num_beams, self.num_return = max(num_beams, num_return), num_return
        self.length_penalty = length_penalty
        self.n_too_long = 0

    def config(self) -> dict:
        return {"model": self.name, "prefix": self.prefix, "num_beams": self.num_beams, "K": self.num_return,
                "length_penalty": self.length_penalty, "max_input_tokens": self.max_input_tokens,
                "device": self.device}

    def _encode(self, texts: Sequence[str]):
        enc = self.tokenizer([self.prefix + t for t in texts], return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}

    def generate(self, sources: Sequence[str]) -> List[List[str]]:
        """K ứng viên theo thứ hạng beam cho mỗi câu. Câu quá dài: trả [] (pool chỉ còn câu gốc)."""
        out: List[List[str]] = [[] for _ in sources]
        lengths = [len(self.tokenizer(self.prefix + s)["input_ids"]) for s in sources]
        idx = [i for i, n in enumerate(lengths) if n <= self.max_input_tokens]
        self.n_too_long += len(sources) - len(idx)
        idx.sort(key=lambda i: lengths[i])
        for b in range(0, len(idx), self.batch_size):
            chunk = idx[b:b + self.batch_size]
            enc = self._encode([sources[i] for i in chunk])
            max_new = min(512, int(enc["input_ids"].shape[1] * 1.5) + 20)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, num_beams=self.num_beams, num_return_sequences=self.num_return,
                                          max_new_tokens=max_new, length_penalty=self.length_penalty,
                                          early_stopping=True)
            texts = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            for j, i in enumerate(chunk):
                out[i] = texts[j * self.num_return:(j + 1) * self.num_return]
        return out

    def score(self, sources: Sequence[str], targets: Sequence[str]) -> List[Tuple[float, int]]:
        """Teacher forcing: (tổng log P(target | source), số token target) cho từng cặp."""
        F = self.torch.nn.functional
        results: List[Tuple[float, int]] = [(0.0, 0)] * len(sources)
        order = sorted(range(len(sources)), key=lambda i: len(sources[i]) + len(targets[i]))
        for b in range(0, len(order), self.batch_size * 2):
            chunk = order[b:b + self.batch_size * 2]
            enc = self._encode([sources[i] for i in chunk])
            lab = self.tokenizer([targets[i] for i in chunk], return_tensors="pt", padding=True)["input_ids"]
            lab = lab.to(self.device)
            lab[lab == self.tokenizer.pad_token_id] = -100
            with self.torch.no_grad():
                logits = self.model(**enc, labels=lab).logits
            logp = F.log_softmax(logits.float(), dim=-1)
            mask = lab != -100
            tok_lp = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
            for j, i in enumerate(chunk):
                results[i] = (float(tok_lp[j].sum()), int(mask[j].sum()))
        return results


def _norm(t: str) -> str:
    return _WS.sub(" ", t).strip()


def run(rows: List[dict], gen, split: str, out_tag: str = "t5", score: bool = True,
        cand_dir: Path = CAND_DIR, hyp_dir: Path = HYP_DIR, **norm_kwargs) -> dict:
    """rows: các dòng sentences.jsonl. gen: đối tượng có generate()/score()/config()/name."""
    t0 = time.time()
    sources = [r["source_text"] for r in rows]
    raw = gen.generate(sources)

    pools, top1 = [], []
    drop = {"empty": 0, "duplicate": 0, "same_as_source": 0, "sentence_count": 0}
    for src, cands in zip(sources, raw):
        pool, st = build_pool(src, {gen.name: cands}, **norm_kwargs)
        pools.append(pool)
        drop["empty"] += st.dropped_empty
        drop["duplicate"] += st.dropped_duplicate
        drop["same_as_source"] += st.dropped_same_as_source
        drop["sentence_count"] += st.dropped_sentence_count
        # top-1 = beam 1 sau chuẩn hóa; không có ứng viên hợp lệ ở hạng 0 thì giữ câu gốc
        first = next((c for c in pool if c.beam_rank == 0), None)
        top1.append(first.candidate_text if first else src)

    if score:
        pairs = [(src, c) for src, pool in zip(sources, pools) for c in pool]
        scores = gen.score([p[0] for p in pairs], [p[1].candidate_text for p in pairs])
        for (_, c), (s, n) in zip(pairs, scores):
            c.seq_logp, c.logp_tok = round(s, 4), round(s / max(n, 1), 4)

    cand_dir.mkdir(parents=True, exist_ok=True)
    hyp_dir.mkdir(parents=True, exist_ok=True)
    with (cand_dir / f"{out_tag}.{split}.jsonl").open("w", encoding="utf-8") as fh:
        for r, pool in zip(rows, pools):
            for c in pool:
                fh.write(json.dumps(c.to_row(r.get("para_id", r.get("essay_id")), r["sent_id"], r["source_text"]),
                                    ensure_ascii=False) + "\n")
    (hyp_dir / f"{out_tag}_top1.{split}.txt").write_text("".join(t + "\n" for t in top1), encoding="utf-8")

    # ---- chẩn đoán pool (plan I.5.6) ----
    n = len(rows)
    golds = [_norm(r["gold_text"]) if r.get("gold_text") is not None else None for r in rows]
    diag = {
        "sentences": n,
        "too_long_skipped": getattr(gen, "n_too_long", 0),
        "top1_unchanged": sum(_norm(t) == _norm(s) for t, s in zip(top1, sources)) / n,
        "pool_size_mean": sum(len(p) for p in pools) / n,
        "diverse_2plus_model_cands": sum(sum(c.gen_source != "original" for c in p) >= 2 for p in pools) / n,
        "top1_exact_gold": sum(_norm(t) == g for t, g in zip(top1, golds)) / n if golds[0] is not None else None,
        "oracle_exact_gold": (sum(any(_norm(c.candidate_text) == g for c in p) for p, g in zip(pools, golds)) / n
                              if golds[0] is not None else None),
        "dropped": drop,
        "seconds": round(time.time() - t0, 1),
    }
    manifest = {"run": f"{out_tag}.{split}", "generator": gen.config(), "normalization": norm_kwargs,
                "python": platform.python_version(), "diagnostics": diag,
                "outputs": {"candidates": f"{out_tag}.{split}.jsonl", "top1": f"{out_tag}_top1.{split}.txt"}}
    try:
        import torch
        import transformers
        manifest["libs"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    except ImportError:
        pass
    (cand_dir / f"{out_tag}.{split}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return diag


def load_rows(split: str, data_dir: Path = DATA_DIR, limit: Optional[int] = None,
              input_path: Optional[Path] = None) -> List[dict]:
    """Mặc định: câu M2 trong sentences.jsonl. --input: file câu khác (vd câu tách từ đoạn)."""
    path = Path(input_path) if input_path else data_dir / "sentences.jsonl"
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["split"] == split]
    return rows[:limit] if limit else rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Sinh ứng viên T5 cho run B")
    ap.add_argument("--split", default="tune", choices=["tune", "final"])
    ap.add_argument("--k", type=int, default=5, help="số ứng viên mỗi câu")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="chỉ chạy N câu đầu (để thử)")
    ap.add_argument("--no-score", action="store_true", help="bỏ bước chấm logp (nhanh hơn)")
    ap.add_argument("--input", type=Path, help="file câu khác sentences.jsonl, vd runs/en/data/para_sentences.jsonl")
    ap.add_argument("--tag", default="t5", help="tiền tố tên file đầu ra")
    args = ap.parse_args(argv)
    if args.split == "final":
        print("⚠️  Sinh ứng viên cho FINAL: chỉ làm khi cấu hình đã khóa (plan I.8).")

    rows = load_rows(args.split, limit=args.limit, input_path=args.input)
    gen = T5Generator(num_beams=args.beams, num_return=args.k, batch_size=args.batch_size)
    print(f"{len(rows)} câu, thiết bị: {gen.device}")
    tag = args.tag if not args.limit else f"{args.tag}_limit{args.limit}"
    diag = run(rows, gen, args.split, out_tag=tag, score=not args.no_score)
    print(json.dumps(diag, ensure_ascii=False, indent=2))
    print(f"\nTop-1 ghi tại runs/en/hyp/{tag}_top1.{args.split}.txt")


if __name__ == "__main__":
    main()
