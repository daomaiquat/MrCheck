from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data_en" / "wi+locness"
DEFAULT_M2 = DEFAULT_DATA / "m2" / "ABCN.dev.gold.bea19.m2"
DEFAULT_JSON_DIR = DEFAULT_DATA / "json"
DEFAULT_OUT = ROOT / "runs" / "en" / "data"
SUBSETS = ("A", "B", "C", "N")          

SKIP_TYPES = {"noop", "UNK", "Um"}


@dataclass(frozen=True)
class M2Edit:
    start: int          
    end: int           
    type: str         
    correction: str    
    coder: int        

    @property
    def is_correction(self) -> bool:
        return self.type not in SKIP_TYPES

    @property
    def operation(self) -> str:
        return self.type.split(":", 1)[0] if ":" in self.type else self.type


@dataclass
class M2Sentence:
    m2_index: int                   
    tokens: List[str]
    edits: List[M2Edit]
    raw_block: str                 
    subset: Optional[str] = None     
    essay_id: Optional[str] = None
    cefr: Optional[str] = None
    sent_in_essay: Optional[int] = None
    split: Optional[str] = None      

    @property
    def sent_id(self) -> str:
        if self.essay_id is not None:
            return f"{self.essay_id}-{self.sent_in_essay:03d}"
        return f"m2-{self.m2_index:05d}"

    @property
    def source_tok(self) -> str:
        return " ".join(self.tokens)

    def correction_edits(self, coder: int = 0) -> List[M2Edit]:
        return [e for e in self.edits if e.coder == coder and e.is_correction]

    def has_error(self, coder: int = 0) -> bool:
        return any(e.coder == coder and e.type != "noop" for e in self.edits)

    def gold_tokens(self, coder: int = 0) -> List[str]:
        return apply_edits(self.tokens, self.edits, coder)


class M2FormatError(ValueError):
    pass


def parse_m2(path: Path | str) -> List[M2Sentence]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    blocks = [b for b in re.split(r"\n[ \t]*\n", text.strip()) if b.strip()]
    sentences: List[M2Sentence] = []
    for i, block in enumerate(blocks):
        lines = block.split("\n")
        if not lines[0].startswith("S"):
            raise M2FormatError(f"{path.name}: khối {i} không bắt đầu bằng 'S ': {lines[0][:60]!r}")
        tokens = lines[0][2:].split()
        edits = []
        for ln in lines[1:]:
            if not ln.startswith("A "):
                raise M2FormatError(f"{path.name}: khối {i} có dòng lạ: {ln[:60]!r}")
            fields = ln[2:].split("|||")
            if len(fields) != 6:
                raise M2FormatError(f"{path.name}: khối {i} cần 6 trường, có {len(fields)}: {ln[:80]!r}")
            start, end = map(int, fields[0].split())
            edit = M2Edit(start, end, fields[1], fields[2], int(fields[5]))
            if edit.type != "noop" and not (0 <= start <= end <= len(tokens)):
                raise M2FormatError(f"{path.name}: khối {i} span {start}-{end} vượt {len(tokens)} token")
            edits.append(edit)
        sentences.append(M2Sentence(i, tokens, edits, block))
    return sentences


def apply_edits(tokens: Sequence[str], edits: Iterable[M2Edit], coder: int = 0) -> List[str]:
    out = list(tokens)
    offset = 0
    last_end = -1
    for e in sorted((e for e in edits if e.coder == coder and e.is_correction),
                    key=lambda e: (e.start, e.end)):
        if e.start < last_end:
            raise M2FormatError(f"edit chồng lấn tại {e.start}-{e.end}: {e.type}")
        cor = e.correction.split()
        out[e.start + offset:e.end + offset] = cor
        offset += len(cor) - (e.end - e.start)
        last_end = e.end
    return out


_ATTACH_LEFT = {",", ".", "!", "?", ";", ":", "%", ")", "]", "}", "..", "...", "…"}
_CONTRACTIONS = {"'s", "n't", "'re", "'ve", "'ll", "'d", "'m", "’s", "n’t", "’re", "’ve", "’ll", "’d", "’m"}
_ATTACH_RIGHT = {"(", "[", "{", "$", "£", "€", "#"}


def detokenize(tokens: Sequence[str]) -> str:
    out: List[str] = []
    quote_open = False
    glue_next = False
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if (tok == "-" and out and 0 < i < len(tokens) - 1
                and tokens[i - 1][-1:].isalnum() and tokens[i + 1][:1].isalnum()):
            out.append(tok)
            glue_next = True
            continue
        if tok == '"':
            if quote_open:                     
                out.append(tok)
                quote_open = False
                glue_next = False
            else:                              
                out.append(("" if not out or glue_next else " ") + tok)
                quote_open = True
                glue_next = True
            continue
        attach = (not out or glue_next or tok in _ATTACH_LEFT or low in _CONTRACTIONS)
        out.append(tok if attach else " " + tok)
        glue_next = tok in _ATTACH_RIGHT
    return "".join(out).strip()


_NORM = {"’": "'", "´": "'", "‘": "'", "′": "'", "`": "'", "“": '"', "”": '"', "˝": '"',
         "¨": '"', "„": '"', "『": '"', "』": '"', "–": "-", "—": "-", "―": "-", "¬": "-",
         "、": ",", "，": ",", "：": ":", "；": ";", "？": "?", "！": "!", "ِ": " ", "​": " "}
_NORM_TABLE = {ord(k): v for k, v in _NORM.items()}
_WS = re.compile(r"\s+")


def _char_stream(text: str) -> str:
    return _WS.sub("", text.translate(_NORM_TABLE))


def read_jsonl(path: Path) -> List[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class AlignmentError(RuntimeError):
    pass


def attach_essays(sentences: List[M2Sentence], json_dir: Path | str,
                  subsets: Sequence[str] = SUBSETS, part: str = "dev") -> None:
    json_dir = Path(json_dir)
    i = 0
    for sub in subsets:
        for rec in read_jsonl(json_dir / f"{sub}.{part}.json"):
            target = _char_stream(rec["text"])
            acc, k = "", 0
            while len(acc) < len(target):
                if i >= len(sentences):
                    raise AlignmentError(f"hết câu M2 khi đang ghép bài {rec['id']} ({sub})")
                piece = "".join(sentences[i].tokens)
                if not target.startswith(piece, len(acc)):
                    raise AlignmentError(
                        f"lệch tại bài {rec['id']} ({sub}), câu M2 #{i}: "
                        f"chờ {target[len(acc):len(acc) + 40]!r}, gặp {piece[:40]!r}")
                s = sentences[i]
                s.subset, s.essay_id, s.cefr, s.sent_in_essay = sub, str(rec["id"]), rec.get("cefr"), k
                acc += piece
                i += 1
                k += 1
    if i != len(sentences):
        raise AlignmentError(f"còn {len(sentences) - i} câu M2 không thuộc bài nào")


def assign_splits(sentences: List[M2Sentence], tune_ratio: float = 0.5, seed: int = 13) -> Dict[str, str]:
    by_subset: Dict[str, set] = defaultdict(set)
    for s in sentences:
        if s.essay_id is None:
            raise ValueError("cần chạy attach_essays() trước khi chia")
        by_subset[s.subset].add(s.essay_id)
    rng = random.Random(seed)
    essay_split: Dict[str, str] = {}
    for sub in sorted(by_subset):
        ids = sorted(by_subset[sub])
        rng.shuffle(ids)
        n_tune = round(len(ids) * tune_ratio)
        for j, eid in enumerate(ids):
            essay_split[eid] = "tune" if j < n_tune else "final"
    for s in sentences:
        s.split = essay_split[s.essay_id]
    return essay_split


def compute_stats(sentences: List[M2Sentence], tune_ratio: float, seed: int, m2_path: Path) -> dict:
    def summarize(group: List[M2Sentence]) -> dict:
        ops = Counter(e.operation for s in group for e in s.edits)
        lengths = [len(s.tokens) for s in group]
        return {
            "sentences": len(group),
            "essays": len({s.essay_id for s in group}),
            "sentences_with_error": sum(s.has_error() for s in group),
            "edits_M": ops["M"], "edits_R": ops["R"], "edits_U": ops["U"],
            "UNK": ops["UNK"], "noop": ops["noop"],
            "max_tokens": max(lengths) if lengths else 0,
            "sentences_over_128_tokens": sum(n > 128 for n in lengths),
        }

    stats = {"m2_file": m2_path.name, "tune_ratio": tune_ratio, "seed": seed,
             "all": summarize(sentences)}
    for key in ("split", "subset"):
        for val in sorted({getattr(s, key) for s in sentences}):
            stats[f"{key}={val}"] = summarize([s for s in sentences if getattr(s, key) == val])
    return stats


def export(sentences: List[M2Sentence], out_dir: Path | str, stats: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sentences.jsonl").open("w", encoding="utf-8") as fh:
        for s in sentences:
            gold = s.gold_tokens()
            fh.write(json.dumps({
                "sent_id": s.sent_id, "m2_index": s.m2_index, "essay_id": s.essay_id,
                "subset": s.subset, "cefr": s.cefr, "sent_in_essay": s.sent_in_essay,
                "split": s.split, "lang": "en", "origin": "wi+locness-2.1/ABCN.dev",
                "source_tok": s.source_tok, "source_text": detokenize(s.tokens),
                "gold_tok": " ".join(gold), "gold_text": detokenize(gold),
                "has_error": s.has_error(),
                "edits": [[e.start, e.end, e.type, e.correction] for e in s.edits if e.type != "noop"],
            }, ensure_ascii=False) + "\n")
    for split in ("tune", "final"):
        group = [s for s in sentences if s.split == split]
        (out_dir / f"{split}.m2").write_text("\n\n".join(s.raw_block for s in group) + "\n\n", encoding="utf-8")
        (out_dir / f"{split}.src.tok.txt").write_text("".join(s.source_tok + "\n" for s in group), encoding="utf-8")
        (out_dir / f"{split}.src.txt").write_text("".join(detokenize(s.tokens) + "\n" for s in group), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dev(m2_path: Path | str = DEFAULT_M2, json_dir: Path | str = DEFAULT_JSON_DIR,
             tune_ratio: float = 0.5, seed: int = 13) -> List[M2Sentence]:
    sentences = parse_m2(m2_path)
    attach_essays(sentences, json_dir)
    assign_splits(sentences, tune_ratio, seed)
    return sentences


# ---------------------------------------------------------------------------------------------
# Bộ đọc M2 dạng lớp (M2Loader / M2Example), dùng bởi en/data/m2_alignment.py (pipeline DP).
# Chỉ đọc file M2 thành câu + sửa lỗi, giữ nguyên mọi trường của dòng "A" (kể cả REQUIRED, comment).
# Lớp sửa lỗi của nó tên M2RawEdit để không trùng M2Edit ở trên.
# ---------------------------------------------------------------------------------------------

@dataclass
class M2RawEdit:
    start: int
    end: int
    error_type: str
    correction: str
    required: str
    comment: str
    annotator_id: str


@dataclass
class M2Example:
    source: str
    edits: list[M2RawEdit]


class M2Loader:
    def load(self, path: str | Path) -> list[M2Example]:
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            return self.parse(file.read())

    def parse(self, content: str) -> list[M2Example]:
        if not isinstance(content, str):
            raise TypeError("content must be a string")

        examples = []
        source = None
        edits = []

        def save_example():
            if source is not None:
                examples.append(
                    M2Example(
                        source=source,
                        edits=list(edits),
                    )
                )

        for line in content.splitlines():
            line = line.strip()

            if not line:
                save_example()
                source = None
                edits = []
                continue

            if line.startswith("S "):
                save_example()
                source = line[2:]
                edits = []
                continue

            if line.startswith("A "):
                if source is None:
                    raise ValueError("Annotation found before sentence")

                parts = line[2:].split("|||")

                if len(parts) != 6:
                    raise ValueError(f"Invalid M2 annotation: {line}")

                span = parts[0].split()

                if len(span) != 2:
                    raise ValueError(f"Invalid annotation span: {line}")

                try:
                    start, end = map(int, span)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid annotation span: {line}"
                    ) from exc

                is_noop = parts[1] == "noop" and start == -1 and end == -1

                if not is_noop and (start < 0 or end < start):
                    raise ValueError(f"Invalid annotation span: {line}")

                edits.append(
                    M2RawEdit(
                        start=start,
                        end=end,
                        error_type=parts[1],
                        correction=parts[2],
                        required=parts[3],
                        comment=parts[4],
                        annotator_id=parts[5],
                    )
                )

        save_example()

        return examples


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Nạp M2 W&I+LOCNESS dev, chia TUNE/FINAL theo bài")
    ap.add_argument("--m2", type=Path, default=DEFAULT_M2)
    ap.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tune-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    sentences = load_dev(args.m2, args.json_dir, args.tune_ratio, args.seed)
    stats = compute_stats(sentences, args.tune_ratio, args.seed, args.m2)
    export(sentences, args.out, stats)

    print(f"Đã ghi {args.out}")
    print(f"{'nhóm':<14}{'câu':>7}{'bài':>6}{'câu lỗi':>9}{'M':>7}{'R':>7}{'U':>6}{'UNK':>6}{'>128 tok':>10}")
    for key, v in stats.items():
        if isinstance(v, dict):
            print(f"{key:<14}{v['sentences']:>7}{v['essays']:>6}{v['sentences_with_error']:>9}"
                  f"{v['edits_M']:>7}{v['edits_R']:>7}{v['edits_U']:>6}{v['UNK']:>6}"
                  f"{v['sentences_over_128_tokens']:>10}")


if __name__ == "__main__":
    main()
