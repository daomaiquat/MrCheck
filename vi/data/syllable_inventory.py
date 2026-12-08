"""Kho âm tiết hợp lệ tiếng Việt — tài sản chung của tầng sinh ứng viên và bộ sinh nhiễu.

Hai vai trò theo ``docs/vi/fill_fix_candidates.md`` (mục 2.1 và mục 5):

1. **Bộ lọc ứng viên tầng 2**: permutation thanh/dấu và cách 1 ký tự đẻ ra nhiều
   chuỗi rác; chỉ giữ chuỗi là âm tiết tiếng Việt hợp lệ (~vài chục nghìn thay vì
   hàng trăm).
2. **Kho cho bộ sinh nhiễu cặp chưa gặp**: sinh âm tiết hợp lệ chưa gặp trong
   train, dạy model cặp sai→đúng mới thay vì lặp lại 1.855 cặp đã quan sát.

Hai lớp dữ liệu:

- **attested** — âm tiết có bằng chứng: token thật từ nguồn train-only đi qua
  ngữ pháp (vocab PhoBERT của checkpoint khóa, target spelling_model train,
  wiki_expansion_train, normalized ViLexNorm train). Dev/SELECT/FINAL không
  dùng làm nội dung kho; SELECT chỉ đọc để báo cáo độ phủ.
- **legal** — không gian sinh từ initial × rhyme × 6 thanh theo quy tắc chính
  tả; mỗi mục mang cờ attested. Lớp này chứa cả âm tiết hiếm chưa xuất hiện
  trong nguồn (phép đo ``vi/evaluation/fn_source_coverage.py``: quy tắc a/b/c
  phủ 97,3% nhóm A — kho phải chứa ≥ 97% gold nhóm A).

Ngữ pháp = phụ âm đầu × vần (không thanh), bỏ dấu thanh trước khi tra. Quy tắc
kết hợp initial×rhyme chỉ áp cho bước SINH không gian legal (chặn "ka", "ge");
bước kiểm tra hình dạng không dùng quy tắc đó nên vẫn nhận "gì", "giữa".

Chạy (từ gốc repo, CPU, tái lập hoàn toàn — không RNG):
    python -X utf8 -m vi.data.syllable_inventory \
        --output data/vi/generated/syllable_inventory.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from vi.data.vsec_style_noise import split_token_edges

# ---------------------------------------------------------------- ngữ pháp
INITIALS = ("", "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh", "l",
            "m", "n", "ng", "ngh", "nh", "p", "ph", "q", "r", "s", "t", "th",
            "tr", "v", "x")

RHYMES = (
    # nucleus a
    "a", "ac", "ach", "ai", "am", "an", "ang", "anh", "ao", "ap", "at", "au", "ay",
    # nucleus ă
    "ă", "ăc", "ăch", "ăm", "ăn", "ăng", "ăp", "ăt",
    # nucleus â
    "â", "âc", "âch", "âi", "âm", "ân", "âng", "âp", "ât", "âu", "ây",
    # nucleus e
    "e", "ec", "ech", "em", "en", "eng", "ep", "et", "eo",
    # nucleus ê
    "ê", "êc", "êch", "êm", "ên", "ênh", "êp", "êt", "êu",
    # nucleus i / y (y là cách viết khác của i ở vị trí nhân)
    "i", "ia", "ich", "im", "in", "inh", "ip", "it", "iu",
    "iê", "iêc", "iêm", "iên", "iêng", "iêp", "iêt", "iêu",
    "y", "yêm", "yên", "yêt", "yêu",
    # nucleus o
    "o", "oc", "oi", "om", "on", "ong", "op", "ot",
    # nucleus ô
    "ô", "ôc", "ôi", "ôm", "ôn", "ông", "ôp", "ôt", "ôu",
    # nucleus ơ
    "ơ", "ơc", "ơi", "ơm", "ơn", "ơng", "ơp", "ơt",
    # nucleus u
    "u", "uc", "ui", "um", "un", "ung", "up", "ut",
    # nucleus ư
    "ư", "ưc", "ưi", "ưm", "ưn", "ưng", "ưp", "ưt", "ưa", "ưu",
    # glide o
    "oa", "oac", "oach", "oai", "oam", "oan", "oang", "oanh", "oat", "oay",
    "oă", "oăc", "oăch", "oăm", "oăn", "oăng", "oăt",
    "oe", "oem", "oen", "oet",
    # glide u
    "ua", "uai", "uan", "uang", "uat", "uay",
    "uă", "uăc", "uăch", "uăm", "uăn", "uăng", "uăp", "uăt",
    "uâ", "uây", "uân", "uât",
    "uơ", "uanh",
    "ue", "uen", "uet", "uê", "uên", "uênh",
    "uô", "uôc", "uôi", "uôm", "uôn", "uông", "uôp", "uôt",
    "ươ", "ươc", "ươi", "ươm", "ươn", "ương", "ươp", "ươt", "ươu",
    "uy", "uya", "uynh", "uyt", "uyên", "uyêt", "uit",
)

RHYME_SET = frozenset(RHYMES)

VN_LETTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyz"
    "ăâđêôơư"
    "áàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩị"
    "óòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
)

TONED_TO_BASE = {}
_TONE_FORMS = {
    "a": "àáảãạ", "ă": "ằắẳẵặ", "â": "ầấẩẫậ",
    "e": "èéẻẽẹ", "ê": "ềếểễệ", "i": "ìíỉĩị",
    "o": "òóỏõọ", "ô": "ồốổỗộ", "ơ": "ờớởỡợ",
    "u": "ùúủũụ", "ư": "ừứửữự", "y": "ỳýỷỹỵ",
}
for _base, _marks in _TONE_FORMS.items():
    for _marked in _marks:
        TONED_TO_BASE[_marked] = _base
TONES = ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")
VOWEL_CHARS = frozenset(
    "aăâeêioôơuưyáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩị"
    "óòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
)
FINAL_CONSONANTS = ("ng", "ch", "nh", "c", "m", "n", "p", "t")
AMBIGUOUS_PAIRS = ("ia", "ua", "ưa", "uy")


def strip_tone_marks(text: str) -> str:
    """Bỏ dấu thanh, giữ nguyên dấu phụ tách chữ (á→a, ế→ê, ưở→ơ)."""
    return "".join(TONED_TO_BASE.get(ch, ch) for ch in text.lower())


def is_valid_syllable(token: str) -> bool:
    """Hình dạng âm tiết tiếng Việt: toàn chữ VN, tách được initial × rhyme."""
    if not token:
        return False
    text = token.lower()
    if len(text) > 8 or any(ch not in VN_LETTERS for ch in text):
        return False
    skeleton = strip_tone_marks(text)
    return any(skeleton.startswith(initial) and skeleton[len(initial):] in RHYME_SET
               for initial in INITIALS)


def _combo_ok(initial: str, rhyme: str) -> bool:
    """Quy tắc chính tả initial×rhyme — chỉ dùng khi SINH không gian legal."""
    if initial == "q":
        return rhyme.startswith("u")
    if initial == "g":
        return rhyme[0] in "aăâoôơuư" or rhyme == "ia"
    if initial == "gi":
        return rhyme[0] in "aăâơ" or rhyme.startswith("ưa")
    if initial == "gh":
        return rhyme[0] in "eêi" and not rhyme.startswith(("ia", "iê"))
    if initial == "ng":
        return rhyme[0] in "aăâoôơuư"
    if initial == "ngh":
        return rhyme[0] in "eêi" and not rhyme.startswith("ia")
    if initial == "c":
        return rhyme[0] in "aăâoôơuư"
    if initial == "k":
        return rhyme[0] in "eêiy" or rhyme.startswith(("u", "oa", "oă", "oe"))
    return True


def tone_positions(rhyme: str) -> list[int]:
    """Vị trí nguyên âm mang dấu thanh trong vần: bỏ phụ âm cuối, bỏ đuôi
    trượt i/u/o; cặp ia/ua/ưa/uy nhận dấu trên cả hai vị trí (múa/lùa vs
    quý/lụy) — dạng chuẩn đứng đầu."""
    end = len(rhyme)
    for final in FINAL_CONSONANTS:
        if rhyme.endswith(final) and len(rhyme) > len(final):
            end = len(rhyme) - len(final)
            break
    head = rhyme[:end]
    if len(head) >= 2 and head[-1] in "iuo" and head[-2] in VOWEL_CHARS:
        head = head[:-1]
    if head in AMBIGUOUS_PAIRS:
        return [1, 0] if head == "uy" else [0, 1]
    start = 0
    if len(head) >= 2 and head[0] in "uo" and head[1] in VOWEL_CHARS \
            and not (head[0] == "u" and head[1] == "a"):
        start = 1
    rest = head[start:]
    if len(rest) == 2 and rest[1] in "êôơ":
        return [start + 1]
    return [start]


def tone_forms(initial: str, rhyme: str, tone: str) -> list[str]:
    """Chèn dấu thanh vào vần tại các vị trí hợp lệ."""
    if tone == "ngang":
        return [initial + rhyme]
    forms = []
    for index in tone_positions(rhyme):
        base = strip_tone_marks(rhyme)
        mark = _TONE_FORMS[base[index]][TONES.index(tone) - 1]
        forms.append(initial + base[:index] + mark + base[index + 1:])
    return forms


def generate_legal() -> dict[str, bool]:
    """Không gian âm tiết hợp lệ; giá trị = attested (điền sau)."""
    legal: dict[str, bool] = {}
    for initial in INITIALS:
        for rhyme in RHYMES:
            if not _combo_ok(initial, rhyme):
                continue
            for tone in TONES:
                for form in tone_forms(initial, rhyme, tone):
                    legal[form] = False
    return legal


# ---------------------------------------------------------------- attested
def _iter_cores(text: str):
    for token in text.split():
        core = split_token_edges(token)[1]
        if core:
            yield core


def collect_attested(vocab: Path, spelling_train: Path, wiki_expansion: Path,
                     vilexnorm_train: Path) -> tuple[dict[str, bool], dict]:
    """Token thật (train-only) đi qua ngữ pháp → attested. Trả (kho, manifest)."""
    attested: dict[str, bool] = {}
    manifest: dict = {}

    def feed(text_iter, key: str, path: Path) -> None:
        n_tokens = n_pass = 0
        for text in text_iter:
            for core in _iter_cores(text):
                n_tokens += 1
                candidate = core.lower()
                if is_valid_syllable(candidate):
                    n_pass += 1
                    attested.setdefault(candidate, False)
        manifest[key] = {"path": str(path), "sha256": sha256_of(path),
                         "n_tokens": n_tokens, "n_pass_grammar": n_pass}

    with vocab.open(encoding="utf-8") as stream:
        feed((line.split()[0] for line in stream if line.strip()
              and "@@" not in line), "phobert_vocab", vocab)
    with spelling_train.open(encoding="utf-8") as stream:
        feed((json.loads(line).get("target", "") for line in stream if line.strip()),
             "spelling_train_targets", spelling_train)
    with wiki_expansion.open(encoding="utf-8") as stream:
        feed((json.loads(line).get("text", "") for line in stream if line.strip()),
             "wiki_expansion_train", wiki_expansion)
    with vilexnorm_train.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        feed((row[2] for row in reader if len(row) >= 3),
             "vilexnorm_train_normalized", vilexnorm_train)
    return attested, manifest


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ---------------------------------------------------------------- độ phủ
def _slot_gold_cores(slot: dict) -> list[list[str]]:
    out = []
    for alt in slot["gold"]:
        cores = [split_token_edges(token)[1].lower() for token in alt]
        out.append([core for core in cores if core])
    return out


def coverage_report(union: set[str], analysis_path: Path) -> dict:
    """Độ phủ kho trên gold của các slot FN (đọc chẩn đoán, không đổi kho)."""
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    missed = analysis["missed_slots"]
    report: dict = {}
    for label, slots in (("group_a", [s for s in missed
                                      if s["category"] == "not_representable"]),
                         ("fn_all", missed)):
        n = covered = 0
        uncovered = []
        for slot in slots:
            n += 1
            if any(all(core in union for core in alt)
                   for alt in _slot_gold_cores(slot)):
                covered += 1
            else:
                uncovered.append({"source": slot["source"], "gold": slot["gold"]})
        report[label] = {"n_slots": n, "covered": covered,
                         "ratio": round(covered / max(n, 1), 4),
                         "uncovered_examples": uncovered[:10]}
    return report


# ---------------------------------------------------------------- dựng kho
def build_inventory(vocab: Path, spelling_train: Path, wiki_expansion: Path,
                   vilexnorm_train: Path, analysis_path: Path) -> dict:
    attested, manifest = collect_attested(vocab, spelling_train, wiki_expansion,
                                           vilexnorm_train)
    union = generate_legal()
    for syllable in attested:
        union[syllable] = True
    coverage = coverage_report(set(union), analysis_path)
    return {
        "run": "syllable_inventory",
        "n_syllables": len(union),
        "n_attested": sum(union.values()),
        "syllables": sorted(union),
        "attested": sorted(s for s, value in union.items() if value),
        "grammar": {"n_initials": len(INITIALS), "n_rhymes": len(RHYME_SET)},
        "sources": manifest,
        "coverage": coverage,
    }


def load_inventory(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"syllables": set(data["syllables"]),
            "attested": set(data["attested"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dựng kho âm tiết hợp lệ tiếng Việt")
    parser.add_argument("--vocab", type=Path,
                        default=Path("checkpoints/vi/gector_followup/keep_0p5/vocab.txt"))
    parser.add_argument("--spelling-train", type=Path,
                        default=Path("data/vi/training/spelling_model/train.jsonl"))
    parser.add_argument("--wiki-expansion", type=Path,
                        default=Path("data/vi/raw/wiki_expansion_train.jsonl"))
    parser.add_argument("--vilexnorm-train", type=Path,
                        default=Path("data/vi/raw/vilexnorm/train.csv"))
    parser.add_argument("--analysis", type=Path,
                        default=Path("runs/vi/gector_select_diagnosis/select_error_analysis.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/vi/generated/syllable_inventory.json"))
    args = parser.parse_args()

    inventory = build_inventory(args.vocab, args.spelling_train, args.wiki_expansion,
                                args.vilexnorm_train, args.analysis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, ensure_ascii=False), encoding="utf-8")
    group_a = inventory["coverage"]["group_a"]
    print(f"[INVENTORY] {inventory['n_syllables']:,} âm tiết hợp lệ "
          f"({inventory['n_attested']:,} attested)")
    print(f"[COVERAGE] nhóm A: {group_a['covered']}/{group_a['n_slots']} "
          f"({group_a['ratio']:.1%}) | toàn FN: "
          f"{inventory['coverage']['fn_all']['covered']}/"
          f"{inventory['coverage']['fn_all']['n_slots']}")
    print(f"[REPORT] {args.output}")


if __name__ == "__main__":
    main()
