"""Wikipedia paragraph collector and 3-level synthetic spelling noise generator.

Implements Plan V.3.3:
- Fetches or loads clean Vietnamese Wikipedia prose paragraphs.
- Splits strictly by article ID/title so all noise variants of an article stay
  in the same split (``train``, ``tune``, or ``final``).
- Produces:
  * ``wiki_clean``: unperturbed original paragraphs (over-correction control).
  * ``wiki_spell_A`` (Level A): missing/swapped Vietnamese diacritics & tones.
  * ``wiki_spell_B`` (Level B): Vietnamese teencode and abbreviations.
  * ``wiki_spell_C`` (Level C): keyboard typos (adjacent key, swap, drop, double, Telex stray).
"""

from __future__ import annotations

import hashlib
import gzip
import json
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import requests

from vi.data import (
    NoiseSlot,
    ViParagraphRecord,
    apply_span_replacements,
    build_paragraph_record,
    normalize_nfc,
    split_sentences_with_spans,
    write_paragraphs_jsonl,
)

# ---------------------------------------------------------------------------
# Vietnamese character / diacritic tables for Level A
# ---------------------------------------------------------------------------

# Maps base vowel + 5 tone marks (ngang, huyền, sắc, hỏi, ngã, nặng)
_TONE_GROUPS: tuple[str, ...] = (
    "aàáảãạ",
    "ăằắẳẵặ",
    "âầấẩẫậ",
    "eèéẻẽẹ",
    "êềếểễệ",
    "iìíỉĩị",
    "oòóỏõọ",
    "ôồốổỗộ",
    "ơờớởỡợ",
    "uùúủũụ",
    "ưừứửữự",
    "yỳýỷỹỵ",
)

_CHAR_TO_GROUP: dict[str, tuple[str, int]] = {}
for _grp in _TONE_GROUPS:
    for _tone_idx, _ch in enumerate(_grp):
        _CHAR_TO_GROUP[_ch] = (_grp, _tone_idx)
        _CHAR_TO_GROUP[_ch.upper()] = (_grp.upper(), _tone_idx)

# Common Vietnamese tone confusion pairs (hỏi <-> ngã, sắc <-> nặng, huyền <-> ngang)
_TONE_SWAP_MAP = {1: 0, 2: 5, 3: 4, 4: 3, 5: 2, 0: 1}
_HAT_STRIP_MAP = str.maketrans(
    "ăâêôơưđĂÂÊÔƠƯĐ",
    "aaeooudAAEOOUD",
)

# ---------------------------------------------------------------------------
# Level B: authentic Vietnamese teencode / abbreviation dictionary
# ---------------------------------------------------------------------------

_TEENCODE_SINGLE: dict[str, list[str]] = {
    "không": ["ko", "k", "khum"],
    "được": ["đc", "dc"],
    "người": ["ng", "ngta"],
    "biết": ["bít", "bit"],
    "nhưng": ["nhg", "nhma"],
    "vậy": ["z", "v"],
    "thì": ["thỳ", "thi"],
    "mình": ["mik", "mk"],
    "bạn": ["bn", "b"],
    "trước": ["trc"],
    "giờ": ["h"],
    "nhiều": ["nhìu"],
    "phải": ["fải", "fai"],
    "với": ["vs"],
    "cũng": ["cx"],
    "nói": ["ns"],
    "rồi": ["r", "rùi"],
    "chưa": ["chx", "ch"],
    "muốn": ["mún"],
    "thích": ["thik"],
    "rất": ["r"],
    "quá": ["wa"],
    "nữa": ["nữ"],
    "luôn": ["lun"],
    "thôi": ["thui"],
    "làm": ["lm"],
    "đây": ["đey"],
    "đó": ["đo"],
    "này": ["nay", "nài"],
    "như": ["nh"],
    "những": ["nhg"],
    "trong": ["trg"],
    "ngoài": ["ngòai"],
    "về": ["zề"],
    "nhà": ["nha"],
    "trường": ["trg"],
    "nước": ["nc"],
    "tiền": ["xiền"],
    "việc": ["v"],
    "còn": ["cn"],
}

_TEENCODE_PHRASES: list[tuple[str, str]] = [
    ("thành phố hồ chí minh", "tphcm"),
    ("thành phố", "tp"),
    ("học sinh", "hs"),
    ("sinh viên", "sv"),
    ("giáo viên", "gv"),
    ("mọi người", "mn"),
    ("bây giờ", "bh"),
    ("hôm nay", "hnay"),
    ("tất cả", "tc"),
    ("bình thường", "bth"),
    ("thời gian", "tgian"),
    ("công việc", "cv"),
    ("vấn đề", "vđ"),
    ("thông tin", "ttin"),
    ("phát triển", "ptrien"),
    ("quan trọng", "qtrong"),
    ("gia đình", "gđ"),
    ("xã hội", "xh"),
    ("việt nam", "vn"),
    ("cảm ơn", "tks"),
]

# ---------------------------------------------------------------------------
# Level C: QWERTY adjacent keys & Telex stray keys
# ---------------------------------------------------------------------------

_QWERTY_ADJACENT: dict[str, str] = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "erfcxs",
    "e": "wsdr",
    "f": "rtgvcd",
    "g": "tyhbvf",
    "h": "yujnbg",
    "i": "ujko",
    "j": "uikmnh",
    "k": "iolmj",
    "l": "opk",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "wedxza",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}

_TELEX_KEYS = ("s", "f", "r", "x", "j", "w")
_WORD_RE = re.compile(r"\b[^\W\d_]+\b", flags=re.UNICODE)


@dataclass
class CleanArticleParagraph:
    """Clean Wikipedia paragraph tagged with its source article identifier."""

    article_id: str
    title: str
    text: str


def _is_clean_prose_paragraph(text: str, min_chars: int = 120, max_chars: int = 1200) -> bool:
    """Filter out headings, lists, stubs, and non-prose blocks from Wikipedia."""
    t = text.strip()
    if not (min_chars <= len(t) <= max_chars):
        return False
    if "\n" in t or t.startswith(("=", "*", "#", "|", "!", "{", "[")):
        return False
    if not re.search(r"[.!?]$", t):
        return False
    # Require >= 2 sentences and Vietnamese diacritics
    spans = split_sentences_with_spans(t)
    if len(spans) < 2:
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 60:
        return False
    if not re.search(r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", t.lower()):
        return False
    # Reject lines heavy on digits/brackets/URLs
    if "http://" in t or "https://" in t or t.count("[") > 2:
        return False
    return True


def _get_json_with_backoff(
    session: requests.Session,
    url: str,
    params: dict,
    timeout: int = 20,
    max_retries: int = 4,
) -> dict:
    for attempt in range(max_retries):
        resp = session.get(url, params=params, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = float(resp.headers.get("Retry-After", 2.0 * (attempt + 1)))
            time.sleep(min(retry_after, 15.0))
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


def fetch_wikipedia_paragraphs(
    seed_titles: Sequence[str] | None = None,
    n_random_pages: int = 120,
    max_paragraphs: int = 1500,
    min_chars: int = 120,
    max_chars: int = 1200,
    user_agent: str = "MrCheckNLP/1.0 (student research project; contact=mrcheck-team@example.org)",
    timeout: int = 20,
    request_delay: float = 0.25,
) -> list[CleanArticleParagraph]:
    """Fetch clean Vietnamese Wikipedia prose paragraphs via MediaWiki batch API."""
    results: list[CleanArticleParagraph] = []
    seen_texts: set[str] = set()
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    api_url = "https://vi.wikipedia.org/w/api.php"

    def _ingest_pages(pages: dict) -> None:
        for pid, pdata in pages.items():
            if len(results) >= max_paragraphs:
                break
            title = str(pdata.get("title", f"page_{pid}"))
            raw_text = str(pdata.get("extract", ""))
            if not raw_text:
                continue
            page_id = str(pdata.get("pageid", pid))
            for para in raw_text.split("\n"):
                para_nfc = normalize_nfc(re.sub(r"\s+", " ", para).strip())
                if para_nfc in seen_texts:
                    continue
                if _is_clean_prose_paragraph(para_nfc, min_chars=min_chars, max_chars=max_chars):
                    seen_texts.add(para_nfc)
                    results.append(
                        CleanArticleParagraph(article_id=f"wiki_{page_id}", title=title, text=para_nfc)
                    )
                    if len(results) >= max_paragraphs:
                        break

    # 1. Seed titles (1 full extract per request; keep seed list modest to avoid rate limits)
    for title in dict.fromkeys(seed_titles or ()):
        if len(results) >= max_paragraphs:
            break
        data = _get_json_with_backoff(
            session,
            api_url,
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "format": "json",
            },
            timeout=timeout,
        )
        _ingest_pages(data.get("query", {}).get("pages", {}))
        time.sleep(request_delay)

    # 2. Random pages using batched generator=random + exintro (20 pages per single HTTP request)
    remaining = max(0, n_random_pages)
    while remaining > 0 and len(results) < max_paragraphs:
        batch = min(20, remaining)
        data = _get_json_with_backoff(
            session,
            api_url,
            {
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": batch,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": batch,
                "format": "json",
            },
            timeout=timeout,
        )
        _ingest_pages(data.get("query", {}).get("pages", {}))
        remaining -= batch
        if remaining > 0:
            time.sleep(request_delay)

    return results


def load_clean_paragraphs_from_file(path: str | Path) -> list[CleanArticleParagraph]:
    """Load clean paragraphs from a local JSONL (``{article_id, title, text}``) or TXT file."""
    p = Path(path)
    items: list[CleanArticleParagraph] = []
    if p.suffix.lower() == ".jsonl" or p.name.endswith(".jsonl.gz"):
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text_nfc = normalize_nfc(obj["text"]).strip()
                if not text_nfc:
                    continue
                items.append(
                    CleanArticleParagraph(
                        article_id=str(obj.get("article_id", obj.get("title", f"art_{idx}"))),
                        title=str(obj.get("title", f"article_{idx}")),
                        text=text_nfc,
                    )
                )
    else:
        with p.open("r", encoding="utf-8") as fh:
            for idx, block in enumerate(fh.read().split("\n\n")):
                text_nfc = normalize_nfc(re.sub(r"\s+", " ", block).strip())
                if _is_clean_prose_paragraph(text_nfc, min_chars=40, max_chars=2000):
                    items.append(
                        CleanArticleParagraph(
                            article_id=f"local_{idx:05d}",
                            title=f"local_{idx:05d}",
                            text=text_nfc,
                        )
                    )
    return items


def split_by_article(
    paragraphs: Sequence[CleanArticleParagraph],
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, list[CleanArticleParagraph]]:
    """Split paragraphs into ``train`` / ``tune`` / ``final`` strictly by ``article_id``.

    Uses shuffled greedy quota balancing by paragraph count so every split stays
    close to its target ratio while keeping all paragraphs of an article together.
    """
    ratios = ratios or {"train": 0.4, "tune": 0.3, "final": 0.3}
    total_r = sum(ratios.values())
    if abs(total_r - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_article: dict[str, list[CleanArticleParagraph]] = {}
    for item in paragraphs:
        by_article.setdefault(item.article_id, []).append(item)

    article_ids = sorted(by_article.keys())
    rng = random.Random(seed)
    rng.shuffle(article_ids)
    # Sort descending by paragraph count (stable after shuffle) to balance large articles
    article_ids.sort(key=lambda aid: len(by_article[aid]), reverse=True)

    active_splits = [k for k, v in ratios.items() if v > 0]
    total_paras = sum(len(v) for v in by_article.values())
    targets = {k: ratios[k] * total_paras for k in active_splits}
    split_map: dict[str, list[CleanArticleParagraph]] = {k: [] for k in ratios}
    counts = {k: 0 for k in active_splits}

    for art_id in article_ids:
        # Pick the split with the largest remaining paragraph deficit relative to target
        best_split = max(
            active_splits,
            key=lambda k: (targets[k] - counts[k]) / max(targets[k], 1.0),
        )
        items = by_article[art_id]
        split_map[best_split].extend(items)
        counts[best_split] += len(items)

    return split_map


# ---------------------------------------------------------------------------
# Corruptors for spelling levels A, B, C
# ---------------------------------------------------------------------------


def _corrupt_level_a_word(word: str, rng: random.Random) -> tuple[str, str]:
    """Level A: drop tone, swap tone (hỏi<->ngã, sắc<->nặng), or strip vowel hat/đ."""
    tone_positions = [i for i, ch in enumerate(word) if ch in _CHAR_TO_GROUP and _CHAR_TO_GROUP[ch][1] != 0]
    all_vowel_positions = [i for i, ch in enumerate(word) if ch in _CHAR_TO_GROUP]
    has_hat_or_d = any(ch in _HAT_STRIP_MAP for ch in word)

    modes: list[str] = []
    if tone_positions:
        modes.extend(["drop_tone", "swap_tone"])
    if has_hat_or_d:
        modes.append("strip_hat_d")
    if not modes and all_vowel_positions:
        modes.append("swap_tone")
    if not modes:
        return word, "none"

    mode = rng.choice(modes)
    chars = list(word)
    if mode == "drop_tone":
        idx = rng.choice(tone_positions)
        grp, _ = _CHAR_TO_GROUP[chars[idx]]
        chars[idx] = grp[0]
        return "".join(chars), "drop_tone"
    if mode == "swap_tone":
        idx = rng.choice(tone_positions or all_vowel_positions)
        grp, tone_idx = _CHAR_TO_GROUP[chars[idx]]
        new_tone = _TONE_SWAP_MAP[tone_idx]
        chars[idx] = grp[new_tone]
        return "".join(chars), "swap_tone"

    # strip_hat_d
    hat_indices = [i for i, ch in enumerate(chars) if ch in _HAT_STRIP_MAP]
    idx = rng.choice(hat_indices)
    chars[idx] = chars[idx].translate(_HAT_STRIP_MAP)
    return "".join(chars), "strip_hat_d"


def _match_case(template_word: str, target: str) -> str:
    if template_word.isupper() and len(template_word) > 1:
        return target.upper()
    if template_word[:1].isupper() and target:
        return target[0].upper() + target[1:]
    return target


def _corrupt_level_b_phonetic(word: str, rng: random.Random) -> tuple[str, str]:
    """Phonetic shorthand fallback when a paragraph has few dictionary teencode hits."""
    lower = word.lower()
    replacements = [
        ("qu", "w"),
        ("ph", "f"),
        ("gi", "j"),
        ("nh", "nk"),
        ("kh", "k"),
        ("ng", "g"),
        ("c", "k"),
        ("d", "z"),
    ]
    for src, dst in replacements:
        if lower.startswith(src) and len(lower) > len(src) + 1:
            corrupted = dst + lower[len(src) :]
            return _match_case(word, corrupted), "teencode_phonetic"
    if len(word) >= 4:
        # Drop tone + shorten trailing vowel
        chars = list(word)
        for i, ch in enumerate(chars):
            if ch in _CHAR_TO_GROUP:
                chars[i] = _CHAR_TO_GROUP[ch][0][0]
        candidate = "".join(chars)
        if candidate != word:
            return candidate, "teencode_drop_tone"
    return word, "none"


def _corrupt_level_c_word(word: str, rng: random.Random) -> tuple[str, str]:
    """Level C: keyboard typo (adjacent key, swap, drop, double, or stray Telex key)."""
    if len(word) < 2:
        return word, "none"

    ascii_base = unicodedata.normalize("NFD", word)
    # Identify indices whose base letter is ASCII a-z
    modes = ["transpose", "drop_char", "double_char", "telex_stray"]
    adj_candidates = [
        i for i, ch in enumerate(word) if ch.lower() in _QWERTY_ADJACENT
    ]
    if adj_candidates:
        modes.append("adjacent_key")

    rng.shuffle(modes)
    for mode in modes:
        if mode == "adjacent_key":
            idx = rng.choice(adj_candidates)
            orig_ch = word[idx]
            sub = rng.choice(_QWERTY_ADJACENT[orig_ch.lower()])
            sub = sub.upper() if orig_ch.isupper() else sub
            res = word[:idx] + sub + word[idx + 1 :]
        elif mode == "transpose" and len(word) >= 3:
            idx = rng.randint(0, len(word) - 2)
            if word[idx] == word[idx + 1]:
                continue
            res = word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
        elif mode == "drop_char" and len(word) >= 3:
            idx = rng.randint(1, len(word) - 1)
            res = word[:idx] + word[idx + 1 :]
        elif mode == "double_char":
            idx = rng.randint(0, len(word) - 1)
            res = word[: idx + 1] + word[idx] + word[idx + 1 :]
        else:
            key = rng.choice(_TELEX_KEYS)
            pos = rng.randint(1, len(word))
            res = word[:pos] + key + word[pos:]

        res = normalize_nfc(res)
        if res != word and ascii_base:
            return res, mode
    return word, "none"


def inject_spelling_noise(
    clean_text: str,
    level: str,
    seed: int = 42,
    n_errors: int | None = None,
) -> tuple[str, list[NoiseSlot]]:
    """Inject spelling noise of level ``A``, ``B``, or ``C`` into ``clean_text``.

    Returns ``(noisy_text, noise_slots)`` with exact character spans.
    """
    level_up = level.upper()
    if level_up not in {"A", "B", "C"}:
        raise ValueError(f"Unsupported spelling noise level: {level!r}")

    text_nfc = normalize_nfc(clean_text)
    rng = random.Random(seed)
    words = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(text_nfc)]
    if not words:
        return text_nfc, []

    target_count = n_errors if n_errors is not None else max(1, min(4, len(words) // 12 or 1))
    planned: list[tuple[int, int, str, str, str, str]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    if level_up == "B":
        # Check multi-word phrase shortcuts first
        lower_text = text_nfc.lower()
        phrase_candidates: list[tuple[int, int, str, str]] = []
        for phrase, abbr in _TEENCODE_PHRASES:
            for m in re.finditer(rf"\b{re.escape(phrase)}\b", lower_text):
                s, e = m.span()
                orig_slice = text_nfc[s:e]
                rep = _match_case(orig_slice, abbr)
                phrase_candidates.append((s, e, rep, "teencode_phrase"))
        rng.shuffle(phrase_candidates)
        for s, e, rep, tmpl in phrase_candidates:
            if len(planned) >= target_count:
                break
            if not _overlaps(s, e):
                planned.append((s, e, rep, "spell", "B", tmpl))
                occupied.append((s, e))

        # Single-word teencode dictionary hits
        dict_hits = [
            (w, s, e) for w, s, e in words if w.lower() in _TEENCODE_SINGLE and not _overlaps(s, e)
        ]
        rng.shuffle(dict_hits)
        for w, s, e in dict_hits:
            if len(planned) >= target_count:
                break
            rep = _match_case(w, rng.choice(_TEENCODE_SINGLE[w.lower()]))
            if rep != w:
                planned.append((s, e, rep, "spell", "B", "teencode_dict"))
                occupied.append((s, e))

        # Phonetic fallback if dictionary hits didn't reach >= 1 edit
        if len(planned) < target_count:
            candidates = [
                (w, s, e)
                for w, s, e in words
                if len(w) >= 3 and not w.isupper() and not _overlaps(s, e)
            ]
            rng.shuffle(candidates)
            for w, s, e in candidates:
                if len(planned) >= target_count:
                    break
                rep, tmpl = _corrupt_level_b_phonetic(w, rng)
                if rep != w:
                    planned.append((s, e, rep, "spell", "B", tmpl))
                    occupied.append((s, e))
    else:
        candidates = [(w, s, e) for w, s, e in words if len(w) >= 2 and not w.isupper()]
        rng.shuffle(candidates)
        for w, s, e in candidates:
            if len(planned) >= target_count:
                break
            if level_up == "A":
                rep, tmpl = _corrupt_level_a_word(w, rng)
            else:
                rep, tmpl = _corrupt_level_c_word(w, rng)
            if rep != w:
                planned.append((s, e, rep, "spell", level_up, tmpl))

    return apply_span_replacements(text_nfc, planned)


def build_wiki_spelling_dataset(
    articles: Sequence[CleanArticleParagraph],
    split: str,
    levels: Sequence[str] = ("clean", "A", "B", "C"),
    seed: int = 42,
    splitter_fn: Callable[[str], list[list[int]]] = split_sentences_with_spans,
) -> list[ViParagraphRecord]:
    """Generate aligned clean and Level A/B/C spelling-noise ``ParagraphRecord`` objects."""
    records: list[ViParagraphRecord] = []
    for idx, item in enumerate(articles):
        for lvl in levels:
            if lvl == "clean":
                records.append(
                    build_paragraph_record(
                        para_id=f"{item.article_id}_{split}_{idx:04d}_clean",
                        text=item.text,
                        split=split,
                        origin="wiki_clean",
                        noise_slots=[],
                        lang="vi",
                        splitter_fn=splitter_fn,
                    )
                )
            else:
                noisy_text, slots = inject_spelling_noise(
                    item.text,
                    level=lvl,
                    seed=seed + idx * 13 + ord(lvl.upper()),
                )
                if not slots:
                    continue
                records.append(
                    build_paragraph_record(
                        para_id=f"{item.article_id}_{split}_{idx:04d}_spell_{lvl.upper()}",
                        text=noisy_text,
                        split=split,
                        origin=f"wiki_spell_{lvl.upper()}",
                        noise_slots=slots,
                        lang="vi",
                        splitter_fn=splitter_fn,
                    )
                )
    return records


def export_wiki_spelling_jsonl(
    articles: Sequence[CleanArticleParagraph],
    output_dir: str | Path,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Split articles by ``article_id`` and export clean + spelling A/B/C JSONL files."""
    split_articles = split_by_article(articles, ratios=ratios, seed=seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name, subset in split_articles.items():
        recs = build_wiki_spelling_dataset(subset, split=split_name, seed=seed)
        path = out / f"wiki_spelling_{split_name}.jsonl"
        write_paragraphs_jsonl(recs, path)
        paths[split_name] = path
    return paths


__all__ = [
    "CleanArticleParagraph",
    "fetch_wikipedia_paragraphs",
    "load_clean_paragraphs_from_file",
    "split_by_article",
    "inject_spelling_noise",
    "build_wiki_spelling_dataset",
    "export_wiki_spelling_jsonl",
]
