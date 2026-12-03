"""Regex sentence boundaries with Python character offsets; no normalization."""
import re
import unicodedata

_ABBREVIATIONS = frozenset(
    {
        "tp",
        "q",
        "p",
        "h",
        "t",
        "tx",
        "tt",
        "pgs",
        "gs",
        "ts",
        "ths",
        "bs",
        "ks",
        "cn",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "vs",
        "vd",
        "tr",
        "trc",
        "v",
        "vv",
        "v.v",
        "tp.hcm",
    }
)

_BLOCK_RE = re.compile(r"[^\r\n]+")
_PUNCT_RE = re.compile(r"(\.{3}|…|[.!?])([\"'”’\)\]]*)")
_CLOSING_ONLY = frozenset('"\'”’)]')
_TOKEN_SPAN_RE = re.compile(r"\S+")


def normalize_nfc(text: str) -> str:
    """Normalize text to Unicode NFC once at ingestion."""
    return unicodedata.normalize("NFC", text)


def _prev_token_before(block: str, idx: int) -> str:
    j = idx
    while j > 0 and (block[j - 1].isalnum() or block[j - 1] in "._"):
        j -= 1
    return block[j:idx]


def _next_nonspace_char(block: str, idx: int) -> str | None:
    n = len(block)
    while idx < n and block[idx].isspace():
        idx += 1
    return block[idx] if idx < n else None


def split_sentences_with_spans(text: str) -> list[list[int]]:
    """Split ``text`` into sentence character spans ``[start, end]`` using regex.

    Returns Python character offsets (not byte offsets) without ``str.find``.
    Handles ellipses, abbreviations (``TP.HCM``, ``PGS.TS.``), decimal/thousand
    numbers (``1.000``, ``3.14``), quotation marks, internal newlines, and
    trailing sentences without ending punctuation.
    """
    if not text or not text.strip():
        return []

    spans: list[list[int]] = []
    for b_start, b_end in [(0, len(text))]:
        block = text[b_start:b_end]
        b_len = len(block)
        cur_start = 0

        for m in _PUNCT_RE.finditer(block):
            punct = m.group(1)
            closing = m.group(2)
            p_start = m.start()
            p_end = m.end()

            # Must be at end of line/block or followed by whitespace (not TP.HCM, 1.000, 3.14)
            if p_end < b_len and not block[p_end].isspace():
                continue

            # Check ellipsis continuation (e.g. "Tôi đang nghĩ... rồi lại thôi.")
            next_ch = _next_nonspace_char(block, p_end)
            if punct in ("...", "…"):
                if next_ch is not None and next_ch.islower():
                    continue

            # Check closing quote followed by lowercase continuation: e.g. '"Đi đi." anh nói.'
            if closing and next_ch is not None and next_ch.islower():
                continue

            # Check abbreviations before single period (e.g. "TP. HCM", "PGS. TS.", "v.v.")
            if punct == ".":
                prev_tok = _prev_token_before(block, p_start).lower().strip(".")
                terminal_abbreviation = (prev_tok in {"tp.hcm", "v.v"}
                                         and (next_ch is None or next_ch.isupper()))
                if prev_tok in _ABBREVIATIONS and not terminal_abbreviation:
                    continue
                # Single uppercase initial followed by space + uppercase (e.g. "N. V. An")
                if len(prev_tok) == 1 and block[p_start - 1 : p_start].isupper():
                    if next_ch is not None and next_ch.isupper():
                        continue

            # Valid sentence boundary
            s = cur_start
            e = p_end
            while s < e and block[s].isspace():
                s += 1
            while e > s and block[e - 1].isspace():
                e -= 1
            if s < e:
                spans.append([b_start + s, b_start + e])
            cur_start = p_end

        # Trailing segment without terminal punctuation
        s = cur_start
        e = b_len
        while s < e and block[s].isspace():
            s += 1
        while e > s and block[e - 1].isspace():
            e -= 1
        if s < e:
            spans.append([b_start + s, b_start + e])

    return spans


ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
    "st", "vs", "etc", "e.g", "i.e", "inc", "ltd",
    "co", "no", "fig", "approx", "dept", "est",
}

CLOSING_CHARS = "\"'”’)]}"


def _is_abbreviation(text: str, period_pos: int) -> bool:
    prefix = text[:period_pos]

    match = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)$", prefix)
    if not match:
        return False

    token = match.group(1).lower().rstrip(".")

    if token in ABBREVIATIONS:
        return True

    # Initials, e.g. "J. Smith"
    if len(token) == 1 and token.isalpha():
        return True

    # Acronyms with periods, e.g. "U.S." or "U.K."
    if re.fullmatch(r"(?:[a-z]\.)+[a-z]?", match.group(1).lower()):
        next_pos = period_pos + 1

        while next_pos < len(text) and text[next_pos].isspace():
            next_pos += 1

        if next_pos < len(text) and text[next_pos].isupper():
            return False

        return True

    return False



def split_sentences(text: str) -> list[tuple[int, int]]:
    spans = []
    sentence_start = 0
    i = 0
    length = len(text)

    while i < length:
        char = text[i]

        if char not in ".!?":
            i += 1
            continue

        if (
            char == "."
            and i > 0
            and i + 1 < length
            and text[i - 1].isdigit()
            and text[i + 1].isdigit()
        ):
            i += 1
            continue

        if char == "." and _is_abbreviation(text, i):
            i += 1
            continue

        end = i + 1

        while end < length and text[end] in ".!?":
            end += 1

        # Treat spaced repeated punctuation as one punctuation group.
        while end < length:
            next_pos = end
            while next_pos < length and text[next_pos].isspace():
                next_pos += 1

            if next_pos < length and text[next_pos] in ".!?:":
                end = next_pos + 1
            else:
                break

        while end < length and text[end] in CLOSING_CHARS:
            end += 1

        # Punctuation inside a quotation does not always end the outer sentence.
        if char in ".!?" and end > 0:
            closing_quote = text[end - 1] in "\"'”’"
            if closing_quote:
                next_pos = end
                while next_pos < length and text[next_pos].isspace():
                    next_pos += 1

                if (
                    next_pos < length
                    and text[next_pos].islower()
                ):
                    i = end
                    continue

        # Ellipsis followed by lowercase text is usually non-terminal.
        punctuation = text[i:end]
        next_pos = end
        while next_pos < length and text[next_pos].isspace():
            next_pos += 1

        if (
            punctuation.startswith("...")
            and next_pos < length
            and text[next_pos].islower()
        ):
            i = end
            continue

        if text[sentence_start:end].strip():
            spans.append((sentence_start, end))

        sentence_start = next_pos
        i = next_pos

    if sentence_start < length and text[sentence_start:].strip():
        spans.append((sentence_start, length))

    return spans
