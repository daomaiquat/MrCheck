import re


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