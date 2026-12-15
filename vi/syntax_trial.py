"""Optional dependency-based candidate generation for the v4 trial."""
from vi.evaluation.grammar_edits import rejection_reasons


def propose(text, words):
    if any(ch in text for ch in '“”"?!:;\n'):
        return None
    # Map words back to source offsets conservatively, retaining original spacing.
    spans = []
    cursor = 0
    for word in words:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        token = word["text"]
        if not text.startswith(token, cursor):
            return None
        spans.append((cursor, cursor + len(token)))
        cursor += len(token)
    if text[cursor:].strip() or not words:
        return None
    tokens = [w["text"].casefold() for w in words]
    roots = [w for w in words if w["head"] == 0 and w["upos"] == "VERB"]
    if len(roots) != 1:
        return None
    root = roots[0]["id"]
    def linked(i, rel):
        return words[i]["head"] == root and words[i]["deprel"] == rel
    choices = []
    for i,w in enumerate(words):
        rule = None
        if (tokens[0] == "chính" and tokens[i:i+3] == ["là","cũng","có thể"]
                and linked(i,"cop") and linked(i+1,"advmod") and linked(i+2,"aux")
                and any(linked(j,"nsubj") for j in range(i)) and "," not in tokens):
            rule = "extra_copula"
        if (tokens[0] in {"dù","tuy","mặc dù","mặc dầu"}
                and words[0]["upos"] == "SCONJ" and tokens.count(",") == 1
                and i > 1 and tokens[i-1:i+1] == [",","nên"]
                and w["upos"] == "SCONJ" and linked(i,"mark")
                and any(tokens[j]=="vẫn" and linked(j,"advmod") and
                        any(linked(k,"nsubj") for k in range(i+1,j))
                        for j in range(i+2,root-1))):
            rule = "contrast"
        if rule:
            start,end = spans[i]
            choices.append((rule,text[:start]+text[end:].lstrip()))
    return choices[0] if len(choices)==1 else None


def load_parser():
    import stanza
    return stanza.Pipeline(lang="vi", processors="tokenize,pos,lemma,depparse",
                           lemma_use_identity=True, use_gpu=False, download_method=None)


def refine(text, extra, parser, ratio):
    # Replace overlapping v3 heuristics only. Abstain on ambiguous parsing.
    if extra and extra[0] not in ("focus", "contrast"):
        return extra
    folded = text.casefold()
    if not ((folded.startswith("chính ") and "là cũng có thể" in folded)
            or (folded.startswith(("tuy ", "dù ", "mặc dù ", "mặc dầu "))
                and "nên" in folded and "vẫn" in folded)):
        return None
    doc = parser(text)
    if len(doc.sentences) != 1:
        return None
    words = [dict(id=w.id, text=w.text, head=w.head, upos=w.upos, deprel=w.deprel)
             for w in doc.sentences[0].words]
    result = propose(text, words)
    # A split initial conjunction can defeat propose(). Retain an existing
    # contrast repair if the main clause independently supports it.
    if not result and extra and extra[0] == "contrast":
        for i, word in enumerate(words[:-1]):
            if (word["text"] != "nên" or word["upos"] != "SCONJ"
                    or word["deprel"] != "mark" or not i or words[i-1]["text"] != ","
                    or words[i+1]["upos"] not in {"DET", "NOUN", "PROPN", "PRON", "NUM"}):
                continue
            head = word["head"]
            if any(w["id"] == head and w["head"] == 0 for w in words):
                subjects = [w["id"] for w in words[i+1:] if w["head"] == head
                            and w["deprel"] in ("nsubj", "nsubj:pass")]
                if any(w["text"] == "vẫn" and w["head"] == head
                       and any(s < w["id"] < head for s in subjects) for w in words):
                    return extra
    if result and not rejection_reasons(text, result[1], ratio):
        return "syntax_" + result[0], result[1]
    return None
