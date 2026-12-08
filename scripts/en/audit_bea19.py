"""Read-only audit of the local BEA-2019 W&I+LOCNESS release.

Run from the repository root with python -m scripts.en.audit_bea19.
Writes to runs/en/bea19_audit/. Uses the Python standard library.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import platform
import random
import re
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "en" / "raw" / "wi+locness"
OUT = ROOT / "runs" / "en" / "bea19_audit"
SEED = 2019
RNG = random.Random(SEED)
OUT.joinpath("stats").mkdir(parents=True, exist_ok=True)
OUT.joinpath("samples").mkdir(parents=True, exist_ok=True)


def write_csv(name, rows, fields):
    with (OUT / "stats" / name).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample(items, n):
    return RNG.sample(items, min(n, len(items)))


result = {"python": platform.python_version(), "seed": SEED, "files": {}, "json": {}, "m2": {}, "leakage": {}}
for path in sorted(DATA.rglob("*")):
    if not path.is_file():
        continue
    rel = path.relative_to(DATA).as_posix()
    raw = path.read_bytes()
    try:
        decoded = raw.decode("utf-8")
        utf_errors = 0
    except UnicodeDecodeError:
        decoded = raw.decode("utf-8", errors="replace")
        utf_errors = decoded.count("\ufffd")
    controls = [(i, ord(c)) for i, c in enumerate(decoded) if ord(c) < 32 and c not in "\n\r\t"]
    result["files"][rel] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                            "lines": len(decoded.splitlines()), "utf8_errors": utf_errors,
                            "controls": controls[:10], "control_count": len(controls)}

all_ids = collections.defaultdict(list)
essay_rows = []
essay_sets = {}
user_sets = {}
json_errors = []
offset_examples = []
for path in sorted((DATA / "json").glob("*.json")):
    key = path.stem
    ids, users, essays = set(), set(), []
    stats = collections.Counter()
    cefr = collections.Counter()
    ann_count = collections.Counter()
    lengths, words = [], []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            json_errors.append([key, lineno, "parse", str(exc)])
            continue
        required = {"id", "text", "cefr", "edits"}
        missing = required - rec.keys()
        if key[0] != "N" and "userid" not in rec:
            stats["missing_userid"] += 1
            if len(json_errors) < 100:
                json_errors.append([key, lineno, "missing_userid"])
        if missing:
            json_errors.append([key, lineno, "missing_required", sorted(missing)])
            continue
        rid = str(rec["id"])
        if rid in ids:
            stats["duplicate_id_in_file"] += 1
        ids.add(rid)
        all_ids[rid].append([key, lineno])
        if "userid" in rec:
            users.add(str(rec["userid"]))
        cefr[str(rec["cefr"])] += 1
        stats["cefr_prefix_mismatch"] += not str(rec["cefr"]).startswith(key[0])
        text = rec["text"]
        lengths.append(len(text))
        words.append(len(text.split()))
        if not isinstance(rec["edits"], list):
            json_errors.append([key, lineno, "edits_not_list"])
            continue
        ann_count[len(rec["edits"])] += 1
        for ann in rec["edits"]:
            if not isinstance(ann, list) or len(ann) != 2 or not isinstance(ann[1], list):
                json_errors.append([key, lineno, "annotator_format", str(ann)[:100]])
                continue
            spans = []
            for edit in ann[1]:
                if not isinstance(edit, list) or len(edit) not in (3, 4):
                    json_errors.append([key, lineno, "edit_format", str(edit)[:100]])
                    continue
                a, b, correction = edit[:3]
                if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a <= b <= len(text):
                    json_errors.append([key, lineno, "offset", str(edit)[:100]])
                    continue
                spans.append((a, b))
                stats["edits"] += 1
                stats["correction_none"] += correction is None
                stats["correction_empty"] += correction == ""
                stats["correction_same"] += correction == text[a:b]
                if len(offset_examples) < 25:
                    offset_examples.append([key, lineno, a, b, text[a:b], correction])
            spans.sort()
            stats["overlapping_adjacent_pairs"] += sum(b > c for (_, b), (c, _) in zip(spans, spans[1:]))
        essays.append(rec)
    essay_sets[key] = essays
    user_sets[key] = users
    result["json"][key] = dict(stats, essays=len(essays), chars_mean=statistics.mean(lengths),
                               chars_median=statistics.median(lengths), chars_max=max(lengths),
                               whitespace_tokens_mean=statistics.mean(words),
                               whitespace_tokens_median=statistics.median(words),
                               whitespace_tokens_max=max(words),
                               annotators=dict(ann_count), cefr=dict(cefr), users=len(users))
    essay_rows.append({"split": key, "essays": len(essays), "mean_chars": round(statistics.mean(lengths), 2),
                       "median_chars": statistics.median(lengths), "max_chars": max(lengths),
                       "mean_whitespace_tokens": round(statistics.mean(words), 2),
                       "median_whitespace_tokens": statistics.median(words), "max_whitespace_tokens": max(words)})
write_csv("essays.csv", essay_rows, list(essay_rows[0]))
result["json_errors"] = json_errors[:100]
result["json_error_count"] = len(json_errors)
result["duplicate_ids_across_files"] = {k: v for k, v in all_ids.items() if len(v) > 1}
result["offset_examples"] = offset_examples


def m2_blocks(path):
    block = []
    startline = 1
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line:
            if not block:
                startline = lineno
            block.append(line)
        elif block:
            yield startline, block
            block = []
    if block:
        yield startline, block


m2_sources = {}
tag_counts = {}
train_source_annotations = collections.defaultdict(set)
sample_pool = collections.defaultdict(list)
sentence_extremes = []
sentence_rows, type_rows, long_edits, m2_errors = [], [], [], []
for path in sorted((DATA / "m2").glob("*.m2")):
    key = path.name.split(".gold")[0]
    counts = collections.Counter()
    labels = collections.Counter()
    source_list = []
    lens = []
    edit_sizes = collections.Counter()
    tags = collections.Counter()
    unrepresentable = 0
    unk_same_examples = []
    for lineno, block in m2_blocks(path):
        if not block[0].startswith("S "):
            m2_errors.append([key, lineno, "missing_S", block[0][:100]])
            continue
        src = block[0][2:]
        toks = src.split()
        source_list.append(src)
        lens.append(len(toks))
        counts["sentences"] += 1
        ann0 = []
        for off, line in enumerate(block[1:], 1):
            if not line.startswith("A ") or len(line.split("|||")) != 6:
                m2_errors.append([key, lineno + off, "A_format", line[:100]])
                continue
            fields = line[2:].split("|||")
            try:
                a, b = map(int, fields[0].split())
            except ValueError:
                m2_errors.append([key, lineno + off, "span_format", line[:100]])
                continue
            label, correction, _required, _none, annotator = fields[1:]
            if _required != "REQUIRED" or _none != "-NONE-":
                m2_errors.append([key, lineno + off, "metadata_fields", line[:100]])
            if label != "noop" and not 0 <= a <= b <= len(toks):
                m2_errors.append([key, lineno + off, "span_range", line[:100]])
            if label == "noop" and (a, b) != (-1, -1):
                m2_errors.append([key, lineno + off, "noop_span", line[:100]])
            counts["annotations"] += 1
            labels[label] += 1
            if label in ("noop", "UNK", "Um"):
                counts[label] += 1
            else:
                counts["real_edits"] += 1
            if label == "UNK" and correction == " ".join(toks[a:b]):
                counts["unk_same"] += 1
                if len(unk_same_examples) < 5:
                    unk_same_examples.append([lineno + off, src, line])
            if annotator == "0":
                ann0.append((a, b, label, correction, lineno + off))
            if key in ("A.train", "B.train", "C.train", "A.dev", "B.dev", "C.dev", "N.dev"):
                sample_pool[label].append([key, lineno + off, src, a, b, label, correction])
            if label not in ("noop", "UNK", "Um"):
                edit_sizes[(b-a, len(correction.split()))] += 1
                cor_tokens = correction.split()
                if a == b and len(cor_tokens) == 1:
                    tag = "APPEND_" + cor_tokens[0]
                elif b-a == 1 and not cor_tokens:
                    tag = "DELETE"
                elif b-a == 1 and len(cor_tokens) == 1:
                    tag = "REPLACE_" + cor_tokens[0]
                else:
                    tag = None
                if tag is None:
                    unrepresentable += 1
                else:
                    tags[tag] += 1
                row = [key, lineno + off, src, a, b, label, correction]
                if max(b-a, len(correction.split())) > 10 and len(long_edits) < 1000:
                    long_edits.append(row)
        if any(x[2] not in ("noop", "UNK", "Um") for x in ann0):
            counts["sentences_with_real_edit_ann0"] += 1
        if any(x[2] == "noop" for x in ann0):
            counts["sentences_with_noop_ann0"] += 1
        real = sorted([x for x in ann0 if x[2] not in ("noop", "UNK", "Um")], reverse=True)
        if key in ("A.train", "B.train", "C.train", "A.dev", "B.dev", "C.dev", "N.dev"):
            sentence_extremes.append((key, lineno, src, len(toks), len(real)))
        if key == "ABC.train":
            train_source_annotations[src.strip().lower()].add(tuple((a, b, label, cor) for a, b, label, cor, _ln in real))
        for prev, cur in zip(real, real[1:]):
            if cur[1] > prev[0]:
                counts["overlapping_adjacent_ann0_edits"] += 1
        corrected = toks[:]
        for a, b, _label, correction, _ln in real:
            corrected[a:b] = correction.split()
        if not corrected:
            counts["empty_corrected_ann0"] += 1
    m2_sources[key] = source_list
    tag_counts[key] = tags
    result["m2"][key] = dict(counts, tokens=sum(lens), mean_sentence_tokens=round(statistics.mean(lens), 2),
                              median_sentence_tokens=statistics.median(lens), max_sentence_tokens=max(lens),
                              distinct_labels=len(labels), labels=dict(labels),
                              single_tag_representable=sum(tags.values()),
                              not_single_tag_representable=unrepresentable,
                              edit_span_lengths={f"{a}:{b}": n for (a, b), n in edit_sizes.items()},
                              unk_same_examples=unk_same_examples)
    sentence_rows.append({"split": key, "sentences": len(lens), "tokens": sum(lens),
                          "mean_tokens": round(statistics.mean(lens), 2),
                          "median_tokens": statistics.median(lens), "max_tokens": max(lens),
                          "real_edits": counts["real_edits"],
                          "edits_per_100_tokens": round(100*counts["real_edits"]/sum(lens), 2),
                          "edited_sentences_ann0": counts["sentences_with_real_edit_ann0"]})
    for label, n in labels.items():
        type_rows.append({"split": key, "label": label, "category": label.split(":", 1)[-1],
                          "count": n, "percent_of_annotations": round(100*n/counts["annotations"], 4)})
write_csv("sentences.csv", sentence_rows, list(sentence_rows[0]))
write_csv("error_types.csv", type_rows, list(type_rows[0]))
result["m2_errors"] = m2_errors[:100]
result["m2_error_count"] = len(m2_errors)
result["long_edit_count_capped"] = len(long_edits)

train = m2_sources["ABC.train"]
dev = m2_sources["ABCN.dev"]
test = (DATA / "test" / "ABCN.test.bea19.orig").read_text(encoding="utf-8").splitlines()
norm = lambda s: s.strip().lower()
tr, dv, te = (collections.Counter(map(norm, x)) for x in (train, dev, test))
overlap = sorted(tr.keys() & dv.keys())
internal = {s: n for s, n in tr.items() if n > 1}
result["leakage"] = {
    "train_dev_unique_source_overlap": len(overlap),
    "train_dev_overlap_examples": overlap[:20],
    "train_internal_duplicate_groups": len(internal),
    "train_internal_duplicate_extra_occurrences": sum(n-1 for n in internal.values()),
    "train_duplicate_groups_different_edit_sets": sum(len(train_source_annotations[s]) > 1 for s in internal),
    "train_internal_duplicate_examples": sorted(internal.items(), key=lambda x: -x[1])[:20],
    "test_sentences": len(test), "test_train_unique_source_overlap": len(te.keys() & tr.keys()),
    "test_dev_unique_source_overlap": len(te.keys() & dv.keys()),
    "test_train_examples": sorted(te.keys() & tr.keys())[:10],
    "test_dev_examples": sorted(te.keys() & dv.keys())[:10],
    "train_dev_user_overlap": len(set.union(*(user_sets[x] for x in ("A.train", "B.train", "C.train"))) &
                                  set.union(*(user_sets[x] for x in ("A.dev", "B.dev", "C.dev")))),
}

ranked_tags = [tag for tag, _ in tag_counts["ABC.train"].most_common()]
result["tag_coverage"] = {}
for k in (1000, 5000, 10000):
    vocab = set(ranked_tags[:k])
    result["tag_coverage"][str(k)] = {}
    for split in ("ABC.train", "ABCN.dev"):
        edits = result["m2"][split]["real_edits"]
        covered = sum(n for tag, n in tag_counts[split].items() if tag in vocab)
        result["tag_coverage"][str(k)][split] = {"covered": covered, "edits": edits,
                                                    "percent": round(100*covered/edits, 2),
                                                    "vocab_actual": len(vocab)}

top = collections.Counter()
for key in ("A.train", "B.train", "C.train"):
    top.update(result["m2"][key]["labels"])
for label, _ in [(label, n) for label, n in top.most_common() if label not in ("noop", "UNK", "Um")][:10]:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", label)
    rows = sample(sample_pool[label], 20)
    lines = [f"# {label}", "", f"Seed: {SEED}; mẫu từ các file riêng lẻ train/dev.", ""]
    for key, ln, src, a, b, typ, cor in rows:
        toks = src.split()
        after = " ".join(toks[:a] + cor.split() + toks[b:])
        lines += [f"## {key}:{ln}", "", f"- Gốc: {src}", f"- Span: [{a}, {b}); gốc span: {' '.join(toks[a:b])}",
                  f"- Nhãn: {typ}; sửa: {cor}", f"- Sau edit này: {after}", ""]
    (OUT / "samples" / f"{safe}.md").write_text("\n".join(lines), encoding="utf-8")

(OUT / "samples" / "long_edits.md").write_text("# 20 edit dài trên 10 token\n\n" +
    "\n".join(f"- {key}:{ln} `{label}` [{a},{b}) → `{cor}` | {src}" for key, ln, src, a, b, label, cor in sample(long_edits, 20)), encoding="utf-8")
for label in ("noop", "UNK"):
    lines = [f"# 30 mẫu {label}", ""]
    for key, ln, src, a, b, _label, cor in sample(sample_pool[label], 30):
        lines.append(f"- {key}:{ln} [{a},{b}) → `{cor}` | {src}")
    (OUT / "samples" / f"{label}.md").write_text("\n".join(lines), encoding="utf-8")
for filename, index in (("long_sentences.md", 3), ("many_edits.md", 4)):
    lines = [f"# 50 câu theo {filename[:-3]}", ""]
    for key, ln, src, ntok, nedit in sorted(sentence_extremes, key=lambda row: -row[index])[:50]:
        lines.append(f"- {key}:{ln}; {ntok} token; {nedit} edit | {src}")
    (OUT / "samples" / filename).write_text("\n".join(lines), encoding="utf-8")
(OUT / "stats" / "audit_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {OUT / 'stats/audit_results.json'} | JSON errors: {len(json_errors)} | M2 errors: {len(m2_errors)}")
