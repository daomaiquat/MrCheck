"""Reproducible CPU data build; existing locked data is never overwritten."""
import argparse
from collections import Counter
from pathlib import Path
import json
from common.manifest import file_sha256, make_manifest, write_json
from vi.data import build_paragraph_record, write_paragraphs_jsonl
from vi.data.grammar_noise import build_grammar_dataset
from vi.data.wiki_noise import (CleanArticleParagraph, build_wiki_spelling_dataset,
                                fetch_wikipedia_paragraphs, load_clean_paragraphs_from_file,
                                split_by_article)

SEED_TITLES = ["Việt Nam", "Hà Nội", "Thành phố Hồ Chí Minh", "Đà Nẵng", "Huế",
               "Đà Lạt", "Hải Phòng", "Cần Thơ", "Vịnh Hạ Long", "Sông Hồng",
               "Sông Cửu Long", "Lịch sử Việt Nam", "Văn hóa Việt Nam", "Tiếng Việt",
               "Giáo dục Việt Nam", "Kinh tế Việt Nam", "Địa lý Việt Nam", "Sinh học",
               "Vật lý học", "Hóa học", "Toán học", "Máy tính", "Internet", "Trái Đất",
               "Mặt Trời", "Hệ Mặt Trời", "Nước", "Nông nghiệp", "Cà phê", "Lúa"]


def build(args):
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refuse to overwrite data directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    inputs = []
    if args.wiki_input:
        articles = load_clean_paragraphs_from_file(args.wiki_input)
        inputs.append(args.wiki_input)
    elif args.fetch_wiki:
        articles = fetch_wikipedia_paragraphs(seed_titles=SEED_TITLES, n_random_pages=0,
                                              max_paragraphs=2000)
    else:
        raise ValueError("Specify --wiki-input or --fetch-wiki")
    if not articles:
        raise ValueError("No usable Wikipedia paragraphs")
    raw_path = out / "wiki_clean_source.jsonl"
    raw_path.write_text("".join(json.dumps(vars(a), ensure_ascii=False) + "\n" for a in articles), encoding="utf-8", newline="\n")
    split_articles = split_by_article(articles, ratios={"train": .34, "tune": .33, "final": .33}, seed=args.seed)
    counts, files = {}, []
    for split, subset in split_articles.items():
        records = build_wiki_spelling_dataset(subset, split=split, seed=args.seed)
        records += build_grammar_dataset(subset, split=split, seed=args.seed)
        if args.vsec and split != "train":
            from vi.data.vsec_loader import load_vsec_entries
            records += [e.record for e in load_vsec_entries(args.vsec, seed=args.seed) if e.record.split == split]
        if args.vilexnorm and split != "train":
            from vi.data.vilexnorm_loader import load_vilexnorm_entries
            records += [e.record for e in load_vilexnorm_entries(args.vilexnorm) if e.record.split == split]
        path = out / f"paragraphs_{split}.jsonl"
        write_paragraphs_jsonl(records, path)
        files.append(path)
        counts[split] = dict(Counter(r.origin for r in records))
    if args.vsec:
        inputs.append(args.vsec)
    if args.vilexnorm:
        inputs.extend(Path(args.vilexnorm) / f for f in ("dev.csv", "test.csv"))
    inputs.append(raw_path)
    write_json(out / "build_manifest.json", make_manifest(
        run="data_build", seed=args.seed, inputs=inputs,
        config={"source": "local" if args.wiki_input else "MediaWiki live snapshot",
                "wiki_titles": SEED_TITLES if args.fetch_wiki else None,
                "grammar_generator": "local_G1_G5_rules_no_LLM",
                "counts": counts, "target_per_condition_split": 400,
                "below_target": {s: {k: n for k, n in c.items() if k.startswith("wiki_") and n < 400}
                                 for s, c in counts.items()},
                "overlap_audit": "not_run_requires_reference_corpora"}))
    write_json(out / "split_lock.json", {"seed": args.seed, "counts_by_split": counts,
        "grammar_holdout_templates": ["G4", "G5"],
        "wiki_articles_by_split": {s: sorted({a.article_id for a in subset}) for s, subset in split_articles.items()},
        "files_sha256": {p.name: file_sha256(p) for p in [*files, raw_path]}})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--wiki-input")
    group.add_argument("--fetch-wiki", action="store_true")
    parser.add_argument("--vsec")
    parser.add_argument("--vilexnorm")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(build(parser.parse_args()), ensure_ascii=False))


if __name__ == "__main__":
    main()
