import json
from pathlib import Path
import pytest
from common.schema import ParagraphRecord
from scripts.run_experiment import run_a
from vi.data import build_paragraph_record
from vi.evaluation.zero_shot_probe import evaluate_probe, load_probe
from vi.evaluation.gain_precheck import build_pairs, measure_jitter, ranking_auc

ROOT = Path(__file__).resolve().parents[1]


def test_probe_fixed_templates_and_metric_denominators():
    rows = load_probe(ROOT / "data/vi/fixtures/grammar_probe_20.jsonl")
    result = evaluate_probe(rows, lambda text: text)
    assert result["overall"] == {"n": 20, "unchanged": 20, "unchanged_rate": 1,
                                  "exact_gold": 0, "exact_gold_rate": 0}
    mapping = {row["source"]: row["gold"] for row in rows}
    assert evaluate_probe(rows, mapping.__getitem__)["overall"]["exact_gold"] == 20


def test_jitter_rejects_final_duplicates_and_small_corpus():
    clean = "Công việc nghiên cứu cần sự chính xác. Mọi người đều quan tâm đến giáo dục."
    records = [build_paragraph_record("p1", clean, "final", "wiki_clean")]
    with pytest.raises(ValueError, match="found 0"):
        build_pairs(records, n=1)
    records += [build_paragraph_record("p2", clean, "tune", "wiki_clean")]
    pairs = build_pairs(records, n=1)
    assert pairs == build_pairs(records, n=1)
    assert pairs[0]["clean"] != pairs[0]["noisy"]
    assert pairs[0]["split"] == "tune"
    with pytest.raises(ValueError):
        build_pairs(records * 300, n=500)


def test_jitter_measures_pair_and_neighbor_drift():
    class Encoder:
        def encode(self, texts):
            vectors = {"clean": [1, 0], "noisy": [0, 1], "neighbor": [1, 0]}
            return [vectors[t] for t in texts]
        def diagnostics(self):
            return {"test_only": True}
    result = measure_jitter([{"clean": "clean", "noisy": "noisy", "neighbor": "neighbor", "level": "A"}], Encoder())
    assert result["overall"]["embedding_distance"]["mean"] == 1
    assert result["overall"]["absolute_neighbor_drift"]["p95"] == 1
    assert result["lambda"] == 0
    assert ranking_auc([1, 2], [0, 1]) == .875


def test_run_a_and_reject_stale_offsets(tmp_path):
    result = run_a(ROOT / "data/vi/benchmarks/sample_paragraphs.jsonl", tmp_path / "run")
    assert result["paragraphs"] == 16
    assert result["identity_passed"] == 16
    rows = [json.loads(x) for x in (ROOT / "data/vi/benchmarks/sample_paragraphs.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["sent_spans"][0][1] -= 1
    bad = tmp_path / "stale.jsonl"
    bad.write_text(json.dumps(rows[0]), encoding="utf-8")
    with pytest.raises(ValueError):
        run_a(bad, tmp_path / "bad_run")


def test_train_not_allowed_in_exchange():
    rec = build_paragraph_record("train1", "Một câu.", "train", "wiki_clean")
    assert rec.split == "train"
    with pytest.raises(ValueError, match="tune.*final"):
        ParagraphRecord.model_validate_json(rec.model_dump_json())


def test_demo_has_six_sentences_and_all_spelling_levels():
    from vi.data import read_paragraphs_jsonl
    records = read_paragraphs_jsonl(ROOT / "data/vi/fixtures/demo_paragraphs.jsonl")
    assert len(records) == 2
    assert all(len(r.sent_spans) == 6 for r in records)
    assert {slot.level for slot in records[0].noise_slots} == {"A", "B", "C"}


def test_streaming_overlap_matches_known_reference(tmp_path):
    from scripts.vi.audit_week1_overlap import audit
    record = build_paragraph_record("p", "Hệ thống giao thông công cộng phát triển rất nhanh. Một câu khác.", "tune", "wiki_clean")
    path = tmp_path / "reference.jsonl"
    path.write_text(json.dumps({"input": "Hệ thống giao thông công cộng phát triển rất nhanh."}), encoding="utf-8")
    result = audit([record], [(path, ["input"])])
    assert result["flagged_ids"] == ["p"]
    assert result["exact_match_paragraphs"] == 1


def test_frozen_gzip_snapshot_and_rebuild(tmp_path):
    from argparse import Namespace
    from scripts.build_paragraphs import build
    from scripts.vi.verify_week1_data import verify
    from vi.data.wiki_noise import load_clean_paragraphs_from_file
    snapshot = ROOT / "data/vi/snapshots/wiki_week1.jsonl.gz"
    articles = load_clean_paragraphs_from_file(snapshot)
    assert len(articles) == 1800
    # Three source articles suffice to test all splits without rebuilding the full corpus in CI.
    selected = []
    ids = set()
    for article in articles:
        if article.article_id not in ids:
            ids.add(article.article_id)
            selected.append(article)
        if len(selected) == 3:
            break
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(vars(a), ensure_ascii=False) + "\n" for a in selected), encoding="utf-8")
    args = Namespace(output=str(tmp_path / "built"), wiki_input=str(source), fetch_wiki=False,
                     seed=42, vsec=None, vilexnorm=None)
    build(args)
    result = verify(args.output)
    assert result["article_disjoint"] and result["hashes_valid"]
    with pytest.raises(FileExistsError):
        build(args)
