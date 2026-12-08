"""Build the six-sentence demo and dense-noise limit fixture, without models."""
from pathlib import Path
from common.manifest import write_json
from vi.data import apply_span_replacements, build_paragraph_record, write_paragraphs_jsonl
from vi.data.wiki_noise import inject_spelling_noise


def main():
    clean = ("TP.HCM có 1.000 học sinh tham gia chương trình từ năm 1970. "
             "Hiện nay, TPHCM tiếp tục mở rộng chương trình giáo dục. "
             "Chúng tôi nghiên cứu ngôn ngữ học tại trường đại học. "
             "Mọi người không thể bỏ qua việc phát triển giáo dục. "
             "Nguyễn Văn An đang làm bài tập trong thư viện. "
             "Anh ấy sẽ công bố kết quả vào ngày mai.")
    edits = []
    for old, new, level, template in [("nghiên cứu", "nghien cuu", "A", "drop_tone"),
                                      ("không", "ko", "B", "teencode"),
                                      ("trong thư", "trnog thư", "C", "transpose")]:
        start = clean.index(old)
        edits.append((start, start + len(old), new, "spell", level, template))
    noisy, slots = apply_span_replacements(clean, edits)
    dense, dense_slots = inject_spelling_noise(clean, level="C", n_errors=30, seed=42)
    records = [build_paragraph_record("demo_vi_six", noisy, "tune", "demo_fixture", slots),
               build_paragraph_record("demo_vi_dense", dense, "tune", "demo_fixture_dense", dense_slots)]
    root = Path("data/vi/fixtures")
    write_paragraphs_jsonl(records, root / "demo_paragraphs.jsonl")
    write_json(root / "demo_expectations.json", {"clean_reference": clean,
        "expected_sentences": 6, "spelling_levels": ["A", "B", "C"],
        "term_group": ["TP.HCM", "TPHCM"], "protected_numbers": ["1.000", "1970"],
        "clean_sentences": [0, 1, 5], "cross_sentence_flag_fixture": {
            "sent_id": 5, "type": "pronoun_antecedent_in_previous_sentence",
            "evidence": "Anh ấy / Nguyễn Văn An", "status": "expected_only_not_implemented_in_week1"}})


if __name__ == "__main__":
    main()
