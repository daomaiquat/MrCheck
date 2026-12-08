"""Test kho âm tiết hợp lệ — ngữ pháp, vị trí dấu thanh, không gian sinh, attested."""

import json

from vi.data.syllable_inventory import (
    build_inventory,
    collect_attested,
    generate_legal,
    is_valid_syllable,
    load_inventory,
    strip_tone_marks,
    tone_forms,
    tone_positions,
)


def test_strip_tone_marks_giữ_dấu_phụ():
    assert strip_tone_marks("hoạch") == "hoach"
    assert strip_tone_marks("ngưởng") == "ngương"
    assert strip_tone_marks("giãn") == "gian"
    assert strip_tone_marks("yếu") == "yêu"
    assert strip_tone_marks("múa") == "mua"
    assert strip_tone_marks("ướ") == "ươ"


def test_âm_tiết_hợp_lệ():
    valid = [
        "hoạch", "giãn", "gián", "ngưởng", "nghĩa", "quyết", "khuya", "rượu",
        "được", "thuế", "yếu", "tía", "cửa", "xuất", "loét", "khoái", "xoay",
        "hoắc", "loạch", "quặt", "gì", "giữa", "mỹ", "lụy", "ong", "múa",
        "việc", "nhiều", "thuyên", "quyến", "què", "quét", "quịt", "cừu",
        "dậm", "nghèo", "nê", "tròn", "hoa", "đua", "giao", "sương", "chuyển",
        "ân", "em", "ơi", "khênh", "gục",
    ]
    for token in valid:
        assert is_valid_syllable(token), token


def test_không_phải_âm_tiết():
    invalid = [
        "hello", "internet", "bzz", "aa", "hoaach", "1975", "team", "x",
        "TP", "được.", "Unicode", "cáo,", "eural", "nto", "quết#",
    ]
    for token in invalid:
        assert not is_valid_syllable(token), token


def test_vị_trí_dấu_thanh():
    assert tone_positions("ia") == [0, 1]      # tía chuẩn, tiá ngoại lệ
    assert tone_positions("uy") == [1, 0]      # quý chuẩn, qúy ngoại lệ (lụy thật)
    assert tone_positions("ua") == [0, 1]      # múa, lùa — u là nhân
    assert tone_positions("oa") == [1]         # hóa
    assert tone_positions("ươ") == [1]          # thưởng
    assert tone_positions("uyên") == [2]        # quyến
    assert tone_positions("oai") == [1]        # khoái
    assert tone_positions("oach") == [1]       # hoạch
    assert tone_positions("yêu") == [1]        # yếu
    assert tone_positions("uât") == [1]         # xuất — â đứng giữa
    assert tone_positions("uet") == [1]         # quét — e đứng giữa
    assert tone_positions("oe") == [1]         # hoe
    assert tone_positions("ay") == [0]         # dáy
    assert tone_positions("ưu") == [0]         # cừu


def test_chèn_dấu_thanh():
    assert tone_forms("h", "oach", "nặng") == ["hoạch"]
    assert tone_forms("ng", "ương", "hỏi") == ["ngưởng"]
    assert tone_forms("l", "oet", "sắc") == ["loét"]
    assert tone_forms("m", "ua", "sắc") == ["múa", "muá"]
    assert tone_forms("q", "uy", "sắc") == ["quý", "qúy"]
    assert tone_forms("r", "ươu", "nặng") == ["rượu"]
    assert tone_forms("x", "uât", "sắc") == ["xuất"]
    assert tone_forms("ch", "ua", "ngang") == ["chua"]


def test_không_gian_sinh_hợp_lệ():
    legal = generate_legal()
    assert "hoạch" in legal
    assert "ngưởng" in legal
    assert "ka" not in legal          # k trước a bị chặn
    assert "ge" not in legal         # g trước e phải là gh
    assert "nghia" not in legal      # ngh chỉ trước e/ê/i
    assert "gì" not in legal          # g+i chặn khi sinh; attested bù
    assert len(legal) > 5000
    for form in ("hoạch", "quyến", "múa", "lụy", "cừu", "loạch"):
        assert is_valid_syllable(form), form


def _write_fixtures(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("hoạch 12\nS@@ 5\nhello 3\nngưởng 2\n", encoding="utf-8")
    spelling = tmp_path / "train.jsonl"
    spelling.write_text(json.dumps({"target": "giãn cách , an toàn"}, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    wiki = tmp_path / "wiki.jsonl"
    wiki.write_text(json.dumps({"text": "quyết tâm giữ nước."}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    vilex = tmp_path / "vilex.csv"
    vilex.write_text("id,original,normalized\n0,ko,không\n1,z,chan\n",
                    encoding="utf-8", newline="")
    return vocab, spelling, wiki, vilex


def test_attested_từ_nguồn_train_only(tmp_path):
    vocab, spelling, wiki, vilex = _write_fixtures(tmp_path)
    attested, manifest = collect_attested(vocab, spelling, wiki, vilex)
    assert "hoạch" in attested and "ngưởng" in attested
    assert "giãn" in attested and "không" in attested
    assert "hello" not in attested        # sai ngữ pháp
    assert "s@@" not in attested          # mảnh nối bị bỏ
    assert "an" in attested               # "an toàn" — core qua split_token_edges
    assert manifest["phobert_vocab"]["n_pass_grammar"] == 2
    assert set(manifest) == {"phobert_vocab", "spelling_train_targets",
                             "wiki_expansion_train", "vilexnorm_train_normalized"}
    for entry in manifest.values():
        assert len(entry["sha256"]) == 64


def test_dựng_kho_và_độ_phủ_nhóm_a(tmp_path):
    vocab, spelling, wiki, vilex = _write_fixtures(tmp_path)
    analysis = tmp_path / "analysis.json"
    slots = [
        {"category": "not_representable", "source": ["hoạc."],
         "gold": [["hoạch."]]},
        {"category": "not_representable", "source": ["xzz"],
         "gold": [["q9!"]]},
    ]
    analysis.write_text(json.dumps({"missed_slots": slots}), encoding="utf-8")
    inventory = build_inventory(vocab, spelling, wiki, vilex, analysis)
    assert inventory["coverage"]["group_a"]["ratio"] == 0.5
    assert "hoạch" in inventory["attested"]
    assert inventory["n_attested"] <= inventory["n_syllables"]
    # ghi-nạp lại
    out = tmp_path / "inventory.json"
    out.write_text(json.dumps(inventory, ensure_ascii=False), encoding="utf-8")
    loaded = load_inventory(out)
    assert loaded["attested"] <= loaded["syllables"]
    assert "hoạch" in loaded["syllables"]
