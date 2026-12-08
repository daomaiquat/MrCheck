"""Bất biến của converter tag GECToR (vi/data/gector_tags.py).

Điểm quan trọng: kiểm tra ở mức **mẫu xuất ra** (mỗi vòng một mẫu, đúng như file
JSONL mà train sẽ đọc), không chỉ gọi ``refine`` tại chỗ — nếu converter bỏ nhãn
của vòng 2+ thì test vẫn phải đỏ.
"""

import hashlib
import json

import pytest

from vi.data.gector_tags import (
    APPEND_PREFIX,
    DELETE,
    KEEP,
    MAX_ROUNDS,
    REPLACE_PREFIX,
    apply_labels,
    build,
    convert_records,
    label_round1,
    tokenize,
    tokenize_with_offsets,
    write_outputs,
)
from vi.finetune.prepare_dataset import prepare_gector_dataset


def _samples(text: str, target: str, punct_mode: str = "keep") -> list[dict]:
    rec = {"para_id": "p0", "source": "test", "text": text, "target": target}
    samples, _ = convert_records([rec], punct_mode)
    return samples


def _chain(samples: list[dict]) -> list[str]:
    """Áp nhãn qua các vòng, kiểm tra mẫu vòng sau đúng là trạng thái sau vòng trước."""
    state = list(samples[0]["tokens"])
    for sample in samples:
        assert sample["tokens"] == state, f"tokens vòng {sample['round']} không nối tiếp"
        state = apply_labels(state, sample["labels"])
    return state


def test_replacement_then_insertion_uses_separate_rounds():
    samples = _samples("tôiyêubạn", "tôi yêu bạn")
    assert [(s["round"], s["tokens"], s["labels"]) for s in samples] == [
        (0, ["tôiyêubạn"], [REPLACE_PREFIX + "tôi"]),
        (1, ["tôi"], [APPEND_PREFIX + "yêu"]),
        (2, ["tôi", "yêu"], [KEEP, APPEND_PREFIX + "bạn"]),
    ]
    assert _chain(samples) == ["tôi", "yêu", "bạn"]
    # chỉ mẫu cuối là final, và mọi mẫu của câu đều mang cùng n_rounds
    assert [s["is_final"] for s in samples] == [False, False, True]
    assert {s["n_rounds"] for s in samples} == {3}
    # mỗi vòng một sample_id riêng
    assert [s["sample_id"] for s in samples] == ["p0#0|r0", "p0#0|r1", "p0#0|r2"]


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("đi", "đi"),
        ("đi đi", "đi"),
        ("thừa", ""),
        ("giữ  nguyên", "giữ nguyên"),
        ("môi trường sanh sạch", "môi trường xanh sạch"),
        ("T uy", "Tuy"),
        ("trườngnói", "trường nói"),
        ("thỏa", "thỏa mãn"),
        ("cô ấy rất thông minh", "cô ấy rất thông minh và tốt bụng"),
    ],
)
def test_gold_rounds_reconstruct_target(text, target):
    samples = _samples(text, target)
    assert len(samples) == samples[0]["n_rounds"] <= MAX_ROUNDS
    assert _chain(samples) == target.split()
    assert samples[-1]["is_final"]


@pytest.mark.parametrize(("text", "target"), [("đi", "Tôi sẽ đi thôi"), ("", "Chào bạn")])
def test_unsupported_initial_insert_raises(text, target):
    # chèn ở đầu câu cần PREPEND — ngoài thiết kế label; dữ liệu thật có 0 ca nên raise để lộ
    with pytest.raises(ValueError, match="PREPEND|câu nguồn rỗng"):
        _samples(text, target)


def test_labels_cover_every_round_not_just_first():
    # 1 token -> 3 token: converter phải xuất APPEND của vòng 2, 3 chứ không chỉ vòng 1
    samples = _samples("tôiyêubạn", "tôi yêu bạn")
    all_labels = [lab for s in samples for lab in s["labels"] if lab != KEEP]
    assert sum(1 for lab in all_labels if lab.startswith(APPEND_PREFIX)) == 2
    assert sum(1 for lab in all_labels if lab.startswith(REPLACE_PREFIX)) == 1


def test_tokenize_keeps_every_character():
    text = "gia đình , góp phần vào việc gìn giữ môi trường sanh , sạch , đẹp."
    keep = tokenize(text, "keep")
    assert keep == text.split()
    assert [t for t, _, _ in tokenize_with_offsets(text, "keep")] == keep
    split = tokenize(text, "split")
    assert "".join(keep) == "".join(split)
    assert tokenize("nhận.", "split") == ["nhận", "."]
    # offset của chế độ split phải cắt lại đúng chuỗi gốc
    for token, start, end in tokenize_with_offsets(text, "split"):
        assert text[start:end] == token
    for token, start, end in tokenize_with_offsets("nhận.", "keep"):
        assert "nhận."[start:end] == token
    with pytest.raises(ValueError):
        tokenize(text, "bogus")


def test_merge_and_split_conventions():
    labels, rounds = label_round1(["trườngnói"], ["trường", "nói"])
    assert labels == [REPLACE_PREFIX + "trường"] and rounds == 2
    labels, rounds = label_round1(["T", "uy"], ["Tuy"])
    assert labels == [REPLACE_PREFIX + "Tuy", DELETE] and rounds == 1
    labels, rounds = label_round1(["thỏa"], ["thỏa", "mãn"])
    assert labels[0].startswith(APPEND_PREFIX) and rounds == 1
    labels, rounds = label_round1(["a"], ["a", "b", "c"])
    assert labels == [APPEND_PREFIX + "b"] and rounds == 2


def _write_fixture(tmp_path):
    spelling = tmp_path / "spelling_model"
    spelling.mkdir()
    rows = {
        "train": [
            {"para_id": "s1", "source": "vsec", "template": "syllable", "sent_idx": 0,
             "text": "trườngnói rõ", "target": "trường nói rõ",
             "noise_slots": [{"pos": [0, 10], "gold": "trường nói"}]},
            {"para_id": "s2", "source": "wiki_clean", "template": "clean", "sent_idx": 0,
             "text": "câu sạch", "target": "câu sạch"},
        ],
        "dev": [{"para_id": "s3", "source": "vsec", "sent_idx": 0, "text": "a a", "target": "a"}],
        "select": [{"para_id": "s4", "source": "vsec", "sent_idx": 0, "text": "a a", "target": "a"}],
    }
    for name, recs in rows.items():
        with open(spelling / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return spelling


def test_write_outputs_refuses_to_overwrite_source_dir(tmp_path):
    spelling = _write_fixture(tmp_path)
    stats = build(tmp_path, "keep")
    with pytest.raises(SystemExit, match="từ chối ghi"):
        write_outputs(stats, spelling)
    with pytest.raises(SystemExit, match="từ chối ghi"):
        write_outputs(stats, spelling.resolve())
    # ghi ra thư mục khác thì được, và dữ liệu gốc không đổi
    before = (spelling / "train.jsonl").read_bytes()
    write_outputs(stats, tmp_path / "tags")
    assert (tmp_path / "tags" / "train.jsonl").exists()
    assert (spelling / "train.jsonl").read_bytes() == before


def test_vsec_check_uses_source_positions(tmp_path):
    spelling = _write_fixture(tmp_path)
    stats = build(tmp_path, "keep")
    # s1: diff sửa "trườngnói" -> "trường" (vòng 1) nằm trong span slot [0,10) -> ok
    # dev/select "a a" -> "a" không nằm trong train nên không ảnh hưởng subset
    check = stats["vsec_check"]
    assert check["n_slots"] == 1
    assert check["outside"] == 0


def test_prepare_dataset_copies_splits_and_exports_tags(tmp_path):
    source = _write_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in source.glob("*.jsonl")}
    output = tmp_path / "runs" / "prepared"
    prepare_gector_dataset(source, output, punct_mode="split")

    for name, data in before.items():
        assert (source / name).read_bytes() == data
        assert (output / "spelling_model" / name).read_bytes() == data
        assert (output / "spelling_tags" / name).is_file()
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["punct_mode"] == "split"
    assert manifest["sentences_by_split"] == {"train": 2, "dev": 1, "select": 1}
    for name, digest in manifest["files_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest

    with pytest.raises(FileExistsError, match="already exists"):
        prepare_gector_dataset(source, output)


def test_prepare_dataset_failure_publishes_no_partial_output(tmp_path):
    source = _write_fixture(tmp_path)
    (source / "select.jsonl").unlink()
    output = tmp_path / "prepared"

    with pytest.raises(FileNotFoundError):
        prepare_gector_dataset(source, output)

    assert not output.exists()
    assert not list(tmp_path.glob(".prepared-*"))


def test_prepare_dataset_adds_extra_pairs_to_train_only(tmp_path):
    source = _write_fixture(tmp_path)
    train_path = source / "train.jsonl"
    original_train = train_path.read_bytes().rstrip(b"\r\n")
    train_path.write_bytes(original_train)
    extra_pair = {
        "para_id": "extra", "sent_idx": 0, "source": "vsec_style",
        "text": "môi trừng", "target": "môi trường",
    }
    extra_train = tmp_path / "extra_train.jsonl"
    extra_train.write_text(json.dumps(extra_pair, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "prepared"

    prepare_gector_dataset(source, output, extra_train=extra_train)

    assert train_path.read_bytes() == original_train
    prepared_pairs = output / "spelling_model"
    assert (prepared_pairs / "train.jsonl").read_bytes() == original_train + b"\n" + extra_train.read_bytes()
    for split in ("dev.jsonl", "select.jsonl"):
        assert (prepared_pairs / split).read_bytes() == (source / split).read_bytes()
    tag_lines = (output / "spelling_tags" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    extra_tags = [row for row in map(json.loads, tag_lines) if row["para_id"] == "extra"]
    assert extra_tags[0]["labels"] == [KEEP, REPLACE_PREFIX + "trường"]
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sentences_by_split"] == {"train": 3, "dev": 1, "select": 1}
    assert manifest["extra_train_sha256"] == hashlib.sha256(extra_train.read_bytes()).hexdigest()
