"""Bất biến của trainer GECToR (vi/finetune/train_gector.py).

Chạy offline: collator dùng stub tokenizer (mỗi ký tự một subword), model dùng
RoBERTa nhỏ random — không tải PhoBERT. Fixture dữ liệu dựng qua converter thật
(``vi.data.gector_tags``) để đường lọc của trainer được kiểm đúng trên cấu trúc
bản xuất thật, gồm cả cặp bị loại ``vilexnorm_train_07737#0`` và câu Wiki dev
trùng câu đích Wiki train.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from vi.data.gector_tags import DELETE, KEEP, apply_labels, build as build_tags, write_outputs as write_tag_outputs
from vi.evaluation.slot_metrics import score_vsec_edits, vsec_slots
from vi.finetune.train_gector import (
    EXCLUDED_TRAIN_PAIR,
    GectorCollator,
    GectorTwoHead,
    IGNORE,
    build_optimizer,
    encoder_probe,
    head_loss,
    load_checkpoint,
    load_dev_rounds,
    load_tag_vocab,
    load_train_rounds,
    make_step_fn,
    predict_sentence,
    save_checkpoint,
    set_encoder_frozen,
    train_loop,
    two_head_loss,
    warmup_linear,
)


# ---------------------------------------------------------------- fixture
class StubTokenizer:
    """Mỗi ký tự là một subword — đủ để kiểm căn chỉ số subword đầu và cắt biên."""

    bos_token_id = 0
    eos_token_id = 2
    pad_token_id = 1
    unk_token_id = 3

    def encode(self, token, add_special_tokens=False):
        return [100 + ord(ch) % 50 for ch in token]


def _pair(para_id, source, template, text, target, sent_idx=0, **extra):
    rec = {"para_id": para_id, "source": source, "template": template, "sent_idx": sent_idx, "text": text, "target": target}
    rec.update(extra)
    return rec


def _write_pairs(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@pytest.fixture()
def mini_data(tmp_path):
    """Bản thu nhỏ của spelling_model/spelling_tags, qua converter thật.

    - ``vsec_001`` hội tụ sau 2 vòng (REPLACE rồi APPEND).
    - ``vilexnorm_train_07737`` HỘI TỤ nhưng bị loại theo hợp đồng mục 2.
    - ``vilexnorm_bad`` không hội tụ trong 5 vòng → bị lọc converged.
    - ``wc_dev_overlap`` trùng câu đích Wiki train sau chuẩn hóa khoảng trắng.
    """
    spelling = tmp_path / "spelling_model"
    _write_pairs(spelling / "train.jsonl", [
        _pair("vsec_001", "vsec", "syllable", "trườngnói rõ", "trường nói rõ",
              noise_slots=[{"pos": [0, 9], "gold": "trường nói", "template": "syllable"}]),
        _pair("wc_train", "wiki_clean", "clean", "Câu sạch của train .", "Câu sạch của train ."),
        _pair("vilexnorm_train_07737", "vilexnorm", "word_norm", "tôi đi hc", "tôi đi học"),
        _pair("vilexnorm_bad", "vilexnorm", "word_norm", "a", "a b c d e f g"),
    ])
    _write_pairs(spelling / "dev.jsonl", [
        _pair("vsec_002", "vsec", "syllable_delete", "a a", "a",
              noise_slots=[{"pos": [2, 3], "gold": "", "template": "syllable_delete"}]),
        _pair("wc_dev_overlap", "wiki_clean", "clean", "Câu  sạch của  train .", "Câu  sạch của  train ."),
        _pair("wc_dev_kept", "wiki_clean", "clean", "Câu sạch dev khác .", "Câu sạch dev khác ."),
        _pair("ws_dev_kept", "wiki_spell", "spell_A", "câu béng vif .", "câu bằng viv ."),
        _pair("vl_dev_kept", "vilexnorm", "word_norm", "tôi đã hci .", "tôi đã học ."),
    ])
    _write_pairs(spelling / "select.jsonl", [
        _pair("vsec_sel", "vsec", "syllable_delete", "b b", "b"),
    ])
    stats = build_tags(tmp_path, "keep")
    tags_dir = tmp_path / "spelling_tags"
    write_tag_outputs(stats, tags_dir)
    return {"spelling": spelling, "tags": tags_dir}


SMALL_VOCAB = {
    "KEEP": 0,
    "DELETE": 1,
    "REPLACE_trường": 2,
    "REPLACE_học": 3,
    "APPEND_nói": 4,
}


def _tiny_encoder():
    config = RobertaConfig(
        vocab_size=200, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64,
    )
    return RobertaModel(config)


def _batch(tokens_lists, labels_lists=None, max_len=128):
    collator = GectorCollator(StubTokenizer(), SMALL_VOCAB, max_len=max_len)
    rows = []
    for i, tokens in enumerate(tokens_lists):
        row = {"tokens": tokens}
        if labels_lists is not None:
            row["labels"] = labels_lists[i]
        rows.append(row)
    return collator(rows)


# ---------------------------------------------------------------- dữ liệu & lọc
def test_tag_vocab_locks_keep_delete_order(mini_data):
    labels, label_to_id = load_tag_vocab(mini_data["tags"] / "tag_vocab.json")
    assert labels[0] == KEEP and labels[1] == DELETE
    assert label_to_id[KEEP] == 0 and label_to_id[DELETE] == 1
    assert label_to_id == {label: i for i, label in enumerate(labels)}
    # vocab sai thứ tự → từ chối
    bad = mini_data["tags"] / "bad_vocab.json"
    bad.write_text(json.dumps({"labels": ["REPLACE_x", "KEEP", "DELETE"]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="KEEP"):
        load_tag_vocab(bad)


def test_train_rounds_drop_excluded_pair_and_nonconverged(mini_data):
    samples = load_train_rounds(mini_data["tags"])
    keys = {(s["para_id"], s["sent_idx"]) for s in samples}
    assert EXCLUDED_TRAIN_PAIR not in keys
    assert ("vilexnorm_bad", 0) not in keys
    assert keys == {("vsec_001", 0), ("wc_train", 0)}
    assert all(s["converged"] for s in samples)
    # vsec_001 cần 2 vòng (REPLACE rồi APPEND) — mọi vòng đều vào train
    vsec = [s for s in samples if s["para_id"] == "vsec_001"]
    assert [s["round"] for s in vsec] == [0, 1]


def test_train_rounds_require_excluded_pair_in_export(mini_data):
    # bản xuất thiếu cặp bị loại = dữ liệu không phải bản đã kiểm → từ chối
    tags = mini_data["tags"]
    other = tags.parent / "tags_without_excluded"
    other.mkdir()
    with open(tags / "train.jsonl", encoding="utf-8") as f:
        rows = [line for line in f if f'"vilexnorm_train_07737"' not in line]
    (other / "train.jsonl").write_text("".join(rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="không tìm thấy"):
        load_train_rounds(other)


def test_wiki_dev_filter_drops_target_overlap_with_wiki_train(mini_data):
    sentences, sources = load_dev_rounds(mini_data["tags"], mini_data["spelling"])
    assert ("wc_dev_overlap", 0) not in sentences
    assert ("wc_dev_kept", 0) in sentences
    assert sources == {"vsec": 1, "wiki_clean": 1, "wiki_spell": 1, "vilexnorm": 1}
    assert len(sentences) == 4
    for group in sentences.values():
        assert [r["round"] for r in group] == list(range(len(group)))
        state = list(group[0]["tokens"])
        for rec in group:  # vòng sau nối tiếp vòng trước — dùng chính apply_labels của converter
            assert rec["tokens"] == state
            state = apply_labels(state, rec["labels"])


# ---------------------------------------------------------------- collator
def test_collator_first_subword_alignment():
    batch = _batch([["ab", "c", "d"]], [["KEEP", "REPLACE_trường", "REPLACE_ngoài_vocab"]])
    # stub: mỗi ký tự một subword → ids = [cls, a, b, c, d, sep]
    assert batch["input_ids"].tolist() == [[0, 100 + ord("a") % 50, 100 + ord("b") % 50, 100 + ord("c") % 50, 100 + ord("d") % 50, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1]]
    assert batch["first_idx"].tolist() == [[1, 3, 4]]  # subword ĐẦU mỗi âm tiết
    assert batch["tag_ids"].tolist() == [[0, 2, IGNORE]]  # ngoài vocab → bỏ khỏi loss tag
    assert batch["detect_ids"].tolist() == [[0, 1, 1]]  # nhưng detect vẫn là lỗi
    assert batch["n_truncated"] == 0


def test_collator_pads_and_ignores_padding_positions():
    batch = _batch([["ab", "c"], ["d"]],
                   [["KEEP", "APPEND_nói"], ["KEEP"]])
    assert batch["input_ids"].shape[0] == 2
    assert batch["first_idx"].shape[1] == 2  # pad theo số token lớn nhất của batch
    # vị trí pad: first_idx = 0, label = IGNORE (không được tính vào loss)
    assert batch["first_idx"][1, 1].item() == 0
    assert batch["tag_ids"][1, 1].item() == IGNORE
    assert batch["detect_ids"][1, 1].item() == IGNORE
    # pad_id chèn vào đuôi chuỗi ngắn, attention 0
    assert batch["input_ids"][1, -1].item() == 1
    assert batch["attention_mask"][1, -1].item() == 0


def test_collator_truncates_at_token_boundary_and_counts():
    # max_len 8 → budget 6: "ab"+"c"+"d" tốn 4 subword, "efgh" (4) không đủ chỗ → bỏ cả token
    batch = _batch([["ab", "c", "d", "efgh"]], [["KEEP", "KEEP", "KEEP", "DELETE"]], max_len=8)
    assert batch["n_included"] == [3]
    assert batch["n_truncated"] == 1
    assert batch["tag_ids"].shape[1] == 3  # nhãn của token bị cắt không vào loss dưới bất kỳ hình thức nào
    # token đơn lẻ dài hơn budget → clamp đầu, vẫn đếm là bị cắt
    batch = _batch([["abcdef"]], [["KEEP"]], max_len=4)
    assert batch["n_truncated"] == 1
    assert batch["n_included"] == [1]
    assert batch["input_ids"].tolist() == [[0, 100 + ord("a") % 50, 100 + ord("b") % 50, 2]]


def test_collator_labels_length_must_match_tokens():
    with pytest.raises(ValueError, match="lệch độ dài"):
        _batch([["a", "b"]], [["KEEP"]])


def test_collator_supports_prediction_without_labels():
    batch = _batch([["ab", "c"]])
    assert batch["tag_ids"].tolist() == [[IGNORE, IGNORE]]
    assert batch["detect_ids"].tolist() == [[IGNORE, IGNORE]]


# ---------------------------------------------------------------- model & loss
def test_model_forward_and_two_head_loss_shapes():
    torch.manual_seed(0)
    model = GectorTwoHead(_tiny_encoder(), n_labels=len(SMALL_VOCAB), dropout=0.0)
    model.eval()
    batch = _batch([["ab", "c", "d"], ["e", "f"]], [["KEEP", "REPLACE_học", "KEEP"], ["DELETE", "KEEP"]])
    detect_logits, tag_logits = model(batch["input_ids"], batch["attention_mask"], batch["first_idx"])
    assert detect_logits.shape == (2, 3, 2)  # T pad theo số token lớn nhất batch
    assert tag_logits.shape == (2, 3, len(SMALL_VOCAB))
    total, loss_detect, loss_tag = two_head_loss(detect_logits, tag_logits, batch["detect_ids"], batch["tag_ids"])
    assert torch.isfinite(total) and torch.isfinite(loss_detect) and torch.isfinite(loss_tag)


def test_head_loss_skips_head_without_valid_positions():
    logits = torch.randn(2, 3, 5)
    all_ignore = torch.full((2, 3), IGNORE, dtype=torch.long)
    assert head_loss(logits, all_ignore) is None
    # đầu tag rỗng → tổng loss chỉ còn detect (mục 4: bỏ qua đầu không có vị trí hợp lệ)
    detect_logits = torch.randn(2, 3, 2)
    detect_ids = torch.tensor([[0, 1, 0], [1, 0, -100]])
    tag_ids = torch.full((2, 3), IGNORE, dtype=torch.long)
    total, loss_detect, loss_tag = two_head_loss(detect_logits, logits, detect_ids, tag_ids)
    assert loss_tag is None
    assert torch.allclose(total, loss_detect)
    # cả hai đầu rỗng → batch bị bỏ
    total_none, _, _ = two_head_loss(detect_logits, logits, all_ignore, tag_ids)
    assert total_none is None


def test_head_loss_applies_class_weights():
    # hai vị trí khác lớp và khác loss để trọng số lớp đổi giá trị trung bình
    logits = torch.tensor([[[0.0, 0.0], [0.0, 5.0]]])
    targets = torch.tensor([[0, 1]])
    unweighted = head_loss(logits, targets)
    weighted = head_loss(logits, targets, weight=torch.tensor([1.0, 10.0]))
    assert torch.isfinite(unweighted) and torch.isfinite(weighted)
    assert not torch.allclose(unweighted, weighted)
    # mất vị trí hợp lệ → None kể cả khi có weight
    assert head_loss(logits, torch.tensor([[IGNORE, IGNORE]]), weight=torch.tensor([1.0, 10.0])) is None


def test_freeze_open_and_optimizer_phases():
    torch.manual_seed(0)
    model = GectorTwoHead(_tiny_encoder(), n_labels=len(SMALL_VOCAB), dropout=0.0)
    set_encoder_frozen(model, True)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.detect.parameters())
    cold_opt = build_optimizer(model, cold=True, cold_lr=1e-3, lr_encoder=2e-5, lr_head=1e-4)
    assert len(cold_opt.param_groups) == 1 and cold_opt.param_groups[0]["lr"] == 1e-3

    probe_before = encoder_probe(model)
    batch = _batch([["ab", "c"]], [["KEEP", "REPLACE_học"]])
    for _ in range(2):  # cold phase: head chạy, encoder đứng yên
        loss, _, _ = two_head_loss(*model(batch["input_ids"], batch["attention_mask"], batch["first_idx"]),
                                    batch["detect_ids"], batch["tag_ids"])
        cold_opt.zero_grad()
        loss.backward()
        cold_opt.step()
    assert torch.equal(encoder_probe(model), probe_before)

    set_encoder_frozen(model, False)
    opt = build_optimizer(model, cold=False, cold_lr=1e-3, lr_encoder=2e-5, lr_head=1e-4)
    assert [g["lr"] for g in opt.param_groups] == [1e-4, 2e-5]  # head trước, encoder sau
    loss, _, _ = two_head_loss(*model(batch["input_ids"], batch["attention_mask"], batch["first_idx"]),
                                batch["detect_ids"], batch["tag_ids"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert not torch.equal(encoder_probe(model), probe_before)  # encoder đã cập nhật sau khi mở


def test_warmup_linear_schedule():
    fn = lambda s: warmup_linear(s, warmup=3, total=10)
    assert fn(0) == pytest.approx(1 / 3)
    assert fn(2) == pytest.approx(1.0)
    assert fn(5) == pytest.approx(5 / 7)
    assert fn(9) == pytest.approx(1 / 7)
    assert fn(10) == 0.0
    keep = lambda s: warmup_linear(s, warmup=2, total=0)
    assert keep(1) == pytest.approx(1.0) and keep(9) == 1.0


# ---------------------------------------------------------------- checkpoint & suy luận
def test_checkpoint_save_reload_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = GectorTwoHead(_tiny_encoder(), n_labels=len(SMALL_VOCAB), dropout=0.0)
    model.eval()
    batch = _batch([["ab", "c"]], [["KEEP", "REPLACE_học"]])
    with torch.no_grad():
        d1, t1 = model(batch["input_ids"], batch["attention_mask"], batch["first_idx"])
    meta = {"model": "tiny", "revision": "deadbeef", "dropout": 0.0, "seed": 42}
    path = save_checkpoint(tmp_path / "ckpt", model, list(SMALL_VOCAB), meta)
    reloaded, labels, payload = load_checkpoint(path)
    reloaded.eval()
    assert labels == list(SMALL_VOCAB)
    assert payload["meta"]["revision"] == "deadbeef"
    with torch.no_grad():
        d2, t2 = reloaded(batch["input_ids"], batch["attention_mask"], batch["first_idx"])
    assert torch.allclose(d1, d2, atol=1e-6) and torch.allclose(t1, t2, atol=1e-6)


@pytest.mark.parametrize("skip_joint", [False, True])
def test_train_loop_flushes_tail_and_counts_successful_updates(monkeypatch, skip_joint):
    class SkipFirstJointUpdate:
        scale_factor = 4.0
        attempts = 0

        def is_enabled(self):
            return True

        def get_scale(self):
            return self.scale_factor

        def scale(self, loss):
            return loss

        def step(self, optimizer):
            self.attempts += 1
            if self.attempts == 2:
                self.scale_factor /= 2
                return
            optimizer.step()

        def update(self):
            pass

    if skip_joint:
        monkeypatch.setattr(torch.amp, "GradScaler", lambda *args, **kwargs: SkipFirstJointUpdate())
    args = SimpleNamespace(
        fp16=False, cold_steps=1, cold_lr=1e-3, lr_encoder=2e-5, lr_head=1e-4,
        weight_decay=0.0, seed=42, micro_batch=2, grad_accum=2, epochs=1, max_steps=2 if skip_joint else 0,
        detect_error_weight=1.0, tag_keep_weight=1.0, warmup_steps=0, log_every=10,
    )
    torch.manual_seed(0)
    model = GectorTwoHead(_tiny_encoder(), len(SMALL_VOCAB), dropout=0.0)
    collator = GectorCollator(StubTokenizer(), SMALL_VOCAB)
    rows = [{"tokens": ["a", "b"], "labels": [KEEP, DELETE]} for _ in range(9)]
    result = train_loop(args, model, collator, rows, torch.device("cpu"))
    assert result["steps"] == (2 if skip_joint else 3)
    assert result["skipped_updates"] == int(skip_joint)
    assert result["n_processed_train"] == len(rows)
    assert result["checks"]["encoder_updated_after_open"] is True


def test_smoke_forward_runs_without_autograd():
    model = GectorTwoHead(_tiny_encoder(), len(SMALL_VOCAB), dropout=0.0)
    seen = []
    hook = model.register_forward_pre_hook(lambda *_: seen.append(torch.is_grad_enabled()))
    collator = GectorCollator(StubTokenizer(), SMALL_VOCAB)
    step = make_step_fn(model, collator, list(SMALL_VOCAB), torch.device("cpu"))
    step(["a", "b"])
    hook.remove()
    assert seen == [False]


def test_train_loop_stops_after_epoch_callback():
    args = SimpleNamespace(
        fp16=False, cold_steps=1, cold_lr=1e-3, lr_encoder=2e-5, lr_head=1e-4,
        weight_decay=0.0, seed=42, micro_batch=2, grad_accum=2, epochs=10, max_steps=0,
        detect_error_weight=1.0, tag_keep_weight=1.0, warmup_steps=0, log_every=10,
    )
    model = GectorTwoHead(_tiny_encoder(), len(SMALL_VOCAB), dropout=0.0)
    collator = GectorCollator(StubTokenizer(), SMALL_VOCAB)
    rows = [{"tokens": ["a", "b"], "labels": [KEEP, DELETE]} for _ in range(9)]
    epochs = []

    def stop(epoch, step):
        epochs.append((epoch, step))
        return epoch == 2

    result = train_loop(args, model, collator, rows, torch.device("cpu"), stop)
    assert epochs == [(1, 3), (2, 6)]
    assert result["epochs_completed"] == 2
    assert result["stopped_early"] is True


def test_vsec_slot_scoring_handles_alternatives_deletion_and_extra_edit():
    record = {
        "para_id": "vsec_example",
        "text": "a a loi sau",
        "noise_slots": [
            {"pos": [0, 2], "gold": ""},
            {"pos": [4, 7], "gold": "lỗi", "gold_alts": ["lỗi", "sai"]},
        ],
    }
    source = record["text"].split()
    slots = vsec_slots(record, "keep")
    assert score_vsec_edits(source, ["a", "sai", "sau!"], slots) == (2, 1, 0)
    assert score_vsec_edits(source, source, slots) == (0, 0, 2)


def test_checkpoint_torch_version_in_meta_still_loads(tmp_path):
    """Hồi quy 2026-12-02: torch.__version__ là object TorchVersion từ torch 2.6 —
    nhét thẳng vào meta làm torch.load(weights_only=True) từ chối. Trainer đã ép str
    khi ghi; load_checkpoint vẫn phải nạp được checkpoint cũ còn object."""
    from torch.torch_version import TorchVersion

    torch.manual_seed(0)
    model = GectorTwoHead(_tiny_encoder(), n_labels=len(SMALL_VOCAB), dropout=0.0)
    meta = {"model": "tiny", "revision": "deadbeef", "dropout": 0.0, "torch": TorchVersion("2.12.1+cpu")}
    path = save_checkpoint(tmp_path / "ckpt_legacy", model, list(SMALL_VOCAB), meta)
    reloaded, _, payload = load_checkpoint(path, lambda name, rev: _tiny_encoder(), dropout=0.0)
    assert isinstance(payload["meta"]["torch"], TorchVersion)
    assert str(payload["meta"]["torch"]) == "2.12.1+cpu"


def test_predict_sentence_control_flow():
    # a) model luôn KEEP → trả nguyên câu gốc, 0 vòng áp
    def keep_step(tokens):
        return [0.9] * len(tokens), [0.9] * len(tokens), [KEEP] * len(tokens), len(tokens)

    out = predict_sentence(keep_step, ["a", "b"])
    assert out["tokens"] == ["a", "b"] and out["rounds"] == 0 and not out["loop"]
    assert out["detect_first"] == [0.9, 0.9]

    # b) một REPLACE rồi thôi → dừng khi hết tag đủ ngưỡng
    calls = {"n": 0}

    def one_edit_step(tokens):
        calls["n"] += 1
        if calls["n"] == 1:
            return [0.9, 0.9], [0.9, 0.9], ["REPLACE_x", KEEP], 2
        return [0.9, 0.9], [0.9, 0.9], [KEEP, KEEP], 2

    out = predict_sentence(one_edit_step, ["a", "b"])
    assert out["tokens"] == ["x", "b"] and out["rounds"] == 1 and not out["loop"]

    # c) sửa đưa câu về trạng thái đã gặp → giữ trạng thái TRƯỚC phép sửa đó
    script = [
        (["REPLACE_x", KEEP], 2),
        (["REPLACE_a", KEEP], 2),
    ]
    calls = {"n": 0}

    def oscillate_step(tokens):
        script_idx = calls["n"]
        calls["n"] += 1
        names, n = script[script_idx] if script_idx < len(script) else ([KEEP] * len(tokens), len(tokens))
        return [0.9] * n, [0.9] * n, names, n

    out = predict_sentence(oscillate_step, ["a", "b"])
    assert out["loop"] and out["tokens"] == ["x", "b"]

    # d) tag dưới ngưỡng → không áp dù argmax khác KEEP
    def shy_step(tokens):
        return [0.6] * len(tokens), [0.4] * len(tokens), ["REPLACE_x"] + [KEEP] * (len(tokens) - 1), len(tokens)

    out = predict_sentence(shy_step, ["a", "b"], tau_detect=0.5, tau_tag=0.5)
    assert out["tokens"] == ["a", "b"] and out["rounds"] == 0
