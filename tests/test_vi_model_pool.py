"""Benchmark integrity, all-reference metrics, fallback and token accounting."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vi.model_pool import contracts
from vi.model_pool import evaluate as evaluation
from vi.model_pool import predict as inference


def pair(pid="p", text="bad word", gold="good", alts=None):
    return {"para_id": pid, "sent_idx": 0, "text": text,
            "target": text.replace("bad", gold, 1),
            "noise_slots": [{"pos": [0, 3], "gold": gold, "gold_alts": alts or []}]}


def prediction(gold, text, **kwargs):
    return {k: gold[k] for k in ("para_id", "sent_idx", "text")} | {
        "prediction": text, "status": "ok", **kwargs}


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    rows = [pair("p"), pair("q", alts=["better"])]
    inputs = [{k: row[k] for k in ("para_id", "sent_idx", "text")} for row in rows]
    ip, gp = tmp_path / "inputs.jsonl", tmp_path / "gold.jsonl"
    contracts.write_rows(ip, inputs)
    contracts.write_rows(gp, rows)
    monkeypatch.setitem(contracts.SNAPSHOTS, "select", {
        "inputs": contracts.sha256(ip), "gold": contracts.sha256(gp), "n": 2})
    return ip, gp, rows


def test_snapshot_and_limit(snapshot):
    ip, _, _ = snapshot
    assert len(contracts.load_inputs(ip, "select", 0)) == 2
    assert len(contracts.load_inputs(ip, "select", 1)) == 1
    with pytest.raises(ValueError, match="limit"):
        contracts.load_inputs(ip, "select", -1)
    ip.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        contracts.load_inputs(ip, "select", 0)


def test_rejects_gold_fields_even_with_expected_hash(snapshot):
    ip, _, rows = snapshot
    contracts.write_rows(ip, rows)
    contracts.SNAPSHOTS["select"]["inputs"] = contracts.sha256(ip)
    with pytest.raises(ValueError, match="ONLY"):
        contracts.load_inputs(ip, "select", 0)


@pytest.mark.parametrize("field,value", [("sent_idx", True), ("sent_idx", -1),
                                       ("para_id", ""), ("text", " ")])
def test_invalid_identity(field, value):
    row = {"para_id": "p", "sent_idx": 0, "text": "bad"}
    row[field] = value
    with pytest.raises(ValueError):
        contracts.index_rows([row])


def test_duplicate_ids():
    row = {"para_id": "p", "sent_idx": 0, "text": "bad"}
    with pytest.raises(ValueError, match="Duplicate"):
        contracts.index_rows([row, row])


def test_model_specific_preprocessing_and_decoding():
    models = contracts.models()
    text = "  To\u0302i\n  đi. "
    assert inference.prepare_text(text, models["nrl"]) == text
    assert inference.prepare_text(text, models["tungcan_vit5"]) == "Tôi đi."
    assert inference.prepare_text(text, models["protonx_v14"]) == "sửa câu: " + text
    assert inference.generation_config(models["nrl"], 32)["max_length"] == 256
    assert inference.generation_config(models["tungcan_vit5"], 32)["max_new_tokens"] == 51
    assert inference.generation_config(models["protonx_v14"], 32)["num_beams"] == 4


@pytest.mark.parametrize("ids,budget,count,eos,cap", [
    ([0, 11, 12, 1, 0], 10, 3, True, False),
    ([0, 11, 12, 13], 3, 3, False, True),
    ([0, 11, 12, 1], 3, 3, True, True),
])
def test_output_token_count(ids, budget, count, eos, cap):
    assert inference.output_details(ids, decoder_start_token_id=0, eos_token_id=1,
        pad_token_id=0, budget=budget) == {
            "output_tokens": count, "eos": eos, "hit_output_cap": cap}


def test_multiref_and_raw_change_are_not_primary_or_token_change():
    gold = pair(alts=["better"])
    metrics, rows = evaluation.score_rows([gold], [prediction(gold, "better   word")])
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 0, 0)
    assert metrics["n_exact_primary"] == 0
    assert metrics["n_exact_multiref"] == 1
    assert metrics["clean_change_rate"] is None
    assert metrics["f0.5"] == 1
    metrics, _ = evaluation.score_rows([gold], [prediction(gold, "bad   word")])
    assert metrics["n_changed"] == 1 and metrics["n_changed_tokens"] == 0


def test_multiple_character_slots_in_one_token_and_noop_ref():
    gold = {"text": "axby end", "noise_slots": [
        {"pos": [1, 2], "gold": "X", "gold_alts": ["x"]},
        {"pos": [3, 4], "gold": "Y"}]}
    assert evaluation.exact_multiref(gold, "ax bY end") is False
    assert evaluation.exact_multiref(gold, "aXbY end")
    assert evaluation.exact_multiref(gold, "axbY  end")


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate", "text"])
def test_scoring_rejects_identity_corruption(kind):
    gold = pair()
    pred = prediction(gold, "good word")
    rows = [pred]
    if kind == "missing":
        rows = []
    if kind == "extra":
        rows += [dict(pred, para_id="extra")]
    if kind == "duplicate":
        rows += [pred]
    if kind == "text":
        rows = [dict(pred, text="other")]
    with pytest.raises(ValueError):
        evaluation.score_rows([gold], rows)


@pytest.mark.parametrize("failure", ["too_long", "empty", "runtime_error"])
def test_runner_fallback_keeps_original(failure):
    import torch
    class Tokenizer:
        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": torch.zeros((1, 300 if failure == "too_long" else 2), dtype=torch.long)}
        def decode(self, *args, **kwargs):
            return "  "
    class Model:
        generation_config = SimpleNamespace(decoder_start_token_id=0, eos_token_id=1, pad_token_id=0)
        def generate(self, **kwargs):
            if failure == "runtime_error":
                raise RuntimeError("injected failure")
            return torch.tensor([[0, 1]])
    runner = object.__new__(inference.Seq2SeqRunner)
    runner.torch, runner.device = torch, "cpu"
    runner.spec = contracts.models()["nrl"]
    runner.tokenizer, runner.model = Tokenizer(), Model()
    row = runner.predict("Original sentence.")
    assert row["status"] == failure
    assert row["prediction"] == "Original sentence."
    assert row["error"] and row["latency_seconds"] is not None


def run_fake(snapshot, tmp_path, monkeypatch):
    ip, gp, rows = snapshot
    class FakeRunner:
        generation_defaults = {}
        def __init__(self, *args):
            pass
        def verify_tokenizer(self, *args):
            pass
        def predict(self, text):
            return {"prediction": "good word", "model_input": text,
                    "raw_output": "good word", "status": "ok", "error": None,
                    "input_tokens": 2, "output_tokens": 3, "eos": True,
                    "hit_output_cap": False, "latency_seconds": .01}
    monkeypatch.setattr(inference, "Seq2SeqRunner", FakeRunner)
    monkeypatch.setattr(inference, "resolve_checkpoint", lambda *args: (tmp_path, {}))
    events = []
    monkeypatch.setattr(inference, "journal", events.append)
    monkeypatch.setattr(evaluation, "journal", events.append)
    out = tmp_path / "run"
    inference.predict(model="nrl", inputs=ip, output=out, limit=0)
    assert "metrics pending" in events[-1]
    return out, gp


def test_predict_then_score_has_complete_artifacts(snapshot, tmp_path, monkeypatch):
    out, gp = run_fake(snapshot, tmp_path, monkeypatch)
    assert not (out / "select.report.json").exists()
    report = evaluation.evaluate(out, gp)
    assert report["metrics"]["tp"] == 2 and report["metrics"]["fn"] == 0
    assert report["scope"] == "full"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "scored"
    for name, expected in manifest["outputs_sha256"].items():
        assert contracts.sha256(out / name) == expected
    with pytest.raises(ValueError, match="saved predictions"):
        evaluation.evaluate(out, gp)


def test_tampering_is_rejected_before_gold_open(snapshot, tmp_path, monkeypatch):
    out, gp = run_fake(snapshot, tmp_path, monkeypatch)
    (out / "select.predictions.jsonl").write_text("changed")
    gp.unlink()
    with pytest.raises(ValueError, match="predictions changed"):
        evaluation.evaluate(out, gp)


def test_local_model_hash_is_required(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="mismatch"):
        inference.resolve_checkpoint({"files_sha256": {"model.safetensors": "0" * 64}}, tmp_path)
