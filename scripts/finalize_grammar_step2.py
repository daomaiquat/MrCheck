"""Import one completed LoRA v2 run and freeze its decision-set evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

TRAIN_DATA = "data_vi/grammar_model_v2_reviewed/train.jsonl"
ADAPTER_FILES = frozenset({
    "adapter_config.json",
    "adapter_model.safetensors",
    "dict.txt",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
})


def _unique_member(archive, suffix):
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one archive member ending in {suffix}")
    return matches[0]


def _sha(data):
    return sha256(data).hexdigest()


def decision_gates(report):
    selected = report["selected"]
    errors = selected["errors_overall"]
    zero = report["zero_shot"]["errors_overall"]
    clean = selected["clean_label_0"]
    wiki = report["selection"]["wiki_clean"]
    grammar = report["selection"]["grammar"]
    grammar_tp, grammar_fp = grammar["tp"], grammar["fp"]
    if (errors["n"], zero["n"], clean["n"], wiki["n_paragraphs"], grammar["n"]) != (128, 128, 100, 478, 966):
        raise ValueError("Unexpected full VGEC or Wiki evaluation sizes")
    tp, fp = errors["tp"], errors["fp"]
    return {
        "vg_exacts": {
            "actual": errors["exact_gold"] - zero["exact_gold"],
            "min": 4,
            "pass": errors["exact_gold"] - zero["exact_gold"] >= 4,
        },
        "vg_edit_precision": {
            "actual": errors["edit_precision"],
            "min": 0.50,
            "pass": tp > 0 and tp >= fp,
        },
        "vg_clean_changed": {
            "actual": clean["changed"],
            "total": clean["n"],
            "max": 5,
            "pass": clean["changed"] <= 5,
        },
        "wiki_grammar_edit_precision": {
            "actual": grammar["edit_precision"],
            "min": 0.70,
            "pass": grammar_tp > 0 and grammar_tp * 100 >= 70 * (grammar_tp + grammar_fp),
        },
        "wiki_clean_paragraphs_changed": {
            "actual": wiki["paragraphs_changed"],
            "total": wiki["n_paragraphs"],
            "max_fraction": 0.06,
            "pass": wiki["paragraphs_changed"] * 100 <= 6 * wiki["n_paragraphs"],
        },
    }


def _read_export(archive):
    train_name = _unique_member(archive, "/train_summary.json")
    train_dir = PurePosixPath(train_name).parent
    if train_dir.parts[:3] != ("runs", "vi", "step2") or len(train_dir.parts) != 4:
        raise ValueError("Unexpected Step 2 training path")
    report_name = _unique_member(archive, "/decision/decision_report.json")
    eval_dir = PurePosixPath(report_name).parents[1]
    if eval_dir.parts[:3] != ("runs", "vi", "step2") or len(eval_dir.parts) != 4:
        raise ValueError("Unexpected Step 2 evaluation path")

    members = {
        "training/train_summary.json": train_name,
        "training/manifest.json": (train_dir / "manifest.json").as_posix(),
        "evaluation/selection.json": (eval_dir / "calibration/selection.json").as_posix(),
        "evaluation/decision_report.json": report_name,
    }
    adapter_dir = train_dir / "adapter"
    for name in ADAPTER_FILES:
        members[f"adapter/{name}"] = (adapter_dir / name).as_posix()
    payloads = {}
    for destination, source in members.items():
        if archive.namelist().count(source) != 1:
            raise ValueError(f"Missing or duplicate archive member: {source}")
        payloads[destination] = archive.read(source)
    return adapter_dir.as_posix(), payloads


def finalize(export_path: Path, out_dir: Path, local_train: Path = Path(TRAIN_DATA)):
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"Output already exists: {out_dir}")
    with ZipFile(export_path) as archive:
        adapter_dir, payloads = _read_export(archive)

    train = json.loads(payloads["training/train_summary.json"])
    training_manifest = json.loads(payloads["training/manifest.json"])
    selection = json.loads(payloads["evaluation/selection.json"])
    report = json.loads(payloads["evaluation/decision_report.json"])
    adapter_config = json.loads(payloads["adapter/adapter_config.json"])
    hashes = {name: _sha(payloads[f"adapter/{name}"]) for name in sorted(ADAPTER_FILES)}
    if (hashes != training_manifest["model_artifact_hashes"].get(adapter_dir)
            or hashes != selection["adapter_fingerprint"]):
        raise ValueError("Adapter checksum mismatch between ZIP, training and calibration")
    model_id, revision = train["model_id"], train["revision"]
    model = training_manifest["models"][model_id]
    if (train["adapter_dir"] != adapter_dir or model["path"] != adapter_dir
            or model["revision"] != revision or adapter_config["base_model_name_or_path"] != model_id
            or selection["settings"]["model_path"] != model_id
            or selection["settings"]["revision"] != revision):
        raise ValueError("Training, adapter and calibration must use the same model revision")
    if selection["smoke"] or report["smoke"] or selection["selection"] != report["selection"]:
        raise ValueError("Expected a full decision report matching the frozen calibration")
    for key, expected in (
        ("wiki_clean_max_paragraph_fp", 0.06),
        ("wiki_clean_max_changed_paragraphs", 28),
        ("wiki_grammar_subset", "non_overlap"),
    ):
        if selection[key] != expected or report[key] != expected:
            raise ValueError(f"Unexpected Step 2 evaluation policy: {key}")
    data_hash = training_manifest["inputs"][TRAIN_DATA]
    train_verified = local_train.is_file()
    if train_verified and _sha(local_train.read_bytes()) != data_hash:
        raise ValueError(f"Local v2 training data checksum mismatch: {local_train}")

    gates = decision_gates(report)
    passed = all(gate["pass"] for gate in gates.values())
    params = report["selection"]
    handoff = {
        "schema_version": 1,
        "stage": "step2",
        "status": "decision_gates_passed" if passed else "decision_gates_failed",
        "integration_status": "pending",
        "locked_evaluation_status": "pending",
        "base_model": {"id": model_id, "revision": revision},
        "adapter": {"path": "adapter", "sha256": hashes},
        "training": {
            "input": TRAIN_DATA, "input_sha256": data_hash, "local_input_verified": train_verified,
            "pairs": train["total_pairs"], "optimizer_steps": train["optimizer_steps"],
            "config": training_manifest["config"],
        },
        "candidate_selection": {
            **selection["settings"],
            "scale": params["scale"],
            "margin_threshold": params["margin_threshold"],
            "keep_original_fallback": True,
        },
        "decision_gates": gates,
        "decision_exact_by_label": {
            label: {"exact": row["exact_gold"], "total": row["n"]}
            for label, row in report["selected"]["errors_by_label"].items()
        },
        "evidence_sha256": {
            name: _sha(payload) for name, payload in payloads.items() if not name.startswith("adapter/")
        },
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step2-", dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        for destination, payload in payloads.items():
            file = stage / destination
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(payload)
        (stage / "step2_handoff.json").write_text(
            json.dumps(handoff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f"Output already exists: {out_dir}")
        stage.rename(out_dir)
    return handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True, help="Step 2 essential ZIP")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vi/step2/candidate-v2"))
    args = parser.parse_args()
    try:
        handoff = finalize(args.export, args.out_dir)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f"Step 2 import failed: {exc}\n")
    print(handoff["status"])
    print(f"Handoff: {args.out_dir / 'step2_handoff.json'}")


if __name__ == "__main__":
    main()
