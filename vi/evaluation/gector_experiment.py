"""Run the KEEP-weight comparison, select baseline, and guarded VSEC FINAL."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from vi.candidate_generators.bmd1905_generator import BMD_MAX_LENGTH, BMD_MODEL, BMD_REVISION, Bmd1905Corrector
from vi.data.gector_tags import MAX_ROUNDS, tokenize
from vi.data.spelling_dataset import rebuild_clean_text
from vi.evaluation.calibrate_gector import Thresholds, calibrate, clean_dev_records, load_tagger, observed_edit_tags, read_jsonl, sha256
from vi.evaluation.slot_metrics import VsecScorer, token_edits, vsec_slots
from vi.finetune.train_gector import DEFAULT_MODEL, EXPECTED_TRAIN_SAMPLES, PHOBERT_REVISION, load_train_rounds

SELECT_SHA256 = "246d0116baa42c82a65b2e691dd2ad37a42ac25d7491a2d8bc2f5bf4d1fb6920"
TOP5_MIN = 0.60
TRIALS = {"keep_1p0": 1.0, "keep_0p5": 0.5}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def input_hashes(spelling_dir: Path, tags_dir: Path) -> dict[str, str]:
    paths = {
        **{f"spelling/{name}": spelling_dir / name for name in ("train.jsonl", "dev.jsonl", "select.jsonl")},
        **{f"tags/{name}": tags_dir / name for name in ("train.jsonl", "dev.jsonl", "tag_vocab.json")},
    }
    return {name: sha256(path) for name, path in paths.items()}


def implementation_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    files = (
        "vi/data/__init__.py", "vi/data/gector_tags.py", "vi/data/spelling_dataset.py",
        "vi/finetune/train_gector.py", "vi/evaluation/calibrate_gector.py", "vi/evaluation/slot_metrics.py",
        "vi/evaluation/gector_experiment.py", "vi/candidate_generators/bmd1905_generator.py",
    )
    return {name: sha256(root / name) for name in files}


def dev_key(manifest: dict) -> tuple[float, int]:
    epoch = manifest["checkpoint"]["best_epoch"]
    row = next(row for row in manifest["dev_epochs"] if row["epoch"] == epoch)
    return row["by_source"]["vsec"]["edit"]["f1"], -row["by_source"]["wiki_clean"]["n_changed"]


def top5(report: dict) -> float:
    rank = report["diagnostics"]
    return rank.get("gold_top5_non_keep", 0) / max(rank.get("gold_in_vocab", 0), 1)


def choose_decoder(report: dict, baseline: dict) -> dict | None:
    """Use clean dev as a guardrail and rank eligible thresholds on SELECT."""
    clean = baseline["wiki_clean_dev"]
    eligible = [
        result for result in report["iterative_finalists"]
        if result["select"]["f1"] >= baseline["select"]["f1"]
        and result["wiki_clean_dev"]["n_sentences"] == clean["n_sentences"]
        and result["wiki_clean_dev"]["n_changed"] <= clean["n_changed"]
    ]
    return max(eligible, key=lambda row: (row["select"]["f1"], row["select"]["precision"]), default=None)


def run_baseline(select: list[dict], clean: list[dict], device: str, batch_size: int) -> dict:
    corrector = Bmd1905Corrector(device, batch_size)
    predictions, select_fallbacks = corrector.correct([row["text"] for row in select])
    clean_predictions, clean_fallbacks = corrector.correct([row["text"] for row in clean])
    return {
        "model": BMD_MODEL,
        "revision": BMD_REVISION,
        "decode": {"num_beams": 1, "do_sample": False, "max_length": BMD_MAX_LENGTH},
        "select": VsecScorer(select).score([tokenize(text) for text in predictions]),
        "wiki_clean_dev": {
            "n_sentences": len(clean),
            "n_changed": sum(tokenize(text) != tokenize(row["text"]) for text, row in zip(clean_predictions, clean, strict=True)),
        },
        "fallbacks": {"select": select_fallbacks, "wiki_clean_dev": clean_fallbacks},
    }


def tune(args) -> None:
    hashes = input_hashes(args.spelling_dir, args.tags_dir)
    if hashes["spelling/select.jsonl"] != SELECT_SHA256:
        raise SystemExit("SELECT does not match the locked 1,393-sentence snapshot")
    if read_json(args.tags_dir / "tag_vocab.json")["punct_mode"] != "keep":
        raise SystemExit("The comparison uses the keep exports")
    final_sha = read_json(args.split_lock)["files_sha256"]["vsec_final.jsonl"]
    select = read_jsonl(args.spelling_dir / "select.jsonl")
    clean = clean_dev_records(args.spelling_dir)
    if len(select) != 1393 or any(row["source"] != "vsec" for row in select) or len(clean) != 43:
        raise SystemExit("Expected 1,393 VSEC SELECT and 43 filtered Wiki clean dev sentences")

    config = {
        "inputs_sha256": hashes,
        "implementation_sha256": implementation_hashes(),
        "final_sha256": final_sha,
        "phobert_model": args.model,
        "phobert_revision": args.revision,
        "bmd_revision": BMD_REVISION,
        "scoring": {"device": args.device, "gector_batch": args.batch_size, "baseline_batch": args.baseline_batch_size},
        "train": {"epochs": 10, "micro_batch": 16, "grad_accum": 2, "patience": 3, "seed": 42},
    }
    directory = args.experiment_dir
    config_path = directory / "experiment_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise SystemExit("Experiment inputs/config changed. Use a fresh experiment directory")
    if not config_path.exists():
        write_json(config_path, config)
    if (directory / "selection_lock.json").exists():
        raise SystemExit("Experiment configuration is already locked. Read selection_lock.json")

    manifests, reports = {}, {}
    for name, weight in TRIALS.items():
        trial = directory / name
        manifest_path = trial / "manifest.json"
        if not manifest_path.exists():
            subprocess.run([
                sys.executable, "-B", "-X", "utf8", "-m", "vi.finetune.train_gector",
                "--tags-dir", str(args.tags_dir), "--spelling-dir", str(args.spelling_dir),
                "--out-dir", str(trial), "--model", args.model, "--revision", args.revision,
                "--device", args.device, "--max-steps", "0", "--epochs", "10",
                "--cold-steps", str(-(-EXPECTED_TRAIN_SAMPLES // 32)), "--warmup-steps", "300",
                "--micro-batch", "16", "--grad-accum", "2", "--tag-keep-weight", str(weight),
                "--early-stopping-patience", "3", "--seed", "42",
            ], check=True)
        manifest = read_json(manifest_path)
        weight_hash = sha256(trial / "model.pt")
        expected_trial = {
            "epochs": 10, "max_steps": 0, "cold_steps": 563, "warmup_steps": 300, "micro_batch": 16,
            "grad_accum": 2, "tag_keep_weight": weight, "early_stopping_patience": 3, "seed": 42,
            "model": args.model, "revision": args.revision, "device": args.device,
        }
        if (any(manifest["config"].get(k) != v for k, v in expected_trial.items())
                or manifest["checkpoint"]["sha256"] != weight_hash):
            raise SystemExit(f"Checkpoint or KEEP weight mismatch for {name}")
        manifests[name] = manifest
        report_path = trial / "select_calibration.json"
        if not report_path.exists():
            write_json(report_path, calibrate(trial, args.spelling_dir, args.tags_dir, args.device, args.batch_size))
        report = read_json(report_path)
        if report["checkpoint_sha256"] != weight_hash or report["select_sha256"] != SELECT_SHA256:
            raise SystemExit(f"Calibration report does not match {name}")
        reports[name] = report

    baseline_path = directory / "bmd1905_select.json"
    if not baseline_path.exists():
        baseline = run_baseline(select, clean, args.device, args.baseline_batch_size)
        write_json(baseline_path, {**baseline, "select_sha256": SELECT_SHA256})
    baseline = read_json(baseline_path)
    if baseline["select_sha256"] != SELECT_SHA256 or baseline["revision"] != BMD_REVISION:
        raise SystemExit("Baseline report does not match the locked SELECT and bmd1905 revision")

    # Choose weights on dev first. SELECT only gates this checkpoint and tunes its decoder.
    winner = max(TRIALS, key=lambda name: dev_key(manifests[name]))
    report = reports[winner]
    decoder = choose_decoder(report, baseline)
    gates = {"gold_top5_min": top5(report) >= TOP5_MIN, "baseline_and_clean": decoder is not None}
    summary = {
        "decision": "go" if all(gates.values()) else "no_go",
        "selected_by_dev": winner,
        "gates": gates,
        "top5_min": TOP5_MIN,
        "trials": {
            name: {
                "tag_keep_weight": weight,
                "best_epoch": manifests[name]["checkpoint"]["best_epoch"],
                "dev_vsec_edit_f1": dev_key(manifests[name])[0],
                "gold_top5_non_keep": top5(reports[name]),
                "best_select_f1": reports[name]["best_select_f1"],
            }
            for name, weight in TRIALS.items()
        },
        "both_trials_below_top5": all(top5(report) < TOP5_MIN for report in reports.values()),
        "bmd1905_tune": baseline,
        "gector_tune": decoder,
    }
    write_json(directory / "experiment_report.json", summary)
    if summary["decision"] == "go":
        checkpoint = directory / winner
        frozen = ["model.pt", "tokenizer_config.json", "vocab.txt", "bpe.codes"]
        if (checkpoint / "added_tokens.json").exists():
            frozen.append("added_tokens.json")
        lock = {
            **summary,
            "score_split": "VSEC SELECT (TUNE)",
            "locked_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_dir": winner,
            "checkpoint_files_sha256": {name: sha256(checkpoint / name) for name in frozen},
            "experiment_config": config,
            "max_rounds": MAX_ROUNDS,
        }
        write_json(directory / "selection_lock.json", lock)
    print(f"[{summary['decision'].upper()}] {directory / 'experiment_report.json'}", flush=True)


def seen_pairs(spelling_dir: Path, tags_dir: Path) -> set[tuple[tuple[str, ...], tuple[str, ...]]]:
    eligible = {(row["para_id"], row["sent_idx"]) for row in load_train_rounds(tags_dir)}
    seen = set()
    for row in read_jsonl(spelling_dir / "train.jsonl"):
        if (row["para_id"], row.get("sent_idx", 0)) not in eligible:
            continue
        source = tokenize(row["text"])
        if row.get("noise_slots"):
            primary = {**row, "noise_slots": [{**slot, "gold_alts": None} for slot in row["noise_slots"]]}
            edits = [(start, stop, ref) for start, stop, refs in vsec_slots(primary, "keep") for ref in refs]
        else:
            edits = token_edits(source, tokenize(row["target"]))
        seen.update((tuple(source[start:stop]), ref) for start, stop, ref in edits if tuple(source[start:stop]) != ref)
    return seen


def claim_final(output: Path, lock_hash: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit(f"FINAL output already exists at {output}")
    claim = output.with_suffix(".started.json")
    try:
        with claim.open("x", encoding="utf-8") as stream:
            json.dump({"selection_lock_sha256": lock_hash, "started_at": datetime.now(timezone.utc).isoformat()}, stream)
    except FileExistsError:
        raise SystemExit(f"FINAL has already been started at {claim}") from None


def final(args) -> None:
    lock_path = args.experiment_dir / "selection_lock.json"
    lock = read_json(lock_path)
    if lock["decision"] != "go" or not lock["gates"]["gold_top5_min"] or not lock["gates"]["baseline_and_clean"]:
        raise SystemExit("FINAL requires a passing selection lock")
    if args.final_output.exists() or args.final_output.with_suffix(".started.json").exists():
        raise SystemExit("FINAL has already been started for this output")
    config = lock["experiment_config"]
    if lock["max_rounds"] != MAX_ROUNDS or config["bmd_revision"] != BMD_REVISION:
        raise SystemExit("Decoder or baseline revision changed since lock")
    if implementation_hashes() != config["implementation_sha256"]:
        raise SystemExit("Experiment code changed since lock")
    if config["scoring"] != {"device": args.device, "gector_batch": args.batch_size, "baseline_batch": args.baseline_batch_size}:
        raise SystemExit("Scoring runtime settings changed since lock")
    if input_hashes(args.spelling_dir, args.tags_dir) != config["inputs_sha256"]:
        raise SystemExit("Input snapshots changed since lock")
    checkpoint = args.experiment_dir / lock["checkpoint_dir"]
    if any(sha256(checkpoint / name) != digest for name, digest in lock["checkpoint_files_sha256"].items()):
        raise SystemExit("Checkpoint or tokenizer changed since lock")
    if sha256(args.final_data) != config["final_sha256"]:
        raise SystemExit("FINAL file does not match the locked checksum")

    thresholds = Thresholds(**lock["gector_tune"]["thresholds"])
    observed = observed_edit_tags(args.tags_dir) if thresholds.mask_zero_samples else None
    tagger, _ = load_tagger(checkpoint, args.device, args.batch_size, observed)
    corrector = Bmd1905Corrector(args.device, args.baseline_batch_size)
    seen = seen_pairs(args.spelling_dir, args.tags_dir)
    lock_hash = sha256(lock_path)
    claim_final(args.final_output, lock_hash)
    records = read_jsonl(args.final_data)
    if len(records) != 4670 or any(row["split"] != "final" or row["origin"] != "vsec" for row in records):
        raise RuntimeError("Expected the locked 4,670-record VSEC FINAL")
    pairs = [{**row, "target": rebuild_clean_text(row["text"], row["noise_slots"])} for row in records]
    scorer = VsecScorer(pairs)
    gector_predictions = tagger.decode(scorer.sentences, thresholds, MAX_ROUNDS)
    predictions, fallbacks = corrector.correct([row["text"] for row in records])
    write_json(args.final_output, {
        "split": "VSEC FINAL",
        "selection_lock_sha256": lock_hash,
        "final_sha256": config["final_sha256"],
        "gector_phobert_in_domain": scorer.score(gector_predictions, seen),
        "bmd1905_zero_shot": scorer.score([tokenize(text) for text in predictions], seen),
        "bmd1905_fallbacks": fallbacks,
    })
    print(f"[FINAL] {args.final_output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tags-dir", type=Path, default=Path("data/vi/generated/spelling_tags"))
    common.add_argument("--spelling-dir", type=Path, default=Path("data/vi/training/spelling_model"))
    common.add_argument("--experiment-dir", type=Path, required=True)
    common.add_argument("--device", default="cuda")
    common.add_argument("--batch-size", type=int, default=24)
    common.add_argument("--baseline-batch-size", type=int, default=8)
    common.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="phase", required=True)
    stages = commands.add_parser("tune", parents=[common])
    stages.add_argument("--model", default=DEFAULT_MODEL)
    stages.add_argument("--revision", default=PHOBERT_REVISION)
    stages.add_argument("--split-lock", type=Path, default=Path("data/vi/benchmarks/split_lock.json"))
    locked = commands.add_parser("final", parents=[common])
    locked.add_argument("--final-data", type=Path, required=True)
    locked.add_argument("--final-output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.baseline_batch_size) < 1:
        parser.error("threads and batch sizes must be positive")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.threads)
    (tune if args.phase == "tune" else final)(args)


if __name__ == "__main__":
    main()
