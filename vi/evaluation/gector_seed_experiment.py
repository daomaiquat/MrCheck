"""Compare baseline and VSEC-style training pairs on the locked SELECT split.

Train both variants with the same seeds and hyperparameters, choose the
checkpoint on dev, and calibrate each checkpoint against the same baseline.
Use prepared dataset directories and pass all experiment paths via the CLI.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import torch

from vi.evaluation.calibrate_gector import calibrate
from vi.evaluation.gector_experiment import (
    SELECT_SHA256,
    choose_decoder,
    dev_key,
    read_json,
    read_jsonl,
    sha256,
    top5,
    write_json,
)
from vi.finetune.train_gector import load_train_rounds

SEEDS = (42, 7)
EPOCHS = 10
PATIENCE = 3
MICRO_BATCH = 16
GRAD_ACCUM = 2


def train_once(config: str, seed: int, tags_dir: Path, spelling_dir: Path, trial: Path, device: str) -> None:
    """Train một (cấu hình, seed) — tham số khóa theo lượt đối chứng trừ seed và dữ liệu."""
    n_samples = len(load_train_rounds(tags_dir))
    cold_steps = ceil(n_samples / (MICRO_BATCH * GRAD_ACCUM))
    command = [
        sys.executable, "-B", "-X", "utf8", "-m", "vi.finetune.train_gector",
        "--tags-dir", str(tags_dir), "--spelling-dir", str(spelling_dir),
        "--out-dir", str(trial), "--device", device,
        "--max-steps", "0", "--epochs", str(EPOCHS),
        "--cold-steps", str(cold_steps),
        "--warmup-steps", "300", "--micro-batch", str(MICRO_BATCH),
        "--grad-accum", str(GRAD_ACCUM), "--tag-keep-weight", "0.5",
        "--early-stopping-patience", str(PATIENCE), "--seed", str(seed),
        "--no-count-guard",
    ]
    print(f"[TRAIN] {config} seed {seed}: {n_samples:,} mẫu, cold steps {cold_steps}", flush=True)
    subprocess.run(command, check=True)


def run_config(name: str, tags_dir: Path, spelling_dir: Path, experiment_dir: Path,
               device: str, batch_size: int, baseline: dict) -> dict:
    runs = []
    for seed in SEEDS:
        trial = experiment_dir / f"{name}_seed{seed}"
        manifest_path = trial / "manifest.json"
        if not manifest_path.exists():
            train_once(name, seed, tags_dir, spelling_dir, trial, device)
        manifest = read_json(manifest_path)
        report_path = trial / "select_calibration.json"
        if not report_path.exists():
            write_json(report_path, calibrate(trial, spelling_dir, tags_dir, device, batch_size))
        report = read_json(report_path)
        if report["select_sha256"] != SELECT_SHA256 or report["checkpoint_sha256"] != sha256(trial / "model.pt"):
            raise SystemExit(f"Calibration của {trial} không khớp checkpoint/SELECT")
        decoder = choose_decoder(report, baseline)
        runs.append({
            "seed": seed,
            "best_epoch": manifest["checkpoint"]["best_epoch"],
            "dev_vsec_edit_f1": dev_key(manifest)[0],
            "gold_top5_non_keep": top5(report),
            "best_select_f1": decoder["select"] if decoder else None,
            "wiki_clean_changed": decoder["wiki_clean_dev"]["n_changed"] if decoder else None,
            "thresholds": decoder["thresholds"] if decoder else None,
        })
        print(f"[RUN] {name} seed {seed}: dev F1 {runs[-1]['dev_vsec_edit_f1']:.4f} | "
              f"SELECT {json.dumps(runs[-1]['best_select_f1'])}", flush=True)
    metrics = [run["best_select_f1"]["f1"] for run in runs if run["best_select_f1"]]
    summary = {
        "runs": runs,
        "select_f1_mean": sum(metrics) / max(len(metrics), 1),
        "select_f1_spread": max(metrics) - min(metrics) if len(metrics) > 1 else 0.0,
        "n_passing_guard": len(metrics),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Thí nghiệm 2 cấu hình × 2 seed")
    parser.add_argument("--baseline-tags", type=Path, default=Path("data/vi/generated/spelling_tags"))
    parser.add_argument("--baseline-spelling", type=Path, default=Path("data/vi/training/spelling_model"))
    parser.add_argument("--vsecstyle-tags", type=Path, required=True)
    parser.add_argument("--vsecstyle-spelling", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True,
                        help="bmd1905_select.json của lượt khóa (cùng SELECT, cùng revision)")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch-size và threads phải dương")
    torch.set_num_threads(args.threads)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA không khả dụng")

    baseline = read_json(args.baseline_report)
    if baseline.get("select_sha256") != SELECT_SHA256:
        raise SystemExit("baseline-report không khớp snapshot SELECT đã khóa")
    for spelling_dir in (args.baseline_spelling, args.vsecstyle_spelling):
        if sha256(spelling_dir / "select.jsonl") != SELECT_SHA256:
            raise SystemExit(f"SELECT của {spelling_dir} không phải bản đã khóa")
    select_rows = read_jsonl(args.baseline_spelling / "select.jsonl")
    if len(select_rows) != 1393:
        raise SystemExit("SELECT phải có đúng 1.393 câu")

    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, tags_dir, spelling_dir in (
        ("baseline", args.baseline_tags, args.baseline_spelling),
        ("vsecstyle", args.vsecstyle_tags, args.vsecstyle_spelling),
    ):
        results[name] = run_config(name, tags_dir, spelling_dir, args.experiment_dir, args.device, args.batch_size, baseline)
        print(f"[SUMMARY] {name}: mean F1 SELECT {results[name]['select_f1_mean']:.4f} "
              f"(spread {results[name]['select_f1_spread']:.4f}, {results[name]['n_passing_guard']}/{len(SEEDS)} qua guard)", flush=True)

    base_mean = results["baseline"]["select_f1_mean"]
    noise_mean = results["vsecstyle"]["select_f1_mean"]
    report = {
        "run": "gector_seed_experiment",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "tag_keep_weight": 0.5,
        "baseline_report": str(args.baseline_report),
        "select_sha256": SELECT_SHA256,
        "configs": results,
        "delta_select_f1": noise_mean - base_mean,
    }
    write_json(args.experiment_dir / "seed_experiment_report.json", report)
    print(f"[REPORT] {args.experiment_dir / 'seed_experiment_report.json'}", flush=True)
    print(json.dumps({"baseline": round(base_mean, 4), "vsecstyle": round(noise_mean, 4),
                      "delta": round(noise_mean - base_mean, 4)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
