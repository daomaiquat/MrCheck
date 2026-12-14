"""Run the frozen benchmark in fresh subprocesses on Colab/Kaggle GPU."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from vi.model_pool.contracts import DATA, models, write_json


def run_command(args):
    subprocess.run([sys.executable, "-X", "utf8", "-m", "vi.model_pool", *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--models", nargs="+", choices=sorted(models()), default=list(models()))
    parser.add_argument("--local-model-root", type=Path)
    parser.add_argument("--full", action="store_true", help="After format smoke, run all 1,393 IDs")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Choose each model once")
    if args.full and not args.device.startswith("cuda"):
        parser.error("Full multi-model run requires GPU; local CPU is for smoke only")
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; enable a Colab/Kaggle GPU accelerator")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a fresh benchmark output directory")
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "split": "select",
               "requested_full": args.full, "models": {}}
    try:
        for key in args.models:
            spec = models()[key]
            entry = {"model_id": spec["model_id"], "smoke": None, "full": None, "error": None}
            summary["models"][key] = entry
            try:
                for phase, limit in [("smoke", 6)] + ([("main", 0)] if args.full else []):
                    run = out / key / phase / "seed7"
                    command = ["predict", "--model", key, "--inputs", str(DATA / "select.inputs.jsonl"),
                        "--output", str(run), "--limit", str(limit), "--device", args.device,
                        "--dtype", args.dtype]
                    if args.local_model_root:
                        command += ["--local-model", str(args.local_model_root / spec["model_id"].replace("/", "--"))]
                    run_command(command)
                    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
                    run_command(["score", "--run", str(run), "--gold", str(DATA / "select.gold.jsonl")])
                    entry["smoke" if limit else "full"] = json.loads(
                        (run / "select.report.json").read_text(encoding="utf-8"))
                    # Gate only execution/format, never SELECT quality or gold metrics.
                    if limit and (manifest["counts"].get("ok") != 6 or manifest["counts"].get("hit_output_cap")):
                        raise RuntimeError("Smoke contains runtime/length/empty/cap events; review before full inference")
            except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                print(f"{key}: {entry['error']}", flush=True)
            write_json(out / "summary.json", summary)
    finally:
        # Preserve completed and partial artifacts even if one model fails.
        write_json(out / "summary.json", summary)
        archive = out.with_suffix(".zip")
        if archive.exists():
            raise FileExistsError(archive)
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(out).as_posix())
        print(f"Artifacts: {archive}", flush=True)
    if any(v["error"] for v in summary["models"].values()):
        raise SystemExit("One or more models failed; see summary.json. No fake zero scores were assigned.")


if __name__ == "__main__":
    main()
