"""Audit inference-bundle integrity separately from legacy FINAL reproducibility.

Reads files only. Never calls inference, modifies a lock, or claims a FINAL run.
"""
import argparse
import json
from pathlib import Path
from common.manifest import file_sha256, write_json

LEGACY_CODE = (
    "vi/data/__init__.py", "vi/data/gector_tags.py", "vi/data/spelling_dataset.py",
    "vi/finetune/train_gector.py", "vi/evaluation/calibrate_gector.py", "vi/evaluation/slot_metrics.py",
    "vi/evaluation/gector_experiment.py", "vi/candidate_generators/bmd1905_generator.py")


def audit_bundle(bundle, selection_lock=None):
    bundle = Path(bundle)
    source = json.loads((bundle / "source_manifest.json").read_text(encoding="utf-8"))
    decoder = json.loads((bundle / "checkpoint/keep_0p5/decoder.json").read_text(encoding="utf-8"))
    code = {name: (bundle / name).is_file() and file_sha256(bundle / name) == expected
            for name, expected in source["source_sha256"].items()}
    checkpoint = {name: (bundle / "checkpoint/keep_0p5" / name).is_file()
                  and file_sha256(bundle / "checkpoint/keep_0p5" / name) == expected
                  for name, expected in decoder["checkpoint_files_sha256"].items()}
    demo = json.loads((bundle / "demo/manifest.json").read_text(encoding="utf-8"))
    demo_hashes = {name: file_sha256(bundle / "demo" / name) == expected
                   for name, expected in demo["files_sha256"].items()}
    lock_path = Path(selection_lock) if selection_lock else bundle / "selection_lock.json"
    legacy = {"selection_lock_present": lock_path.is_file(),
              "code_files_present": [p for p in LEGACY_CODE if (bundle / p).is_file()],
              "code_files_missing": [p for p in LEGACY_CODE if not (bundle / p).is_file()],
              "runtime_required_by_demo": demo["runtime"],
              "status": "not_reproduced"}
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        legacy["selection_lock_hash_matches_decoder"] = file_sha256(lock_path) == decoder["selection_lock_sha256"]
        expected = lock["experiment_config"]["implementation_sha256"]
        legacy["code_hashes_match_legacy_lock"] = {
            p: (bundle / p).is_file() and file_sha256(bundle / p) == digest for p, digest in expected.items()}
    return {"inference_bundle_valid": all(code.values()) and all(checkpoint.values()) and all(demo_hashes.values()),
            "bundle_code_hashes": code, "checkpoint_hashes": checkpoint,
            "demo_hashes": demo_hashes, "legacy_FINAL": legacy,
            "decision": "Use inference bundle for TUNE integration; original lock, full original source, "
                        "locked data and scoring runtime are required to reproduce legacy FINAL. "
                        "Do not replace or relax old checksums."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--selection-lock")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = audit_bundle(args.bundle, args.selection_lock)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
