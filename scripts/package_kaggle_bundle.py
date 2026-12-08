"""Đóng gói việc chạy lâu thành bundle Kaggle: zip + notebook + manifest.

Quy ước AGENTS.md: tác vụ đo/train dự kiến chạy lâu (thời gian lượt CPU lớn)
thì **tự đóng gói** thành bundle dưới `kaggle/` (Git-ignored) và chạy trên
Kaggle. Bundle gồm:

- ``<tên>.zip`` — code (`vi/`, `common/`), test nhanh, dữ liệu nhỏ kèm theo,
  requirements ghim phiên bản, manifest ``<tên>_bundle.json`` ghi sha256 mọi
  file trong zip + ``expected_external`` (checksum của checkpoint nằm ở
  dataset Kaggle riêng, ngoài zip);
- ``<tên>.ipynb`` — notebook một ô kiểu `local/kaggle/gector/seeds_v1`: tìm
  zip trong input, giải nén, đối chiếu toàn bộ checksum, dựng lại dữ liệu
  sinh được (kho âm tiết), chạy lượt đo trên GPU rồi lưu báo cáo vào
  ``/kaggle/working``.

Script từ chối đóng gói khi dữ liệu/checkpoint lệch khóa sha256 đang có.

Chạy (từ gốc repo):
    python -X utf8 scripts/package_kaggle_bundle.py --bundle slot_selection
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ZIP_NAME = "mrcheck_slot_selection.zip"
BUNDLE_JSON = "slot_selection_bundle.json"
NOTEBOOK_NAME = "slot-selection.ipynb"
LOCK_PATH = Path("checkpoints/vi/gector_followup/selection_lock.json")

CODE_TREES = ("vi", "common")
TESTS = (
    "tests/test_gector_tags.py",
    "tests/test_slot_selection.py",
    "tests/test_verify_gector_wrapper.py",
)
DATA_FILES = (
    "data/vi/training/spelling_model/train.jsonl",
    "data/vi/training/spelling_model/dev.jsonl",
    "data/vi/training/spelling_model/select.jsonl",
    "data/vi/raw/wiki_expansion_train.jsonl",
    "data/vi/raw/vilexnorm/train.csv",
    "runs/vi/gector_select_diagnosis/select_error_analysis.json",
)
PINS = {"transformers": "5.14.1", "sentencepiece": None, "protobuf": None,
        "requests": None, "pytest": None}

# Tham số lượt đo — notebook Kaggle chạy đúng cấu hình này (chỉ khác device).
SLOT_ARGS = ["--threads", "4", "--batch-size", "24", "--mlm-batch", "128",
             "--pll-batch", "192", "--bart-batch", "16",
             "--weights", "0,0.5,1,2,4,8",
             "--margins", "0,0.25,0.5,0.75,1,1.5,2"]


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_files() -> list[str]:
    files = []
    for tree in CODE_TREES:
        files.extend(str(p.relative_to(ROOT)).replace("\\", "/")
                     for p in sorted((ROOT / tree).rglob("*.py"))
                     if "__pycache__" not in p.parts)
    files.extend(TESTS)
    files.extend(DATA_FILES)
    for name in files:
        if not (ROOT / name).is_file():
            raise SystemExit(f"Bundle thiếu file: {name}")
    return sorted(set(files))


def locked_external() -> dict[str, str]:
    """Checksum kỳ vọng của dataset checkpoint (ngoài zip), lấy từ selection lock."""
    lock = json.loads((ROOT / LOCK_PATH).read_text(encoding="utf-8"))
    external = dict(lock["checkpoint_files_sha256"])
    external["selection_lock.json"] = sha256_of(ROOT / LOCK_PATH)
    for name, digest in lock["experiment_config"]["inputs_sha256"].items():
        kind, filename = name.split("/", 1)
        if kind == "spelling":
            path = ROOT / "data/vi/training/spelling_model" / filename
            actual = sha256_of(path)
            if actual != digest:
                raise SystemExit(f"Spelling snapshot lệch khóa: {filename}")
    return external


def build(out_dir: Path) -> dict:
    files = bundle_files()
    external = locked_external()
    manifest = {
        "bundle": "slot_selection",
        "purpose": "Việc 1 progress.md — tầng chọn mức slot tuyến tính trên SELECT + "
                   "Bước 0 tái lập wrapper 482/290/1185",
        "files": {name: sha256_of(ROOT / name) for name in files},
        "expected_external": external,
        "config": {
            "device": "cuda",
            "slot_selection_args": SLOT_ARGS,
            "output": "/kaggle/working/slot_selection_select.json",
            "wrapper_report": "/kaggle/working/verify_wrapper/report.json",
            "baseline_guard": {"tp": 482, "fp": 290, "fn": 1185},
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / BUNDLE_JSON).write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    zip_path = out_dir / ZIP_NAME
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
        archive.write(out_dir / BUNDLE_JSON, BUNDLE_JSON)
    with ZipFile(zip_path) as archive:
        bad = archive.testzip()
        assert bad is None, f"zip hỏng: {bad}"
        assert set(archive.namelist()) == set([*files, BUNDLE_JSON])
    write_notebook(out_dir)
    write_readme(out_dir, manifest)
    return {"zip": str(zip_path), "zip_sha256": sha256_of(zip_path),
            "n_files": len(files), "bytes": zip_path.stat().st_size,
            "external": sorted(external)}


NOTEBOOK = {
 "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": []}],
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                             "name": "python3"},
              "language_info": {"name": "python", "version": "3.11"}},
 "nbformat": 4, "nbformat_minor": 5,
}

NOTEBOOK_SRC = '''from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, os, shlex, shutil, subprocess, sys

import torch

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DEVICE = "cuda"

assert torch.cuda.is_available(), "Enable a GPU accelerator in Kaggle Notebook settings."

# 1) Bundle: giải nén và đối chiếu toàn bộ checksum.
archives = list(INPUT.rglob("mrcheck_slot_selection.zip"))
assert len(archives) == 1, "Attach mrcheck_slot_selection.zip (narrow INPUT if needed)."
ROOT = WORK / "mrcheck_slot_selection"
with ZipFile(archives[0]) as archive:
    archive.extractall(ROOT)
meta = json.loads((ROOT / "slot_selection_bundle.json").read_text(encoding="utf-8"))
for relative, checksum in meta["files"].items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == checksum, \\
        f"Bundle file drifted: {relative}"

# 2) Checkpoint (dataset riêng, ngoài zip): copy sang WORK vì input chỉ-đọc.
locks = [p for p in INPUT.rglob("selection_lock.json") if p.parent != ROOT]
assert len(locks) == 1, "Attach the keep_0p5 checkpoint dataset (selection_lock.json + model.pt)."
CHECKPOINT = WORK / "keep_0p5"
shutil.copytree(locks[0].parent, CHECKPOINT, dirs_exist_ok=True)
for relative, checksum in meta["expected_external"].items():
    path = CHECKPOINT / relative
    assert path.is_file(), f"Checkpoint dataset missing: {relative}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum, \\
        f"Checkpoint drifted vs selection lock: {relative}"

# 3) Thư viện ghim theo bundle.
deps = []
for package, pin in {"transformers": "5.14.1", "requests": None,
                     "sentencepiece": None, "protobuf": None, "pytest": None}.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = None
    if installed is None or (pin and installed != pin):
        deps.append(f"{package}=={pin}" if pin else package)
if deps:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])

os.environ.setdefault("HF_HOME", "/tmp/mrcheck_hf")
os.chdir(ROOT)
print(f"GPU {torch.cuda.get_device_name(0)} | bundle {ROOT}")

# 4) Kho âm tiết (sinh lại; mọi nguồn nằm trong bundle + checkpoint).
subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "vi.data.syllable_inventory",
                "--vocab", str(CHECKPOINT / "vocab.txt")], check=True)

# 5) Test nhanh của bundle.
subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-q",
                "tests/test_slot_selection.py", "tests/test_verify_gector_wrapper.py"],
               check=True)

# 6) Bước 0 — wrapper tái lập 482 TP / 290 FP / 1.185 FN trên GPU này.
subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "vi.evaluation.verify_gector_wrapper",
                "--checkpoint-dir", str(CHECKPOINT),
                "--selection-lock", str(CHECKPOINT / "selection_lock.json"),
                "--work-dir", str(WORK / "verify_wrapper"),
                "--device", DEVICE, "--threads", "4", "--force"], check=True)

# 7) Việc 1 — tầng chọn mức slot, quét w1/margin + guardrail + 2 ablation.
command = [sys.executable, "-B", "-X", "utf8", "-m", "vi.evaluation.slot_selection",
           "--checkpoint-dir", str(CHECKPOINT),
           "--selection-lock", str(CHECKPOINT / "selection_lock.json"),
           "--output", str(WORK / "slot_selection_select.json"),
           "--device", DEVICE]
command += meta["config"]["slot_selection_args"]
subprocess.run(command, check=True)

report = json.loads((WORK / "slot_selection_select.json").read_text(encoding="utf-8"))
print(json.dumps({k: report["chosen"][k] for k in ("w1", "margin", "select", "wiki_clean_changed",
                                                  "beats_locked_f1", "beats_bmd1905_f1")},
                 ensure_ascii=False, indent=1))
print("REPORT", WORK / "slot_selection_select.json")
'''


def write_notebook(out_dir: Path) -> None:
    notebook = json.loads(json.dumps(NOTEBOOK))
    notebook["cells"][0]["source"] = NOTEBOOK_SRC.splitlines(keepends=True)
    (out_dir / NOTEBOOK_NAME).write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                                         encoding="utf-8")


def write_readme(out_dir: Path, manifest: dict) -> None:
    lines = [
        "# Tầng chọn mức slot trên SELECT — bundle Kaggle (Việc 1 + Bước 0)",
        "",
        "Mục đích: chạy lại lượt đo dài (~2,5–3 giờ CPU cục bộ) trên GPU Kaggle ",
        "(~30–45 phút), đúng checkpoint và SELECT đã khóa.",
        "",
        "## Gói gồm",
        "",
        f"- `{ZIP_NAME}` — code `vi/`, `common/`, test nhanh, dữ liệu nhỏ (spelling",
        "  SELECT/DEV/train, wiki_expansion, ViLexNorm train, phân tích slot),",
        f"  manifest `{BUNDLE_JSON}` (sha256 mọi file + checksum kỳ vọng checkpoint).",
        f"- `{NOTEBOOK_NAME}` — notebook một ô: giải nén, đối chiếu checksum, dựng kho",
        "  âm tiết, chạy test, chạy Bước 0 (wrapper tái lập 482/290/1185) rồi chạy",
        "  tầng chọn, lưu `/kaggle/working/slot_selection_select.json`.",
        "",
        "## Input cần gắn trên Kaggle",
        "",
        "1. Bundle zip này (upload làm Dataset riêng tư).",
        "2. Dataset checkpoint `keep_0p5`: `selection_lock.json` nằm cùng",
        "   " + ", ".join(f"`{name}`" for name in manifest["expected_external"]) + ".",
        "",
        "## Chạy",
        "",
        "Notebook bật Internet (tải PhoBERT/BARTpho ghim revision), chọn GPU. Script",
        "từ chối chạy nếu SELECT/checkpoint lệch checksum khóa hoặc decoder lệch",
        "482/290/1185 — mọi so sánh sau đó mới có nghĩa.",
        "",
        "## Cấu hình lượt đo",
        "",
        "```",
        "python -X utf8 -m vi.evaluation.slot_selection --device cuda " + " ".join(SLOT_ARGS),
        "```",
        "",
        "Đầu ra: `slot_selection_select.json` (grid w1/margin, guardrail câu sạch,",
        "2 ablation I.7, recall theo bucket) và `verify_wrapper/report.json` (Bước 0).",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", choices=["slot_selection"], default="slot_selection")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("kaggle/gector/slot_selection"))
    args = parser.parse_args()
    result = build(ROOT / args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"[BUNDLE] {ROOT / args.out_dir / ZIP_NAME}")


if __name__ == "__main__":
    main()
