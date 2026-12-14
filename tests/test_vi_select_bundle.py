"""The Colab/Kaggle package must be self-contained without weights or FINAL data."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts import package_vi_select_bundle as package
from vi.model_pool import contracts


def test_package_hashes_notebook_and_isolated_imports(tmp_path, monkeypatch):
    source = contracts.ROOT
    root = tmp_path / "source"
    paths = [*source.joinpath("common").glob("*.py"),
             *source.joinpath("vi/model_pool").glob("*.py"),
             source / "vi/model_pool/models.json"]
    for name in ("vi/__init__.py", "vi/data/__init__.py", "vi/data/schema.py",
                 "vi/data/gector_tags.py", "vi/evaluation/__init__.py", "vi/evaluation/slot_metrics.py",
                 "scripts/run_vi_select_benchmark.py", "scripts/package_vi_select_bundle.py",
                 "requirements-vi-select.txt", "docs/vi/model_pool_select_handoff.md",
                 "vi/SELECT_MODEL_BENCHMARK.md"):
        paths.append(source / name)
    for path in paths:
        target = root / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for split in ("select", "dev"):
        for kind in ("inputs", "gold"):
            target = root / contracts.DATA / f"{split}.{kind}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('{"fixture":true}\n', encoding="utf-8")
            monkeypatch.setitem(package.SNAPSHOTS[split], kind, contracts.sha256(target))
    monkeypatch.setattr(package, "ROOT", root)
    output = tmp_path / "bundle.zip"
    package.build(output)
    unpacked = tmp_path / "unpacked"
    with ZipFile(output) as z:
        manifest = json.loads(z.read(package.MANIFEST))
        assert manifest["weights_included"] is False
        assert len(manifest["expected_external"]) == 3
        assert not any("final." in name.lower() or name.endswith(".safetensors") for name in z.namelist())
        for name, digest in manifest["files_sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        notebook = json.loads(z.read("vi_select_benchmark.ipynb"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
        z.extractall(unpacked)
    result = subprocess.run([sys.executable, "-c",
        "from vi.model_pool.evaluate import score_rows; from scripts.run_vi_select_benchmark import main; print('ok')"],
        cwd=unpacked, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    with pytest.raises(FileExistsError):
        package.build(output)


def test_full_orchestration_rejects_cpu_before_creating_output(tmp_path):
    output = tmp_path / "cpu_full"
    result = subprocess.run([sys.executable, "-m", "scripts.run_vi_select_benchmark",
        "--full", "--device", "cpu", "--output", str(output)],
        cwd=contracts.ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "requires GPU" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("platform", ["colab", "kaggle"])
def test_notebook_code_compiles_for_each_platform(platform):
    for cell in package.notebook(platform)["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
