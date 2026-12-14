"""Build a checksummed SELECT benchmark ZIP and a Colab or Kaggle notebook."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from vi.model_pool.contracts import DATA, ROOT, SNAPSHOTS, models, now, sha256

MANIFEST = "vi_select_bundle_manifest.json"


def notebook(platform="colab"):
    if platform not in {"colab", "kaggle"}:
        raise ValueError("Choose colab or kaggle")
    setup = '''from pathlib import Path
import hashlib, json, shutil, subprocess, sys

matches = list(Path('/kaggle/input').rglob('vi_select_bundle_manifest.json'))
assert len(matches) == 1, f'Attach exactly one SELECT Dataset; found {matches}'
source = matches[0].parent
manifest = json.loads(matches[0].read_text())
for name, expected in manifest['files_sha256'].items():
    path = (source / name).resolve()
    assert path.is_relative_to(source.resolve()), name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
work = Path('/kaggle/working/vi_select_workspace')
assert not work.exists(), 'Use a fresh session or a new workspace'
shutil.copytree(source, work)
print('Verified and copied:', work)
'''
    if platform == "colab":
        setup = '''from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib, json, subprocess, sys
from google.colab import files

# Upload the small source/data ZIP, not the 2 GB of checkpoint weights.
uploaded = files.upload()
assert len(uploaded) == 1, 'Upload exactly one vi_select_colab_bundle.zip'
work = Path('/content/vi_select_workspace')
assert not work.exists(), 'Use a fresh runtime or a new workspace'
with ZipFile(BytesIO(next(iter(uploaded.values())))) as archive:
    manifest = json.loads(archive.read('vi_select_bundle_manifest.json'))
    expected = set(manifest['files_sha256']) | {'vi_select_bundle_manifest.json'}
    assert len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected
    for name, digest in manifest['files_sha256'].items():
        path = (work / name).resolve()
        assert path.is_relative_to(work.resolve()), name
        data = archive.read(name)
        assert hashlib.sha256(data).hexdigest() == digest, name
    # Verify everything before writing any source file.
    for name in archive.namelist():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name))
print('Verified and extracted:', work)
'''
    setup += '''
import os

def stream(command, **kwargs):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, **kwargs) as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f'Command failed with exit code {code}: {command}')

# Do not mix pinned torch with the host's preinstalled torchvision/torchaudio.
env_dir = work.parent / 'vi_select_env'
assert not env_dir.exists(), 'Use a fresh environment directory'
trial = subprocess.run([sys.executable, '-m', 'venv', str(env_dir)], capture_output=True, text=True)
if trial.returncode:
    print(trial.stderr, flush=True)
    stream([sys.executable, '-m', 'pip', 'install', 'virtualenv'])
    stream([sys.executable, '-m', 'virtualenv', str(env_dir)])
py = str(env_dir / 'bin/python')
stream([py, '-m', 'pip', 'install', '-r', str(work / 'requirements-vi-select.txt')])
stream([py, '-c', 'import torch; from transformers import T5ForConditionalGeneration; '
                 'assert torch.cuda.is_available(), "Enable a GPU runtime"; '
                 'print("ISOLATED_ENV_READY", torch.__version__, torch.cuda.get_device_name(0))'])
'''
    run = '''result_dir = str(work.parent / 'vi_select_results')
env = dict(os.environ, TRANSFORMERS_VERBOSITY='error',
           HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONUNBUFFERED='1')
stream([py, '-u', '-X', 'utf8', '-m', 'scripts.run_vi_select_benchmark',
        '--full', '--device', 'cuda', '--dtype', 'float32', '--output', result_dir],
       cwd=work, env=env)
'''
    def cell(kind, text):
        result = {"cell_type": kind, "id": hashlib.sha256(text.encode()).hexdigest()[:12],
                  "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            result.update(execution_count=None, outputs=[])
        return result
    cells = [cell("markdown", "# SELECT — three frozen correction models\n"
            "Enable GPU and Internet. This notebook only opens SELECT, never FINAL.\n"
            "Check hashes, install pinned dependencies, then smoke six inputs before each full run.\n"),
            cell("code", setup), cell("code", run)]
    if platform == "colab":
        cells.append(cell("code", "# Download completed/partial artifacts even if a model failed.\n"
                          "files.download(result_dir + '.zip')\n"))
    return {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells}


def build(output, platform="colab"):
    output = Path(output)
    notebook_path = output.with_suffix(".ipynb")
    for path in (output, notebook_path):
        if path.exists():
            raise FileExistsError(path)
    for split, spec in SNAPSHOTS.items():
        for role in ("inputs", "gold"):
            if sha256(ROOT / DATA / f"{split}.{role}.jsonl") != spec[role]:
                raise ValueError(f"Wrong {split}.{role} snapshot")
    paths = [*sorted((ROOT / "vi/model_pool").glob("*.py")), ROOT / "vi/model_pool/models.json",
             *sorted((ROOT / "common").glob("*.py")), ROOT / "vi/__init__.py",
             ROOT / "vi/data/__init__.py", ROOT / "vi/data/schema.py", ROOT / "vi/data/gector_tags.py",
             ROOT / "vi/evaluation/__init__.py", ROOT / "vi/evaluation/slot_metrics.py",
             ROOT / "scripts/run_vi_select_benchmark.py",
             ROOT / "scripts/package_vi_select_bundle.py", ROOT / "requirements-vi-select.txt",
             ROOT / "docs/vi/model_pool_select_handoff.md", ROOT / "vi/SELECT_MODEL_BENCHMARK.md",
             *sorted((ROOT / DATA).glob("*.json*"))]
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
    files["vi_select_benchmark.ipynb"] = (json.dumps(notebook(platform), ensure_ascii=False, indent=2) + "\n").encode()
    manifest = {"kind": "vi-select-model-benchmark", "created_at": now(),
        "files_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()},
        "expected_external": [{"model_id": spec["model_id"], "revision": spec["revision"],
            "tokenizer_revision": spec["tokenizer_revision"], "files_sha256": spec["files_sha256"]}
            for spec in models().values()], "weights_included": False,
        "input_count": 1393, "platform": platform, "full_results": "not included; execute notebook on GPU"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
        archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    notebook_path.write_text(json.dumps(notebook(platform), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"bundle": str(output), "sha256": sha256(output), "files": len(files),
                      "notebook": str(notebook_path)}, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--platform", choices=("colab", "kaggle"), default="colab")
    args = parser.parse_args()
    build(args.output, args.platform)
