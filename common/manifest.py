"""Run provenance, content hashes, and installed dependency revisions."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from typing import Any, Literal

from pydantic import Field

from common.schema import StrictModel


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def make_manifest(*, run, seed, inputs, config, models=None):
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True)
        return result.stdout if result.returncode == 0 else b""
    packages = {}
    for name in ("requests", "pytest", "torch", "transformers", "sentence-transformers",
                 "huggingface-hub", "tokenizers", "sentencepiece", "fasttext-wheel", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    artifact_hashes = {}
    for model in (models or {}).values():
        model_path = Path(model.get("path", ""))
        if model.get("path") and model_path.is_dir():
            artifact_hashes[str(model_path)] = {
                p.relative_to(model_path).as_posix(): file_sha256(p)
                for p in sorted(model_path.rglob("*"))
                if p.is_file() and ".cache" not in p.parts
                and p.suffix in {".bin", ".safetensors", ".model", ".txt", ".json", ".codes"}}
    return {"schema_version": "I.3", "run": run, "seed": seed,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_revision": git("rev-parse", "HEAD").decode().strip(),
            "pipeline_dirty": bool(git("status", "--porcelain")),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD")).hexdigest(),
            "pipeline_sources": {p.relative_to(root).as_posix(): file_sha256(p)
                                 for folder in ("common", "vi", "scripts")
                                 for p in sorted((root / folder).rglob("*.py"))},
            "python": platform.python_version(), "libraries": packages,
            "models": models or {}, "model_artifact_hashes": artifact_hashes, "config": config,
            "inputs": {str(p): file_sha256(p) for p in inputs}}


class ExperimentManifest(StrictModel):
    schema_version: str = "1.0"
    experiment_id: str = Field(min_length=1)
    language: Literal["vi", "en"]
    split: Literal["tune", "final"]
    seed: int

    model_revisions: dict[str, str] = Field(default_factory=dict)
    pipeline_revision: str = Field(min_length=1)

    generation_config: dict[str, Any] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    paths: dict[str, str] = Field(default_factory=dict)
    package_versions: dict[str, str] = Field(default_factory=dict)


def save_manifest(manifest: ExperimentManifest, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def load_manifest(path: str | Path) -> ExperimentManifest:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentManifest.model_validate(data)
