import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from common.schema import StrictModel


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