import json

import pytest
from pydantic import ValidationError

from common.manifest import (
    ExperimentManifest,
    load_manifest,
    save_manifest,
)


@pytest.fixture
def manifest():
    return ExperimentManifest(
        experiment_id="en-test-001",
        language="en",
        split="tune",
        seed=42,
        model_revisions={"t5": "revision-1"},
        pipeline_revision="abc123",
        generation_config={"num_beams": 5, "num_return_sequences": 3},
        weights={"logp": 1.0, "pll": 0.0},
        thresholds={"similarity": 0.7},
        paths={"output": "outputs/test"},
        package_versions={"torch": "2.14.1"},
    )


def test_manifest_creation(manifest):
    assert manifest.experiment_id == "en-test-001"
    assert manifest.language == "en"
    assert manifest.seed == 42


def test_default_fields():
    manifest = ExperimentManifest(
        experiment_id="test",
        language="vi",
        split="final",
        seed=42,
        pipeline_revision="abc123",
    )

    assert manifest.model_revisions == {}
    assert manifest.generation_config == {}
    assert manifest.weights == {}
    assert manifest.thresholds == {}
    assert manifest.paths == {}
    assert manifest.package_versions == {}


def test_save_and_load_manifest(tmp_path, manifest):
    path = tmp_path / "nested" / "manifest.json"

    save_manifest(manifest, path)
    loaded = load_manifest(path)

    assert loaded == manifest


def test_saved_manifest_is_valid_json(tmp_path, manifest):
    path = tmp_path / "manifest.json"

    save_manifest(manifest, path)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["experiment_id"] == "en-test-001"
    assert data["generation_config"]["num_beams"] == 5


def test_save_overwrites_existing_manifest(tmp_path, manifest):
    path = tmp_path / "manifest.json"

    save_manifest(manifest, path)

    updated = manifest.model_copy(update={"seed": 123})
    save_manifest(updated, path)

    loaded = load_manifest(path)
    assert loaded.seed == 123


def test_invalid_language():
    with pytest.raises(ValidationError):
        ExperimentManifest(
            experiment_id="test",
            language="fr",
            split="tune",
            seed=42,
            pipeline_revision="abc123",
        )


def test_invalid_split():
    with pytest.raises(ValidationError):
        ExperimentManifest(
            experiment_id="test",
            language="en",
            split="test",
            seed=42,
            pipeline_revision="abc123",
        )


def test_missing_pipeline_revision():
    with pytest.raises(ValidationError):
        ExperimentManifest(
            experiment_id="test",
            language="en",
            split="tune",
            seed=42,
        )


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.json")


def test_load_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_manifest(path)