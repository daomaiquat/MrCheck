# Repository Guidelines

## Project Structure

MrCheck is a bilingual spelling and grammar correction project. `vi/` and `en/` organize language-specific data processing, models, and evaluation. `common/` is reserved for shared JSONL contracts and pipeline stages. `api/` and `scripts/` contain entry points. Language-specific utilities live in `scripts/vi/` and `scripts/en/`. Tests live in `tests/`. Datasets live in `data/vi/` and `data/en/`, selected reports in `reports/<lang>/`, and reusable model weights in Git-ignored `checkpoints/<lang>/`.

Use `STRUCTURE.md` for module ownership, `plan_v2.md` for shared contracts, and `docs/vi/spelling_model_architecture.md` for the Vietnamese GECToR trainer design. Store personal notebooks, upload bundles, and private data in Git-ignored `local/`. Long-running Kaggle bundles live in Git-ignored `kaggle/` and are rebuilt by `scripts/package_kaggle_bundle.py`.

## Development Commands

Run these commands from the repository root. Python 3.12 is verified locally. Install `requirements-week1.txt` in your virtual environment for CPU data checks.

- `python -m pytest -q tests/test_vi_data.py tests/test_gector_tags.py` runs the Vietnamese data and tag converter tests.
- `python -X utf8 -m vi.finetune.prepare_dataset --out-dir runs/vi/gector_data` prepares the sentence splits, per-round tags, vocabulary, and checksum manifest.
- `python -X utf8 -m vi.data.spelling_dataset` rebuilds the derived spelling pairs and grammar corpus copy. Use it when intentionally regenerating those inputs.

## Coding Style and Testing

Use four-space indentation, `snake_case` for Python functions and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow nearby type hints and open text data explicitly as UTF-8. Preserve the meaning of character offsets when normalizing text.

Name test files `test_*.py` and functions `test_<behavior>`. Use pytest fixtures such as `tmp_path` for file output. Cover changed behavior with small fixtures, including span boundaries, deterministic splits, and target reconstruction for converters.

## Data and Experiments

Preserve the checksums in `data/vi/benchmarks/split_lock.json`. Use train for weight updates, dev for checkpoint selection, and spelling select for threshold calibration and go/no-go. Reserve FINAL for the locked evaluation. Record seeds, checkpoint revisions, and thresholds in the run manifest. Store results under `runs/<lang>/` and keep checkpoints and newly generated large datasets out of commits.

Record every new or updated experiment result in `progress.md` before starting other work. Include the run path, evaluated split, key metrics, and decision.

## Long-Running Tasks and Kaggle Bundles

Any measurement or training expected to take more than about one hour locally is a long-running task: package it for Kaggle instead of burning the local CPU. Run `python -X utf8 scripts/package_kaggle_bundle.py` to build a self-contained bundle under Git-ignored `kaggle/<track>/<run>/` (zip + one-cell notebook + checksum manifest), attach the zip plus the required checkpoint dataset to a Kaggle notebook, and run the measurement there. The bundle must pin library versions, record sha256 for every bundled file, and record `expected_external` checksums for checkpoint files that stay in a separate Kaggle dataset; the notebook refuses to run when any input drifts from the locked checksums. Locally, keep only a `--limit` smoke to prove the bundle works, and take real numbers from the Kaggle output saved under `/kaggle/working`.

## Commits and Pull Requests

Follow recent scoped commit subjects, such as `feat(vi): export correction tags` and `fix(vi): preserve slot offsets`. Keep each PR focused, describe the behavior change, and include test results and any dataset or schema impact. Link relevant issues. For changes to `common/` or shared JSONL contracts, get cross-review from the other language branch and update Part I of `plan_v2.md` when the contract changes.
