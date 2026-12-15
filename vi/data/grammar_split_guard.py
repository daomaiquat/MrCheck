"""Input guardrails shared by the Vietnamese grammar experiments."""

import re
from pathlib import Path


def check_experiment_path(path: str | Path) -> None:
    for variant in (Path(path), Path(path).resolve()):
        lowered = str(variant).casefold()
        if re.search(r"(^|[/\\_.-])(?:final|locked|holdout|hold[_-]out)(?=$|[/\\_.-])", lowered):
            raise ValueError(f"Refusing to use FINAL/locked/hold-out input: {path}")


def is_holdout_template(template: str) -> bool:
    return bool(re.match(r"^G[45](?:$|[_-])", template.strip(), re.IGNORECASE))
