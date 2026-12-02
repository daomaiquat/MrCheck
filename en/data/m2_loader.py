from dataclasses import dataclass
from pathlib import Path


@dataclass
class M2Edit:
    start: int
    end: int
    error_type: str
    correction: str
    required: str
    comment: str
    annotator_id: str


@dataclass
class M2Example:
    source: str
    edits: list[M2Edit]


class M2Loader:
    def load(self, path: str | Path) -> list[M2Example]:
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            return self.parse(file.read())

    def parse(self, content: str) -> list[M2Example]:
        if not isinstance(content, str):
            raise TypeError("content must be a string")

        examples = []
        source = None
        edits = []

        def save_example():
            if source is not None:
                examples.append(
                    M2Example(
                        source=source,
                        edits=list(edits),
                    )
                )

        for line in content.splitlines():
            line = line.strip()

            if not line:
                save_example()
                source = None
                edits = []
                continue

            if line.startswith("S "):
                save_example()
                source = line[2:]
                edits = []
                continue

            if line.startswith("A "):
                if source is None:
                    raise ValueError("Annotation found before sentence")

                parts = line[2:].split("|||")

                if len(parts) != 6:
                    raise ValueError(f"Invalid M2 annotation: {line}")

                span = parts[0].split()

                if len(span) != 2:
                    raise ValueError(f"Invalid annotation span: {line}")

                try:
                    start, end = map(int, span)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid annotation span: {line}"
                    ) from exc

                is_noop = parts[1] == "noop" and start == -1 and end == -1

                if not is_noop and (start < 0 or end < start):
                    raise ValueError(f"Invalid annotation span: {line}")

                edits.append(
                    M2Edit(
                        start=start,
                        end=end,
                        error_type=parts[1],
                        correction=parts[2],
                        required=parts[3],
                        comment=parts[4],
                        annotator_id=parts[5],
                    )
                )

        save_example()

        return examples