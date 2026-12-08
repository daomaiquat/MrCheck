import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.jsonl import read_jsonl
from common.schema import CandidateRecord


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "final"], default="tune")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "en" / "baseline")
    args = parser.parse_args()

    path = args.run_dir / f"{args.split}.scored_candidates.jsonl"
    records = read_jsonl(path, CandidateRecord)

    groups = defaultdict(list)
    for record in records:
        groups[(record.para_id, record.sent_id)].append(record)

    deltas = []

    for candidates in list(groups.values())[:args.limit]:
        original = next(
            (c for c in candidates if c.gen_source == "original"),
            None,
        )
        if original is None:
            continue

        for candidate in candidates:
            if candidate.gen_source == "original":
                continue
            if candidate.logp_tok is None or original.logp_tok is None:
                continue
            deltas.append(candidate.logp_tok - original.logp_tok)

    if not deltas:
        print("No scored candidates found. Run selection/scoring first.")
        return

    deltas.sort()
    print(f"Scored candidates: {len(deltas)}")
    for q in [0, 10, 25, 50, 75, 90, 100]:
        index = round((len(deltas) - 1) * q / 100)
        print(f"P{q}: {deltas[index]:.6f}")


if __name__ == "__main__":
    main()
