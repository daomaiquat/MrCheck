"""Steps 4/5: independent BMD generation, bounded pools, then gold-only oracle.

python -X utf8 -m vi.spelling_e2e.build_pools --local-proposals <step3>/select_proposals.jsonl --limit 6 --offline
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from common.manifest import file_sha256, write_json
from vi.candidate_generators.bmd1905_generator import BMD_MODEL, BMD_REVISION, Bmd1905Generator
from vi.spelling_e2e.beam_branch import analyze_beam
from vi.spelling_e2e.bounded_pool import RANKINGS, RANKING_CONFIG, WholeBeam, build_bounded_pool, resize_shortlist
from vi.spelling_e2e.edit_ops import EditGroup, EditOp, Evidence, apply_edits
from vi.spelling_e2e.pool import merge_groups
from vi.spelling_e2e.prepare_data import DEFAULT_OUTPUT, check_hash, read_jsonl, write_jsonl


def identity(row):
    return row["para_id"], row["sent_idx"]


def edit_from_dict(record, sent_id):
    if record.get("sent_id", sent_id) != sent_id:
        raise ValueError("Proposal edit sent_id differs from sentence")
    return EditOp(sent_id, record["start"], record["end"], record["before"], record["replacement"],
                  tuple(record.get("sources", ())), tuple(Evidence(**e) for e in record.get("evidence", ())))


def indexed(rows):
    result = {identity(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate sentence identities")
    return result


def generate_sentence(row, positions, decoded, *, beam_width=16, ranking="spelling_v2"):
    """Text/IDs/proposals only. No scorer or target is accessible here."""
    text, sent_id = row["text"], row["sent_idx"]
    local, ranks = [], {}
    variants = []
    # Use the same final local top-k that Step 3 exported, preserving its budget.
    for position in positions:
        for rank, record in enumerate(position.get("rule_copy_mlm", ())):
            edit = edit_from_dict(record, sent_id)
            local.append(EditGroup((edit,)))
            key = (sent_id, *edit.key)
            ranks[key] = min(ranks.get(key, rank), rank)
    local = merge_groups(local)
    bmd, whole, beams = [], [], []
    for beam in decoded["beams"]:
        record = analyze_beam(sent_id, text, beam)
        beams.append(record)
        groups = [EditGroup(tuple(edit_from_dict(e, sent_id) for e in g["edits"])) for g in record["groups"]]
        bmd.extend(groups)
        for group in groups:
            for edit in group.edits:
                key = (sent_id, *edit.key)
                ranks[key] = min(ranks.get(key, beam["rank"]), beam["rank"])
        if record["structurally_valid"]:
            edits = tuple(e for g in groups for e in g.edits)
            if not record["rebuilds_beam"]:
                # Whole-sentence fallback only. This edit is never fed to composition.
                edits = (EditOp(sent_id, 0, len(text), text, beam["text"], ("bmd1905",)),)
            whole.append(WholeBeam(beam["text"], edits, beam["rank"], tuple(record["content_flags"])))
    for group in [*local, *bmd]:
        variants.append({"text": apply_edits(text, group.edits), "sources": group.sources,
                         "group_key": group.key})
    local_pool = build_bounded_pool(sent_id, text, local, beam_width=beam_width, ranks=ranks, ranking=ranking)
    pool8 = build_bounded_pool(sent_id, text, [*local, *bmd], whole, beam_width=beam_width,
                               top_k=8, ranks=ranks, ranking=ranking)
    pool4 = resize_shortlist(pool8, 4)
    pool16 = resize_shortlist(pool8, 16)
    union = [{"text": c.text} for c in local_pool.before_filter]
    union.extend({"text": b.text} for b in whole)
    return {
        **row, "positions": positions, "generation": {k: v for k, v in decoded.items() if k != "beams"},
        "beams": beams, "groups": [asdict(g) for g in merge_groups([*local, *bmd])],
        "proposal_variants": variants, "union_candidates": union,
        "pool8": asdict(pool8), "pool4": asdict(pool4), "pool16": asdict(pool16),
    }


def run(args):
    import torch
    import transformers
    torch.set_num_threads(args.threads)
    protected = [args.data_dir]
    protected.extend(p.parent for p in (args.local_proposals, args.beam_cache) if p is not None)
    if any(args.out_dir.resolve() == p.resolve() for p in protected):
        raise ValueError("Choose an output directory separate from input/cache directories")
    data_manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("select.inputs.jsonl", "select.gold.jsonl"):
        check_hash(args.data_dir / name, data_manifest["output_sha256"][name])
    inputs_path = args.data_dir / "select.inputs.jsonl"
    inputs = read_jsonl(inputs_path)
    inputs = inputs[:args.limit] if args.limit else inputs
    indexed(inputs)
    proposals = indexed(read_jsonl(args.local_proposals)) if args.local_proposals else {}
    for row in inputs:
        if args.bmd_only:
            continue
        proposal = proposals.get(identity(row))
        if proposal is None or proposal["text"] != row["text"]:
            raise ValueError(f"Missing/mismatched local proposal for {identity(row)}")
    cache = indexed(read_jsonl(args.beam_cache)) if args.beam_cache else None
    generator = None if cache is not None else Bmd1905Generator(
        revision=BMD_REVISION, device=args.device, num_beams=4, k=3,
        max_new_tokens=args.max_new_tokens, local_files_only=args.offline,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces, raw, latencies = [], [], []
    for i, row in enumerate(inputs):
        tick = time.perf_counter()
        if cache is not None:
            saved = cache.get(identity(row))
            if saved is None or saved["text"] != row["text"]:
                raise ValueError("Beam cache identities/text differ")
            decoded = saved["decoded"]
            config = decoded["decode"]
            if decoded["revision"] != BMD_REVISION or config != {
                "num_beams": 4, "k": 3, "max_new_tokens": args.max_new_tokens,
                "do_sample": False, "length_penalty": 1.0,
            }:
                raise ValueError("Beam cache revision/decode config drifted")
        else:
            # Every original sentence is decoded, including detector-negative ones.
            decoded = generator.generate_with_trace(row["text"])
        positions = proposals[identity(row)]["positions"] if not args.bmd_only else []
        raw.append({**row, "decoded": decoded})
        traces.append(generate_sentence(row, positions, decoded, beam_width=args.beam_width, ranking=args.ranking))
        latencies.append(time.perf_counter() - tick)
        if i < 3 or (i + 1) % 100 == 0 or i + 1 == len(inputs):
            print(f"[{i + 1}/{len(inputs)}] {row['para_id']} beams={len(decoded['beams'])} "
                  f"pool8={len(traces[-1]['pool8']['shortlist'])}", flush=True)
    write_jsonl(args.out_dir / "beams.jsonl", raw)
    write_jsonl(args.out_dir / "pools.jsonl", traces)
    # Stable artifact for comparing selectors: excludes timings and all gold.
    shortlist_path = args.out_dir / "shortlists.jsonl"
    write_jsonl(shortlist_path, [{"para_id": r["para_id"], "sent_idx": r["sent_idx"], "text": r["text"],
                                "top8": r["pool8"]["shortlist"], "top4": r["pool4"]["shortlist"],
                                "top16": r["pool16"]["shortlist"]} for r in traces])
    # Generation has completed and been persisted before any gold is loaded.
    from vi.spelling_e2e.measure_pool import measure_pool
    gold = indexed(read_jsonl(args.data_dir / "select.gold.jsonl"))
    report = measure_pool([gold[identity(row)] for row in inputs], traces)
    report.update(split="VSEC SELECT", limit=args.limit, bmd_only=args.bmd_only,
                  shortlists_sha256=file_sha256(shortlist_path),
                  skipped=sum(bool(r["decoded"]["skip_reason"]) for r in raw),
                  generation_limit_beams=sum(b.get("hits_generation_limit", False) for r in raw for b in r["decoded"]["beams"]),
                  elapsed_seconds=sum(latencies))
    write_json(args.out_dir / "report.json", report)
    manifest = {
        "model": BMD_MODEL, "revision": BMD_REVISION, "seed": 42, "decode": {
            "num_beams": 4, "k": 3, "max_new_tokens": args.max_new_tokens, "do_sample": False, "length_penalty": 1.0},
        "beam_width": args.beam_width, "shortlists": [8, 4, 16], "limit": args.limit,
        "thresholds": "Inherited from checksum-identified Step 3 proposal artifact; no selector calibrated here",
        "bmd_only": args.bmd_only, "pool_frozen_for_selector": False,
        "ranking": RANKING_CONFIG if args.ranking == "spelling_v2" else {
            "version": "legacy", "edit_cost": 0.15, "character_dissimilarity_cost": 0.5,
            "whole_beam_rank_bonus": "1/(rank+1)"},
        "filter_version": "unicode_capitalization_v2", "beam_cache_replay": args.beam_cache is not None,
        "inputs_sha256": {str(inputs_path): file_sha256(inputs_path),
                          **({str(args.local_proposals): file_sha256(args.local_proposals)} if args.local_proposals else {}),
                          **({str(args.beam_cache): file_sha256(args.beam_cache)} if args.beam_cache else {})},
        "code_sha256": {str(p): file_sha256(p) for folder in (Path("vi/spelling_e2e"), Path("vi/candidate_generators"))
                        for p in sorted(folder.glob("*.py"))},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
        "output_sha256": {name: file_sha256(args.out_dir / name) for name in ("beams.jsonl", "pools.jsonl", "shortlists.jsonl", "report.json")},
    }
    if args.local_proposals and (args.local_proposals.parent / "manifest.json").is_file():
        provenance = args.local_proposals.parent / "manifest.json"
        saved = json.loads(provenance.read_text(encoding="utf-8"))
        manifest["local_proposal_provenance"] = {
            "manifest_sha256": file_sha256(provenance), "config": saved.get("config"),
            "checkpoint_sha256": saved.get("checkpoint_sha256"),
            "note": "Exported proposals are pinned by their own input SHA-256 above",
        }
    write_json(args.out_dir / "manifest.json", manifest)
    print(json.dumps({"report": str(args.out_dir / "report.json"), "decision": report["decision"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/vi/spelling_e2e/step45"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-proposals", type=Path)
    mode.add_argument("--bmd-only", action="store_true")
    parser.add_argument("--beam-cache", type=Path, help="Replay beams after checking IDs/revision/decode config")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--ranking", choices=RANKINGS, default="spelling_v2")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.beam_width < 2 or args.max_new_tokens < 1:
        parser.error("Invalid limit, beam width or generation limit")
    if args.device == "cpu" and not args.limit and not args.beam_cache:
        parser.error("CPU inference requires --limit; full CPU replay requires --beam-cache")
    run(args)


if __name__ == "__main__":
    main()
