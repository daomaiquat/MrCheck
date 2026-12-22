"""Input-only proposals and logistic selection for the Vietnamese MVP."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from common.manifest import file_sha256
from common.sentence_splitter import split_sentences_with_spans
from vi.spelling_e2e.beam_branch import NUMBER, TIME, content_flags
from vi.spelling_e2e.edit_ops import EditGroup, apply_edits, beam_alignment, edits_conflict
from vi.spelling_e2e.gold_alignment import edit_kind
from vi.spelling_e2e.paragraph_pool import edit_from_record, source_key, text_hash
from vi.spelling_e2e.pool import merge_groups
from vi.spelling_e2e.selector_proposals import DETECTOR, RESOURCES, LocalProposalBuilder

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/vi/spelling_e2e/mvp"
MODEL_DIR = RUN / "context_model"
LEGACY_SCHEMA = "vi_edit_mvp_v1"
SCHEMA = "vi_edit_mvp_context_v2"
GUARD_PROFILE = "vi_edit_mvp_guards_v1"
CONTEXT_PROFILE = "span_mask_mean_logp_v1"
CONTEXT_FEATURES = ("mlm_logp_delta", "mlm_candidate_logp", "mlm_context_missing")
FAMILIES = ("rule", "copy", "mlm", "protonx")
KINDS = ("replace", "insert", "delete", "join", "split", "spacing")
BASE_FEATURES = (
    *KINDS, "atoms", "char_delta", "distance", "same_letters", "original_frequency",
    "replacement_frequency", "known_confusion", "p_span", "p_span_missing", "p_gap",
    "p_gap_missing", "unopened_atoms",
    *(f"{family}_rank_support" for family in FAMILIES),
)
FEATURES = BASE_FEATURES + CONTEXT_FEATURES
FEATURES_BY_SCHEMA = {LEGACY_SCHEMA: BASE_FEATURES, SCHEMA: FEATURES}
PROTECTED = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|`[^`\n]+`", re.IGNORECASE)


def _canonical(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)).replace("đ", "d")


def _group_features(group, positions, ranks, lexicon, confusion):
    edits = group.edits
    before = [_canonical(edit.before).strip() for edit in edits]
    after = [_canonical(edit.replacement).strip() for edit in edits]
    kinds = {edit_kind(edit) for edit in edits}
    span_scores, gap_scores = [], []
    unopened = 0
    for edit in edits:
        span = [p["p_span"] for p in positions if "p_span" in p
                and edit.start < p["end"] and p["start"] < edit.end]
        gap = [p["p_gap"] for p in positions if "p_gap" in p
               and edit.start == edit.end == p["position"]]
        span_scores.extend(span)
        gap_scores.extend(gap)
        unopened += not (span or gap)
    return [
        *(int(kind in kinds) for kind in KINDS),
        len(edits),
        sum(len(edit.replacement) - len(edit.before) for edit in edits),
        1 - sum(SequenceMatcher(None, a, b, autojunk=False).ratio()
                for a, b in zip(before, after, strict=True)) / len(edits),
        int(all(_letters(a) == _letters(b) for a, b in zip(before, after, strict=True))),
        max(math.log1p(lexicon.get(a, 0)) for a in before),
        max(math.log1p(lexicon.get(b, 0)) for b in after),
        max(math.log1p(confusion.get(b, {}).get(a, 0)) for a, b in zip(before, after, strict=True)),
        max(span_scores, default=0), int(not span_scores),
        max(gap_scores, default=0), int(not gap_scores), unopened,
        *(1 / (1 + ranks[family]) if family in ranks else 0 for family in FAMILIES),
    ]


def _collect_groups(text, sent_id, positions, beams, lexicon, confusion):
    groups, ranks = [], {}

    def add(group, family, rank):
        scores = ranks.setdefault(group.key, {})
        scores[family] = min(rank, scores.get(family, rank))
        groups.append(group)

    for position in positions:
        for rank, record in enumerate(position["rule_copy_mlm"]):
            group = EditGroup((edit_from_record({**record, "sent_id": sent_id}, sent_id),))
            for family in group.sources:
                add(group, "rule" if family == "ngram" else family, rank)

    for beam in beams:
        if beam["status"] != "ok" or beam["hit_output_cap"] or not beam["eos"]:
            continue
        target = beam["prediction"]
        if any(unicodedata.category(c) == "Cc" and not c.isspace() for c in target):
            continue
        try:
            aligned, _ = beam_alignment(sent_id, text, target, "protonx")
        except ValueError:
            continue
        for group in aligned:
            add(group, "protonx", beam["rank"])

    protected = [match.span() for pattern in (NUMBER, TIME, PROTECTED) for match in pattern.finditer(text)]
    records, rejected = [], {}
    for index, group in enumerate(merge_groups(groups)):
        if any(unicodedata.normalize("NFC", edit.before).split() ==
               unicodedata.normalize("NFC", edit.replacement).split() for edit in group.edits):
            flags = ("format_only",)
        elif any(edit.start < end and start < edit.end for edit in group.edits for start, end in protected):
            flags = ("protected_span",)
        else:
            flags = content_flags(text, apply_edits(text, group.edits))
        if flags:
            for flag in flags:
                rejected[flag] = rejected.get(flag, 0) + 1
            continue
        records.append({"id": index, "edits": [asdict(edit) for edit in group.edits],
                        "ranks": ranks[group.key], "features": _group_features(
                            group, positions, ranks[group.key], lexicon, confusion)})
    return records, rejected


def add_mlm_context(row: dict, mapper, fills) -> dict:
    from vi.spelling_e2e.mlm_edit_context import score_replacements

    groups = row["groups"]
    if not groups:
        return row
    edits = [tuple(edit_from_record(edit, row["sent_idx"]) for edit in group["edits"]) for group in groups]
    unique = {edit.key: edit for atoms in edits for edit in atoms}
    scored = score_replacements(row["text"], unique.values(), mapper, fills)
    enriched = []
    for group, atoms in zip(groups, edits, strict=True):
        found = [scored[edit.key] for edit in atoms if edit.key in scored]
        delta = sum(pair[0] for pair in found) / len(found) if found else 0.0
        logp = sum(pair[1] for pair in found) / len(found) if found else 0.0
        missing = 1 - len(found) / len(atoms)
        context = dict(zip(CONTEXT_FEATURES, (delta, logp, missing), strict=True))
        enriched.append({**group, "features": [*group["features"], *context.values()], "context": context})
    return {**row, "groups": enriched}


class EditProposalBuilder:
    def __init__(self, *, device="cpu", checkpoint=ROOT / DETECTOR, resources=ROOT / RESOURCES,
                 mlm_dir=ROOT / "checkpoints/vi/phobert-base",
                 protonx_dir=ROOT / "checkpoints/vi/protonx-tc-v1.4", with_context: bool = True):
        from vi.model_pool.contracts import models
        from vi.model_pool.predict import resolve_checkpoint
        from vi.model_pool_extra.runner import Runner
        from vi.spelling_e2e.local_candidates import verify_snapshot

        spec = models()["protonx_v14"]
        local_protonx, _ = resolve_checkpoint(spec, protonx_dir)
        local_mlm = verify_snapshot(mlm_dir)
        self.local = LocalProposalBuilder(checkpoint, resources, device=device, mlm_path=local_mlm)
        self.protonx = Runner(spec, local_protonx, device)
        self.protonx.verify_tokenizer(local_protonx, [{"text": "Tôi đang kiểm tra chính tả."}])
        self.with_context = with_context
        self.provenance = {
            **{key: val for key, val in self.local.provenance.items() if key != "phobert_mlm_source"},
            "mlm_manifest_sha256": file_sha256(Path(local_mlm) / "manifest.json"),
            "protonx_revision": spec["revision"],
            "protonx_tokenizer_revision": spec["tokenizer_revision"],
            "protonx_generation": "beam4_top3",
        }
        if with_context:
            self.provenance["context_scoring"] = CONTEXT_PROFILE

    def build(self, text: str, para_id: str | None = None, sent_idx: int | None = None) -> list[dict]:
        para_id = para_id or text_hash(text)
        spans = [(0, len(text))] if sent_idx is not None else split_sentences_with_spans(text)
        rows = []
        for index, (start, end) in enumerate(spans):
            original = text[start:end]
            identity = index if sent_idx is None else sent_idx
            positions, local_status = [], "ok"
            try:
                encoding = self.local.mapper.encode(original)
                if encoding.over_limit:
                    local_status = "too_long"
                elif encoding.tokens:
                    positions = self.local.propose(text, spans, index, encoding)
            except (RuntimeError, MemoryError):
                local_status = "runtime_error"
            generated = self.protonx.many(original, "beam4_top3")
            protonx_status = generated["status"]
            beams = generated["generations"]
            if protonx_status == "ok" and not any(
                    beam["status"] == "ok" and beam["eos"] and not beam["hit_output_cap"] for beam in beams):
                protonx_status = "no_complete_beam"
            groups, rejected = _collect_groups(
                original, identity, positions, beams, self.local.spelling_context.frequency,
                self.local.local.rules.confusion)
            row = {"para_id": para_id, "sent_idx": identity, "text": original,
                   "span": [start, end], "source_sha256": text_hash(original),
                   "groups": groups, "guard_rejections": rejected,
                   "source_status": {"local": local_status, "protonx": protonx_status}}
            if self.with_context and local_status == protonx_status == "ok":
                try:
                    row = add_mlm_context(row, self.local.mapper, self.local.local.fills)
                except (RuntimeError, MemoryError):
                    row["source_status"]["local"] = "context_error"
            rows.append({**row, "source_sentence_key": source_key(row)})
        return rows


@dataclass(frozen=True)
class LogisticSelector:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    threshold: float
    margin: float = 0.0
    schema: str = SCHEMA
    provenance: dict | None = None
    calibrated: bool = False

    @classmethod
    def load(cls, directory: Path, provenance: dict | None = None):
        artifact = directory / "selector.json"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["selector_sha256"] != file_sha256(artifact):
            raise ValueError("Selector artifact checksum drift")
        saved = json.loads(artifact.read_text(encoding="utf-8"))
        schema = saved["schema"]
        features = FEATURES_BY_SCHEMA.get(schema)
        if features is None or saved["features"] != list(features):
            raise ValueError("Unsupported MVP feature schema")
        vectors = [tuple(saved[name]) for name in ("mean", "scale", "coefficients")]
        if any(len(v) != len(features) or not all(map(math.isfinite, v)) for v in vectors):
            raise ValueError("Invalid MVP weight vectors")
        margin = saved.get("margin", 0.0)
        if (min(vectors[1]) <= 0 or not math.isfinite(saved["intercept"])
                or not 0 < saved["threshold"] < 1 or not 0 <= margin <= 1):
            raise ValueError("Invalid MVP scaler, intercept, threshold or margin")
        calibrated = manifest.get("calibrated", False)
        if calibrated and (manifest.get("guard") != GUARD_PROFILE
                           or manifest.get("threshold") != saved["threshold"] or manifest.get("margin") != margin
                           or file_sha256(directory / "calibration.json") != manifest.get("calibration_sha256")):
            raise ValueError("Selector calibration provenance drift")
        selector = cls(*vectors, saved["intercept"], saved["threshold"], margin, schema, manifest["provenance"], calibrated)
        if provenance is not None:
            selector.verify_provenance(provenance)
        return selector

    def verify_provenance(self, provenance: dict) -> None:
        if self.provenance != provenance:
            raise ValueError("Selector was fit with a different proposal configuration")

    def score(self, values):
        logit = self.intercept + sum(
            weight * (value - mean) / scale for value, mean, scale, weight
            in zip(values, self.mean, self.scale, self.coefficients, strict=True))
        if not math.isfinite(logit):
            raise ValueError("Invalid logistic score")
        return (1 + math.tanh(logit / 2)) / 2


def select_sentence(row: dict, selector: LogisticSelector) -> dict:
    text = row["text"]
    result = {"corrected_text": text, "edits": [], "undo_groups": [], "decisions": [],
              "threshold": selector.threshold, "margin": selector.margin, "reason": "no_candidate"}
    if any(status != "ok" for status in row["source_status"].values()):
        return {**result, "reason": "source_fallback"}
    if not row["groups"]:
        return {**result, "reason": "guard1_keep" if row["guard_rejections"] else "no_candidate"}

    scores = [(selector.score(group["features"]), group,
               tuple(edit_from_record(edit, row["sent_idx"]) for edit in group["edits"]))
              for group in row["groups"]]
    scores.sort(key=lambda entry: (-entry[0], len(entry[2]), entry[1]["id"]))
    accepted, components = {}, []
    for score, group, atoms in scores:
        new = [edit for edit in atoms if edit.key not in accepted]
        runner_up = None
        if score < selector.threshold:
            decision = "below_threshold"
        elif any(edits_conflict(edit, old) for edit in new for old in accepted.values()):
            decision = "conflict"
        else:
            if selector.margin and new:
                runner_up = next((other_score for other_score, _, other in scores if any(
                    edit.key != alternative.key and edits_conflict(edit, alternative)
                    for edit in new for alternative in other)), None)
            if runner_up is not None and score < runner_up + selector.margin:
                decision = "below_margin"
            else:
                decision = "selected" if new else "already_selected"
                keys = {edit.key for edit in atoms}
                merged = [part for part in components if part & keys]
                components = [part for part in components if not part & keys]
                components.append(keys.union(*merged))
                accepted.update((edit.key, edit) for edit in new)
        result["decisions"].append({"group_id": group["id"], "score": score, "reason": decision,
                                    "runner_up_score": runner_up, "sources": list(group["ranks"])})
    if not accepted:
        reason = "below_margin" if any(d["reason"] == "below_margin" for d in result["decisions"]) else "below_threshold"
        return {**result, "reason": reason}
    edits = [accepted[key] for key in sorted(accepted)]
    corrected = apply_edits(text, edits)
    flags = content_flags(text, corrected)
    if flags:
        return {**result, "reason": "guard2_keep", "guard_flags": flags}
    indices = {edit.key: index for index, edit in enumerate(edits)}
    return {**result, "corrected_text": corrected, "edits": [asdict(edit) for edit in edits],
            "undo_groups": sorted(sorted(indices[key] for key in part) for part in components),
            "reason": "selected"}
