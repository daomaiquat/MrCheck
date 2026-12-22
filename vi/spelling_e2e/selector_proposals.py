"""Frozen detector/local/BMD proposal builder on original paragraph inputs only."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from common.manifest import file_sha256
from common.sentence_splitter import split_sentences_with_spans
from vi.spelling_e2e.paragraph_pool import ParagraphGraph, sentence_from_record, text_hash, validate_graph
from vi.spelling_e2e.selector_features import SpellingContext

DATA = Path("runs/vi/spelling_e2e/step2_data")
DETECTOR = Path("runs/vi/spelling_e2e/step3/seed7/checkpoint")
RESOURCES = Path("runs/vi/spelling_e2e/h1_resources.json")


def verify_files(directory: Path, checksums: dict) -> None:
    if not checksums:
        raise ValueError("Missing checksum registry")
    for name, expected in checksums.items():
        if file_sha256(directory / name) != expected:
            raise ValueError(f"Checksum drift: {directory / name}")


def export_resources(data_dir: Path, output: Path) -> None:
    """Offline preparation only. Export train-derived counts, never gold to serving."""
    from vi.spelling_e2e.local_candidates import LocalRules

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    names = ("train_resources.json", "train.gold.jsonl")
    hashes = {name: manifest["output_sha256"][name] for name in names}
    verify_files(data_dir, hashes)
    rules = LocalRules.load(data_dir)
    payload = {"schema_version": "h1_train_counts_v1", "train_source_sha256": hashes,
               "resources": json.loads((data_dir / "train_resources.json").read_text(encoding="utf-8")),
               "forward": rules.forward.counts, "backward": rules.backward.counts,
               "start_words": rules.start_words}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    output.with_suffix(".manifest.json").write_text(json.dumps({
        "schema_version": payload["schema_version"], "sha256": file_sha256(output),
        "train_source_sha256": hashes,
    }, indent=2), encoding="utf-8")


def load_rules(path: Path):
    from collections import Counter
    from vi.candidate_generators.spelling_rules import RuleCandidates
    from vi.spelling_e2e.local_candidates import LocalRules

    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if file_sha256(path) != manifest["sha256"]:
        raise ValueError("H1 train-only resources checksum drift")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["schema_version"] != "h1_train_counts_v1":
        raise ValueError("Unsupported H1 resources schema")
    obj = LocalRules.__new__(LocalRules)
    obj.rules = RuleCandidates.from_train_resources(saved["resources"])
    obj.frequency = saved["resources"]["lexicon_target_counts"]
    obj.confusion = saved["resources"]["confusion_correct_to_wrong"]
    obj.forward = SimpleNamespace(counts=saved["forward"])
    obj.backward = SimpleNamespace(counts=saved["backward"])
    obj.start_words = Counter(saved["start_words"])
    return obj


class LocalProposalBuilder:
    def __init__(self, checkpoint: Path, resources: Path, *, device="cpu", offline=True,
                 use_mlm: bool = True, mlm_path: str | None = None):
        import torch
        from vi.spelling_e2e.detector import PhoBertInput, SpanGapDetector
        from vi.spelling_e2e.local_candidates import LocalCandidates, MaskedFills

        saved = json.loads((checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
        verify_files(checkpoint, saved["checkpoint_sha256"])
        self.config = saved["config"]
        self.device = torch.device(device)
        self.detector, tokenizer = SpanGapDetector.load(checkpoint, self.device)
        self.mapper = PhoBertInput(tokenizer, self.config["max_length"])
        rules = load_rules(resources)
        self.spelling_context = SpellingContext(rules.frequency, rules.forward.counts)
        fills = MaskedFills(tokenizer, self.device, local_files_only=offline, model_path=mlm_path) if use_mlm else None
        self.local = LocalCandidates(rules, fills, self.config["k"])
        self.provenance = {"detector_manifest_sha256": file_sha256(checkpoint.parent / "manifest.json"),
                           "resources_sha256": file_sha256(resources), "use_mlm": use_mlm,
                           "phobert_mlm_source": fills.source if fills else None}

    def propose(self, text, spans, index, encoding):
        from vi.spelling_e2e.detector import detect_positions, predict_batches

        score = predict_batches(self.detector, self.mapper, [(encoding, {})], 1, self.device)[0]
        opened = detect_positions(*score, self.config["span_threshold"], self.config["gap_threshold"])
        return self.local.propose(text, spans, index, encoding, opened)


class ProposalBuilder(LocalProposalBuilder):
    def __init__(self, checkpoint: Path = DETECTOR, resources: Path = RESOURCES, *, device="cpu", offline=True,
                 use_bmd: bool = True, use_mlm: bool = True):
        from vi.candidate_generators.bmd1905_generator import BMD_REVISION, Bmd1905Generator

        super().__init__(checkpoint, resources, device=device, offline=offline, use_mlm=use_mlm)
        self.bmd = Bmd1905Generator(revision=BMD_REVISION, device=device, num_beams=4, k=3,
                                    max_new_tokens=256, local_files_only=offline) if use_bmd else None
        self.provenance.update(bmd_revision=BMD_REVISION if use_bmd else None, use_bmd=use_bmd,
                               beam_width=16, top_k=8, ranking="spelling_v2",
                               filter_version="unicode_capitalization_v2")

    def build(self, text: str, paragraph_id: str | None = None, *, sent_idx: int | None = None,
              dataset: str = "") -> ParagraphGraph:
        from vi.spelling_e2e.build_pools import generate_sentence

        paragraph_id = paragraph_id or text_hash(text)
        spans = [(0, len(text))] if sent_idx is not None else split_sentences_with_spans(text)
        sentences = []
        for index, (start, end) in enumerate(spans):
            original = text[start:end]
            encoding = self.mapper.encode(original)
            positions, fallback_reason = [], None
            try:
                if encoding.tokens and not encoding.over_limit:
                    positions = self.propose(text, spans, index, encoding)
                decoded = self.bmd.generate_with_trace(original) if self.bmd else {"beams": []}
            except (RuntimeError, MemoryError) as error:
                fallback_reason = "generator_runtime_error:" + type(error).__name__
                positions, decoded = [], {"beams": []}
            original_index = index if sent_idx is None else sent_idx
            if original_index != index:
                for position in positions:
                    for stage in ("rule", "rule_copy", "rule_copy_mlm"):
                        for edit in position.get(stage, ()):
                            edit["sent_id"] = original_index
                            for evidence in edit["evidence"]:
                                evidence["sent_id"] = original_index
            row = {"para_id": paragraph_id, "sent_idx": original_index, "text": original, "dataset": dataset,
                   "fallback_reason": fallback_reason}
            generated = generate_sentence(row, positions, decoded, beam_width=16, ranking="spelling_v2")
            sentences.append(sentence_from_record({**row, "top8": generated["pool8"]["shortlist"]}))
        graph = ParagraphGraph(paragraph_id, text, tuple(map(tuple, spans)), tuple(sentences))
        validate_graph(graph)
        return graph


def graph_record(graph: ParagraphGraph) -> dict:
    return {"paragraph_id": graph.paragraph_id, "text": graph.text, "sent_spans": graph.sent_spans,
            "sentences": [{"para_id": graph.paragraph_id, "source_sentence_key": s.source_sentence_key,
                           "sent_idx": s.sent_idx, "text": s.text, "fallback_reason": s.fallback_reason,
                           "top8": [asdict(c) for c in s.top8]} for s in graph.sentences]}
