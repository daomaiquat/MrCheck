"""Gold-only oracle scoring; generation never imports or reads references."""

from __future__ import annotations

from collections import Counter, defaultdict

from vi.data.tokenization import tokenize
from vi.evaluation.slot_metrics import _match_vsec_edits, token_edits, vsec_slots
from vi.spelling_e2e.gold_alignment import align_edits

FAMILIES = ("rule", "copy", "mlm", "bmd1905")


def family(source):
    return "rule" if source in ("rule", "ngram", "confusion") else source.split(":")[0]


class SentenceOracle:
    def __init__(self, gold):
        self.gold = gold
        self.source = tuple(tokenize(gold["text"], "keep"))
        self.target = tuple(tokenize(gold["target"], "keep"))
        self.slots = vsec_slots(gold, "keep") if gold.get("noise_slots") else None
        self.edits = sorted(token_edits(list(self.source), list(self.target)))
        self.count = len(self.slots) if self.slots is not None else len(self.edits)
        self.cache = {}

    def score(self, text):
        predicted = tuple(tokenize(text, "keep"))
        if predicted not in self.cache:
            if self.slots is not None:
                tp, fp, fn, bits = _match_vsec_edits(self.source, predicted, self.slots)
                exact = predicted == self.target or (tp == self.count and not fp and not fn)
                hits = {i for i in range(self.count) if bits & (1 << i)}
            else:
                proposed = token_edits(list(self.source), list(predicted))
                hits = {i for i, edit in enumerate(self.edits) if edit in proposed}
                exact = predicted == self.target
            self.cache[predicted] = hits, exact
        return self.cache[predicted]


def measure_pool(gold_rows: list[dict], traces: list[dict]) -> dict:
    if len(gold_rows) != len(traces):
        raise ValueError("Gold/pool lengths differ")
    counts = Counter({key: 0 for key in (
        "sentences", "clean_sentences", "error_sentences", "gold_slots",
        "only_bmd_slots", "bmd_top1_slots", "bmd_later_beams_added_slots",
        "primary_gold_edits", "only_bmd_primary_edits", "only_bmd_primary_edits_outside_detector",
        "new_exact_after_composition", "new_exact_in_top8", "later_beams_added_exact_sentences",
        "lost_at_composition_search", "lost_at_content_filter", "lost_at_top8", "lost_at_top4", "lost_at_top16", "search_pruned_states",
    )})
    source_hits = Counter()
    incremental = Counter()
    unique_hits = Counter()
    sizes = defaultdict(list)
    reasons = Counter()
    examples = {}
    for gold, trace in zip(gold_rows, traces, strict=True):
        if (gold["para_id"], gold["sent_idx"], gold["text"]) != (
            trace["para_id"], trace["sent_idx"], trace["text"]
        ):
            raise ValueError("Gold/pool identities differ")
        oracle = SentenceOracle(gold)
        counts["sentences"] += 1
        counts["gold_slots"] += oracle.count
        if not oracle.count:
            counts["clean_sentences"] += 1
            continue
        counts["error_sentences"] += 1
        found = {name: set() for name in FAMILIES}
        bmd_top1 = set()
        for proposal in trace["proposal_variants"]:
            hits, _ = oracle.score(proposal["text"])
            for source in proposal["sources"]:
                if family(source) in found:
                    found[family(source)].update(hits)
        for beam in trace["beams"]:
            if not beam["structurally_valid"]:
                continue
            hits, _ = oracle.score(beam["text"])
            found["bmd1905"].update(hits)
            if beam["rank"] == 0:
                bmd_top1.update(hits)
        covered = set()
        for name in FAMILIES:
            source_hits[name] += len(found[name])
            incremental[name] += len(found[name] - covered)
            others = set().union(*(found[other] for other in FAMILIES if other != name))
            unique_hits[name] += len(found[name] - others)
            covered.update(found[name])
        local = found["rule"] | found["copy"] | found["mlm"]
        only_bmd = found["bmd1905"] - local
        counts["only_bmd_slots"] += len(only_bmd)
        counts["bmd_top1_slots"] += len(bmd_top1)
        counts["bmd_later_beams_added_slots"] += len(found["bmd1905"] - bmd_top1)

        # Score the primary aligned gold edits separately for the detector diagnostic:
        # a VSEC slot may contain several edits or acceptable references.
        for edit in gold["edits"]:
            start, end = edit["start"], edit["end"]
            opened = any(
                ("p_span" in p and p["start"] <= start < end <= p["end"]) or
                ("p_gap" in p and start == end and
                 not gold["text"][min(start, p["position"]):max(start, p["position"])].strip())
                for p in trace["positions"]
            )
            def matches(proposal):
                aligned, _ = align_edits(gold["text"], proposal)
                return any((e.start, e.end, e.replacement) == (start, end, edit["replacement"]) for e in aligned)
            bmd_found = any(matches(b["text"]) for b in trace["beams"] if b["structurally_valid"])
            local_found = any(matches(p["text"]) for p in trace["proposal_variants"]
                              if "bmd1905" not in p["sources"])
            counts["primary_gold_edits"] += 1
            counts["only_bmd_primary_edits"] += bmd_found and not local_found
            counts["only_bmd_primary_edits_outside_detector"] += bmd_found and not local_found and not opened

        stages = {
            "top1_beam": [{"text": b["text"]} for b in trace["beams"]
                          if b["structurally_valid"] and b["rank"] == 0],
            "whole_beams": [{"text": b["text"]} for b in trace["beams"] if b["structurally_valid"]],
            "union_without_cross_branch_composition": trace["union_candidates"],
            "before_filter": trace["pool8"]["before_filter"],
            "after_filter": trace["pool8"]["after_filter"],
            "top8": trace["pool8"]["shortlist"],
            "top4": trace["pool4"]["shortlist"],
        }
        if "pool16" in trace:
            stages["top16"] = trace["pool16"]["shortlist"]
        exact = {}
        for name, candidates in stages.items():
            exact[name] = any(oracle.score(c["text"])[1] for c in candidates)
            counts[f"exact_{name}"] += exact[name]
            sizes[name].append(len(candidates))
        counts["new_exact_after_composition"] += exact["before_filter"] and not exact["union_without_cross_branch_composition"]
        counts["new_exact_in_top8"] += exact["top8"] and not exact["union_without_cross_branch_composition"]
        counts["later_beams_added_exact_sentences"] += exact["whole_beams"] and not exact["top1_beam"]
        comparisons = [("composition_search", "union_without_cross_branch_composition", "before_filter"),
                                         ("content_filter", "before_filter", "after_filter"),
                                         ("top8", "after_filter", "top8"), ("top4", "after_filter", "top4")]
        if "top16" in stages:
            comparisons.append(("top16", "after_filter", "top16"))
        for label, previous, current in comparisons:
            if exact[previous] and not exact[current]:
                counts[f"lost_at_{label}"] += 1
                correct = [c for c in stages[previous] if oracle.score(c["text"])[1]]
                if label == "content_filter":
                    for candidate in correct:
                        reasons.update(candidate.get("flags", ()))
                        for flag in candidate.get("flags", ()):
                            examples.setdefault(f"filter:{flag}", {"para_id": gold["para_id"], "sent_idx": gold["sent_idx"],
                                                                  "text": gold["text"], "candidate": candidate})
                examples.setdefault(label, {"para_id": gold["para_id"], "sent_idx": gold["sent_idx"],
                                            "text": gold["text"], "lost_candidates": correct[:1]})
        counts["search_pruned_states"] += trace["pool8"]["search_pruned"]

    error_sentences = counts["error_sentences"]
    total = counts["gold_slots"]
    oracle = {name.removeprefix("exact_"): {"hits": value, "recall": value / error_sentences if error_sentences else None}
              for name, value in counts.items() if name.startswith("exact_")}
    decision = "inspect_generation_or_search"
    if counts["lost_at_top8"]:
        decision = "fix_preliminary_ranking_before_selector"
    elif counts["new_exact_in_top8"]:
        decision = "shortlist_adds_answers_pool_hash_available_for_selector_comparison"
    return {
        "counts": dict(counts), "sentence_oracle": oracle,
        "slot_coverage": {name: {"hits": source_hits[name], "recall": source_hits[name] / total if total else None,
                                  "added_in_order": incremental[name], "unique_vs_all_other_sources": unique_hits[name]} for name in FAMILIES},
        "source_increment_order": list(FAMILIES),
        "pool_sizes": {name: {"min": min(values), "max": max(values),
                              "mean": sum(values) / len(values),
                              "histogram": dict(Counter(values))} for name, values in sizes.items()},
        "filter_loss_reasons": dict(reasons), "loss_examples": examples, "decision": decision,
        "protocol": {"punct_mode": "keep", "vsec": "_match_vsec_edits multi-reference slot contract",
                     "non_vsec": "primary token edits and primary target",
                     "before_filter": "bounded beam search + all single groups + all full beams",
                     "outside_detector": "primary exact edit boundaries; reported separately from slot coverage",
                     "whole_beams": "structurally valid, before content filter",
                     "claim": "Oracle coverage, not achieved correction accuracy"},
    }
