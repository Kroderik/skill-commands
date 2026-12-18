"""The concept pool and what makes a concept usable.

Shared by topup_concepts.py and assign_concepts.py so the usability rule has
exactly one implementation.

Every intra link gets one concept, and both of its notes are told to discuss
it; that is what makes a link recoverable from content. A concept may be
handed to a link only if it is usable: at least one of its anchor stems
appears in no other concept of the same community that counts toward
distinctiveness. Anchors are the phrases the gate forces into the body, so two
concepts sharing all their anchors would plant the same distinctive phrasing
in two notes the graph does not link. That is relatedness the graph does not
record, and it would show up as a false positive no retriever could avoid.

The first round's concepts are judged together (evaluate_community). Every
later concept is admitted one at a time under a stricter, monotone rule (see
AdmissionState): a newcomer is rejected if it would leave any already-usable
concept without a unique anchor stem. Supply can then only grow as concepts
are added.

Nothing here is ever deleted. A concept that fails is kept in the pool with an
`excluded_reason`, because the fact that it was generated and why it was set
aside is part of the record.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from vaultgen import text_pipeline

# Exclusion reasons, in the order they are tested.
REASON_DUPLICATE = "duplicate_name"
REASON_NO_UNIQUE = "no_unique_anchor"
REASON_BREAKS = "would_break_uniqueness"


def anchor_terms(concept: dict) -> list[str]:
    """anchors_high followed by anchors_low, in file order -- the anchors of
    both of the concept's wordings."""
    return list(concept["anchors_high"]) + list(concept["anchors_low"])


def term_stems(term: str) -> frozenset[str]:
    """Content stems of one term: tokenize -> drop stopwords -> stem, the
    canonical pipeline the gate and BM25 both see."""
    return frozenset(text_pipeline.process(term))


def anchor_stems(concept: dict) -> frozenset[str]:
    terms = anchor_terms(concept)
    if not terms:
        return frozenset()
    return frozenset().union(*(term_stems(t) for t in terms))


def _stem_counts(stem_sets: Iterable[frozenset[str]]) -> Counter:
    counts: Counter = Counter()
    for s in stem_sets:
        counts.update(s)
    return counts


def _has_unique_stem(stems: frozenset[str], counts: Counter) -> bool:
    return any(counts[s] == 1 for s in stems)


def evaluate_community(concepts: list[dict]) -> dict[str, str | None]:
    """One-shot judgement of a set of concepts judged together. Returns
    {concept_id: excluded_reason or None}; None means usable. Every concept
    passed in counts toward distinctiveness, including ones that turn out
    not to be usable themselves -- they are still in the pool."""
    stems = {c["concept_id"]: anchor_stems(c) for c in concepts}
    counts = _stem_counts(stems.values())
    return {cid: None if _has_unique_stem(s, counts) else REASON_NO_UNIQUE for cid, s in stems.items()}


class AdmissionState:
    """Incremental, monotone admission of concepts into one community.

    Holds D, the concepts whose stems count toward distinctiveness, and U,
    the subset currently usable. A candidate joins D only if it is admitted;
    a rejected candidate leaves no trace in the stem counts, which is what
    makes |U| non-decreasing.
    """

    def __init__(self, concepts: list[dict]) -> None:
        reasons = evaluate_community(concepts)
        self.reasons = dict(reasons)
        self.stems: dict[str, frozenset[str]] = {c["concept_id"]: anchor_stems(c) for c in concepts}
        self.usable: set[str] = {cid for cid, r in reasons.items() if r is None}
        self.names: set[str] = {_norm_name(c["name"]) for c in concepts}
        self._counts = _stem_counts(self.stems.values())

    def usable_count(self) -> int:
        return len(self.usable)

    def try_admit(self, concept: dict) -> str | None:
        """Returns None if admitted, otherwise the exclusion reason. On
        rejection nothing about the state changes."""
        if _norm_name(concept["name"]) in self.names:
            return REASON_DUPLICATE

        cid = concept["concept_id"]
        new_stems = anchor_stems(concept)
        counts = self._counts.copy()
        counts.update(new_stems)

        if not _has_unique_stem(new_stems, counts):
            return REASON_NO_UNIQUE
        for other in self.usable:
            if not _has_unique_stem(self.stems[other], counts):
                return REASON_BREAKS

        self.stems[cid] = new_stems
        self.usable.add(cid)
        self.names.add(_norm_name(concept["name"]))
        self._counts = counts
        self.reasons[cid] = None
        return None


def _norm_name(name: str) -> str:
    return " ".join(name.lower().split())


def intra_demand(graph_path: Path) -> Counter:
    """Concepts needed per community = its intra-link count in graph.json
    (one concept per link, never reused within a community)."""
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    community_of = {n["node_id"]: n["community_id"] for n in graph["nodes"]}
    demand: Counter = Counter()
    for e in graph["edge_list"]:
        if e["edge_type"] != "intra":
            continue
        ca, cb = community_of[e["source"]], community_of[e["target"]]
        if ca != cb:
            raise SystemExit(
                f"STOP: intra link {e['source']}-{e['target']} spans communities {ca} and {cb}."
            )
        demand[ca] += 1
    return demand


def load_pool(path: Path) -> dict[int, dict]:
    """Reads either concepts.json or concepts_pool.json -- both carry the
    same {"communities": {cid: entry}} shape."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(cid): entry for cid, entry in data["communities"].items()}


def usable_concepts(entry: dict) -> list[dict]:
    """A pool community's usable concepts, sorted by concept_id. Reads the
    stored `usable` flag, so it only works on an annotated pool file."""
    return sorted(
        (c for c in entry["concepts"] if c.get("usable")),
        key=lambda c: c["concept_id"],
    )


def supply_row(entry: dict, demand: int) -> dict[str, Any]:
    concepts = entry["concepts"]
    reasons = Counter(c.get("excluded_reason") for c in concepts if not c.get("usable"))
    usable = [c for c in concepts if c.get("usable")]
    per_sub_area = Counter(c["sub_area"] for c in usable)
    return {
        "total": len(concepts),
        "usable": len(usable),
        "demand": demand,
        "slack_vs_demand": len(usable) - demand,
        "slack_vs_target": len(usable) - (demand + 3),
        "excluded_by_reason": dict(sorted(reasons.items(), key=lambda kv: str(kv[0]))),
        "usable_per_sub_area": {sa: per_sub_area.get(sa, 0) for sa in entry["sub_areas"]},
    }
