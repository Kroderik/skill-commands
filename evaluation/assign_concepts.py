"""Step 3 -- one concept per intra link.

Every intra link in output/graph.json gets exactly one usable concept from
output/concepts_pool.json, and both of its notes are later told to discuss it.
That shared idea is the content evidence a retriever can use to recover the
link. moc_hub links get no concept: they are not scored.

A concept is used at most once per community. That guarantees no note carries
the same concept on two of its links, and -- together with the unique-anchor
rule in concept_pool.py -- that two notes the graph does not link are never
handed the same distinctive phrasing.

Assignment is deterministic: links sorted by (source, target), the
community's usable concepts sorted by concept_id then shuffled with
random.Random(seed + community_id), then zipped. Same pool in, same mapping
out.

Each link's two notes also get different sides of its concept, used by the
different-wording mode (the same-wording mode ignores sides). A concept
carries two phrasing lists, vocab_high and vocab_low, each with its own
anchors. One note is given the "high" side and the other the "low" side, so
linked notes share the idea without being handed the same words. Which note
gets which side is a coin flip per link from a separate RNG,
random.Random(seed + 1000 + community_id), drawn in link order -- separate so
the concept assignment above does not depend on it.

If any community has fewer usable concepts than intra links, nothing is
written.

Usage:
    conda run --no-capture-output -n thesis python evaluation/assign_concepts.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import concept_pool as cp  # noqa: E402
from vaultgen.outputs import sha256_file  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "output"
GRAPH = OUT_DIR / "graph.json"
POOL = OUT_DIR / "concepts_pool.json"
OUT = OUT_DIR / "edge_concepts.json"

BASE_SEED = 42
# Offsets the side-assignment RNG from the concept-shuffle RNG (base_seed +
# community_id), so the sides never change which concept a link gets.
SIDE_SEED_OFFSET = 1000


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Assign one concept per intra link")
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--graph", type=Path, default=GRAPH)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int, default=BASE_SEED)
    return p


def intra_edges_by_community(graph: dict) -> dict[int, list[tuple[int, int]]]:
    community_of = {n["node_id"]: n["community_id"] for n in graph["nodes"]}
    by_community: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for e in graph["edge_list"]:
        if e["edge_type"] != "intra":
            continue
        by_community[community_of[e["source"]]].append((e["source"], e["target"]))
    return {cid: sorted(edges) for cid, edges in by_community.items()}


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(EVAL_DIR.parent)).replace("\\", "/")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    pool = cp.load_pool(args.pool)
    edges = intra_edges_by_community(graph)

    print(f"{'cid':>3} {'links':>6} {'usable':>7}  status")
    short: list[int] = []
    for cid in sorted(edges):
        n_usable = len(cp.usable_concepts(pool[cid]))
        ok = n_usable >= len(edges[cid])
        if not ok:
            short.append(cid)
        print(f"{cid:>3} {len(edges[cid]):>6} {n_usable:>7}  "
              f"{'ok' if ok else 'SHORT by ' + str(len(edges[cid]) - n_usable)}")

    if short:
        print(f"\nSTOP: communities {short} have fewer usable concepts than intra links. "
              "Nothing assigned. Run topup_concepts.py first.")
        return 1

    communities: dict[str, dict] = {}
    node_concepts: dict[int, list[str]] = defaultdict(list)
    node_concept_sides: dict[int, dict[str, str]] = defaultdict(dict)
    for cid in sorted(edges):
        usable = [c["concept_id"] for c in cp.usable_concepts(pool[cid])]
        rng = random.Random(args.seed + cid)
        rng.shuffle(usable)
        assigned = [
            {"source": s, "target": t, "concept_id": concept_id}
            for (s, t), concept_id in zip(edges[cid], usable)
        ]
        side_rng = random.Random(args.seed + SIDE_SEED_OFFSET + cid)
        for row in assigned:
            high = side_rng.choice((row["source"], row["target"]))
            row["high"] = high
            row["low"] = row["target"] if high == row["source"] else row["source"]
            node_concepts[row["source"]].append(row["concept_id"])
            node_concepts[row["target"]].append(row["concept_id"])
            node_concept_sides[row["high"]][row["concept_id"]] = "high"
            node_concept_sides[row["low"]][row["concept_id"]] = "low"

        used = Counter(row["concept_id"] for row in assigned)
        assert max(used.values()) == 1, f"community {cid}: a concept was assigned twice"
        assert len(assigned) == len(edges[cid]), f"community {cid}: not every intra link got a concept"

        communities[str(cid)] = {
            "n_edges": len(edges[cid]),
            "n_usable": len(usable),
            "rng_seed": args.seed + cid,
            "side_rng_seed": args.seed + SIDE_SEED_OFFSET + cid,
            "edges": assigned,
        }

    for nid in node_concepts:
        node_concepts[nid] = sorted(node_concepts[nid])
        assert set(node_concepts[nid]) == set(node_concept_sides[nid]), f"node {nid}: a concept has no side"

    per_note = Counter(len(v) for v in node_concepts.values())
    per_note[0] += len(graph["nodes"]) - len(node_concepts)

    out = {
        "source_graph": rel(args.graph),
        "graph_sha256": sha256_file(args.graph),
        "source_pool": rel(args.pool),
        "assignment": {
            "base_seed": args.seed,
            "rng_seed_formula": "base_seed + community_id",
            "order": "intra links sorted by (source, target); usable concepts sorted by concept_id then shuffled",
            "edge_types_assigned": ["intra"],
            "sides": ("each link's notes get different sides of its concept: in the different-wording "
                      "mode the 'high' note is prompted with vocab_high and gated on anchors_high, the "
                      "'low' note with vocab_low and anchors_low; the same-wording mode ignores sides"),
            "side_rng_seed_formula": f"base_seed + {SIDE_SEED_OFFSET} + community_id",
            "side_draw": "random.Random(...).choice((source, target)) picks the high note, per link in link order",
        },
        "communities": communities,
        "node_concepts": {str(nid): node_concepts[nid] for nid in sorted(node_concepts)},
        "node_concept_sides": {str(nid): dict(sorted(node_concept_sides[nid].items()))
                               for nid in sorted(node_concept_sides)},
        "concepts_per_note_distribution": {str(k): per_note[k] for k in sorted(per_note)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")

    print(f"\n{sum(len(v) for v in edges.values())} intra links assigned; "
          f"concepts per note: {dict(sorted(per_note.items()))}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
