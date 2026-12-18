"""Step 1 -- build the vault's graph and write it out.

Builds the structure from vaultgen.config.Config (seed 42): SBM links inside
each topic (p_in 0.15, none between topics), one MOC per topic linked to every
note of its topic, roles and titles. Deterministic and offline -- no LLM, and
building twice gives byte-identical files.

  output/graph.json   every node (no bodies) and every typed link; the graph
                      all later steps read, and generation is checked against
  output/stats.json   graph statistics
  output/graph.png    a drawing of the graph

Usage:
    conda run --no-capture-output -n thesis python evaluation/build_graph.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaultgen import outputs as outputs_mod  # noqa: E402
from vaultgen.config import COMMUNITY_TOPICS, Config  # noqa: E402
from vaultgen.graph import build_structure  # noqa: E402
from vaultgen.schema import graph_dict  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "output"
GRAPH = OUT_DIR / "graph.json"
STATS = OUT_DIR / "stats.json"
GRAPH_PNG = OUT_DIR / "graph.png"


def main() -> int:
    cfg = Config()
    s = build_structure(cfg)

    outputs_mod.write_json(GRAPH, graph_dict(cfg, s.node_records, s.edge_records, COMMUNITY_TOPICS))
    stats = outputs_mod.compute_stats(s.G, s.node_records, s.edge_records, s.moc_by_community)
    outputs_mod.write_json(STATS, stats)
    outputs_mod.render_graph_png(s.G, s.node_records, s.moc_by_community, cfg.n_communities, GRAPH_PNG)

    unlinked = stats["non_moc_notes_without_intra_links"]
    print(f"{len(s.node_records)} notes, {sum(stats['edge_type_counts'].values())} links "
          f"{stats['edge_type_counts']}")
    print(f"MOCs by topic: {stats['moc_node_ids']}")
    print(f"intra links per topic: {stats['intra_links_per_community']}")
    print(f"concepts per note (all 120 notes): {stats['concepts_per_note']}")
    print(f"non-MOC notes without intra links: {unlinked['count']} {unlinked['node_ids']} "
          f"by topic {unlinked['by_community']}")
    print(f"roles: {stats['role_counts']}")
    for path in (GRAPH, STATS, GRAPH_PNG):
        print(f"Wrote {path.relative_to(EVAL_DIR.parent)}  sha256 {outputs_mod.sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
