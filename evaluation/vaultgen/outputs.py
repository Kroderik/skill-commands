"""Output writing: notes/*.md, graph.png and stats.json."""

import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

matplotlib.use("Agg")

from .schema import EdgeRecord, NodeRecord


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_notes(out_dir: Path, node_records: dict[int, NodeRecord]) -> None:
    notes_dir = out_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    for node in node_records.values():
        frontmatter = (
            "---\n"
            f'role: "{node.role_type}"\n'
            f"community_id: {node.community_id}\n"
            f'community_topic: "{node.community_topic}"\n'
            f"node_id: {node.node_id}\n"
            "---\n\n"
        )
        filename = node.title.strip() + ".md"
        (notes_dir / filename).write_text(frontmatter + node.body, encoding="utf-8")


def render_graph_png(
    G: nx.Graph,
    node_records: dict[int, NodeRecord],
    moc_by_community: dict[int, int],
    n_communities: int,
    out_path: Path,
) -> None:
    moc_ids = set(moc_by_community.values())
    other_ids = [n for n in G.nodes() if n not in moc_ids]

    norm = mcolors.Normalize(vmin=0, vmax=max(n_communities - 1, 1))
    cmap = plt.cm.tab10

    def colors_for(nodelist: list[int]) -> list:
        return [cmap(norm(node_records[n].community_id)) for n in nodelist]

    pos = nx.spring_layout(G, seed=42, k=0.3, iterations=100)

    fig, ax = plt.subplots(figsize=(20, 20))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=other_ids, node_color=colors_for(other_ids), node_size=120)
    moc_list = sorted(moc_ids)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=moc_list, node_color=colors_for(moc_list),
        node_size=700, edgecolors="black", linewidths=2,
    )
    labels = {moc: f"MOC-{c}" for c, moc in moc_by_community.items()}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7, font_weight="bold")

    community_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(norm(c)), markersize=10, label=f"community {c}")
        for c in range(n_communities)
    ]
    moc_handle = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
                            markeredgecolor="black", markeredgewidth=2, markersize=14, label="MOC")
    ax.legend(handles=community_handles + [moc_handle], loc="upper left", fontsize=9)
    ax.set_title(f"Synthetic vault graph ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_stats(
    G: nx.Graph,
    node_records: dict[int, NodeRecord],
    edge_records: list[EdgeRecord],
    moc_by_community: dict[int, int],
) -> dict[str, Any]:
    """Graph statistics only -- nothing machine-specific, so stats.json is
    byte-identical on every rebuild."""
    community_sizes = Counter(r.community_id for r in node_records.values())
    degrees = [r.degree for r in node_records.values()]
    hist_counts, hist_edges = np.histogram(degrees, bins=10)

    communities_partition = [
        {n for n, r in node_records.items() if r.community_id == c} for c in sorted(community_sizes)
    ]
    modularity = nx.algorithms.community.quality.modularity(G, communities_partition, weight=None)

    moc_degrees = {str(c): node_records[m].degree for c, m in moc_by_community.items()}
    non_moc = [r for r in node_records.values() if not r.is_moc]

    # A note's intra degree is the number of concepts it is assigned (one per
    # intra link); a non-MOC note with none has no scored link and is not a query.
    intra_degree = Counter()
    intra_per_community = Counter()
    for e in edge_records:
        if e.edge_type == "intra":
            intra_degree[e.source] += 1
            intra_degree[e.target] += 1
            intra_per_community[node_records[e.source].community_id] += 1
    concepts_per_note = Counter(intra_degree[n] for n in node_records)
    without_intra = sorted(r.node_id for r in non_moc if intra_degree[r.node_id] == 0)

    return {
        "community_sizes": {str(c): n for c, n in sorted(community_sizes.items())},
        "degree": {
            "min": min(degrees),
            "median": statistics.median(degrees),
            "max": max(degrees),
            "histogram_counts": hist_counts.tolist(),
            "histogram_bin_edges": hist_edges.tolist(),
        },
        "modularity": modularity,
        "moc_node_ids": {str(c): m for c, m in sorted(moc_by_community.items())},
        "moc_degree_by_community": moc_degrees,
        "non_moc_median_degree": statistics.median(r.degree for r in non_moc),
        "edge_type_counts": dict(sorted(Counter(e.edge_type for e in edge_records).items())),
        "intra_links_per_community": {str(c): intra_per_community[c] for c in sorted(community_sizes)},
        "concepts_per_note": {str(k): v for k, v in sorted(concepts_per_note.items())},
        "non_moc_notes_without_intra_links": {
            "count": len(without_intra),
            "node_ids": without_intra,
            "by_community": {str(c): n for c, n in sorted(Counter(
                node_records[nid].community_id for nid in without_intra).items())},
        },
        "role_counts": dict(sorted(Counter(r.role_type for r in node_records.values()).items())),
    }
