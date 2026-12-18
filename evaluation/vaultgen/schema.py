"""NodeRecord/EdgeRecord data structures and the graph dictionary written to
evaluation/output/graph.json."""

from dataclasses import asdict, dataclass, field
from typing import Any

import networkx as nx

from .config import Config


@dataclass
class NodeRecord:
    node_id: int
    community_id: int
    community_topic: str = ""
    title: str = ""
    role_type: str = ""  # "MOC" | "Resource" | "Fleeting"
    is_moc: bool = False
    degree: int = 0
    neighbors: list[int] = field(default_factory=list)
    body: str = ""


@dataclass
class EdgeRecord:
    source: int
    target: int
    edge_type: str  # "intra" | "moc_hub"


def build_node_records(
    G: nx.Graph,
    moc_by_community: dict[int, int],
    titles: dict[int, str],
    community_topics: dict[int, str],
) -> dict[int, NodeRecord]:
    moc_ids = set(moc_by_community.values())
    records: dict[int, NodeRecord] = {}
    for n, data in sorted(G.nodes(data=True)):
        community_id = data["community_id"]
        records[n] = NodeRecord(
            node_id=n,
            community_id=community_id,
            community_topic=community_topics[community_id],
            title=titles[n],
            role_type=data["role_type"],
            is_moc=n in moc_ids,
            degree=G.degree(n),
            neighbors=sorted(G.neighbors(n)),
        )
    return records


# Travels with the data so every consumer knows which links are scored.
SCORING_POLICY: dict[str, Any] = {
    "scored": ["intra"],
    "not_scored": {
        "moc_hub": (
            "every note links to its topic's overview note (MOC); MOCs are never in a "
            "relevant set and are removed from every candidate list"
        ),
    },
}


def graph_params(config: Config) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "p_in": config.p_in,
        "p_out": config.p_out,
        "n_communities": config.n_communities,
        "community_sizes": [config.community_size] * config.n_communities,
        "resource_fraction": config.resource_fraction,
    }


def graph_dict(
    config: Config,
    node_records: dict[int, NodeRecord],
    edge_records: list[EdgeRecord],
    community_topics: dict[int, str],
) -> dict[str, Any]:
    """The graph as graph.json stores it: every node field except the body,
    and the typed edge list sorted by (source, target)."""
    nodes = [asdict(node_records[n]) for n in sorted(node_records)]
    for n in nodes:
        del n["body"]
    return {
        "graph_params": graph_params(config),
        "community_topics": {str(k): v for k, v in community_topics.items()},
        "scoring_policy": SCORING_POLICY,
        "edge_list": [
            {"source": e.source, "target": e.target, "edge_type": e.edge_type}
            for e in sorted(edge_records, key=lambda e: (e.source, e.target))
        ],
        "nodes": nodes,
    }
