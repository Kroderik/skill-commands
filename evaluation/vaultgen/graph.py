"""The vault's structure: SBM graph, MOC designation and hub links, roles,
edge tags, titles and node records -- everything before any prose, all
deterministic from Config.seed and no LLM involved.

build_structure() runs the stages in dependency order. The graph has two link
types: `intra`, drawn by the SBM between two ordinary notes of the same topic
(the scored links), and `moc_hub`, linking each topic's MOC to every other note
of that topic (not scored). p_out is 0, so no link crosses topics.
"""

import random
from dataclasses import dataclass

import networkx as nx

from . import roles as roles_mod
from . import vocab as vocab_mod
from .config import COMMUNITY_TOPICS, Config
from .schema import EdgeRecord, NodeRecord, build_node_records


def build_p_matrix(n: int, p_in: float, p_out: float) -> list[list[float]]:
    return [[p_in if i == j else p_out for j in range(n)] for i in range(n)]


def build_sbm_graph(config: Config) -> tuple[nx.Graph, dict[int, int]]:
    """Returns (graph, raw_degree). raw_degree is frozen immediately -- it is
    the SBM degree MOCs are selected by, and must never be recomputed after
    the hub links are added."""
    sizes = [config.community_size] * config.n_communities
    P = build_p_matrix(config.n_communities, config.p_in, config.p_out)
    G = nx.stochastic_block_model(sizes, P, seed=config.seed)
    nx.set_node_attributes(G, {n: d["block"] for n, d in G.nodes(data=True)}, name="community_id")
    return G, dict(G.degree())


def select_mocs(G: nx.Graph, raw_degree: dict[int, int], n_communities: int) -> dict[int, int]:
    """The highest-SBM-degree node of each community, ties to the lowest
    node_id."""
    mocs: dict[int, int] = {}
    for c in range(n_communities):
        nodes = [n for n, d in G.nodes(data=True) if d["community_id"] == c]
        mocs[c] = min(nodes, key=lambda n: (-raw_degree[n], n))
    return mocs


def mark_moc_nodes(G: nx.Graph, moc_by_community: dict[int, int]) -> None:
    for moc in moc_by_community.values():
        G.nodes[moc]["is_moc"] = True
        G.nodes[moc]["role_type"] = "MOC"


def add_moc_hub_edges(G: nx.Graph, moc_by_community: dict[int, int]) -> None:
    """Link each MOC to every other note of its community, where the SBM did
    not already."""
    for c, moc in moc_by_community.items():
        peers = [n for n, d in G.nodes(data=True) if d["community_id"] == c and n != moc]
        for n in peers:
            if not G.has_edge(moc, n):
                G.add_edge(moc, n)


def tag_edges(G: nx.Graph, moc_by_community: dict[int, int]) -> list[EdgeRecord]:
    """moc_hub if either end is a MOC, else intra. Runs after the last edge
    is added."""
    moc_ids = set(moc_by_community.values())
    community_of = dict(G.nodes(data="community_id"))
    records: list[EdgeRecord] = []
    for u, v in G.edges():
        assert community_of[u] == community_of[v], f"edge {u}-{v} crosses topics"
        edge_type = "moc_hub" if (u in moc_ids or v in moc_ids) else "intra"
        s, t = sorted((u, v))
        records.append(EdgeRecord(source=s, target=t, edge_type=edge_type))
    return records


@dataclass
class Structure:
    G: nx.Graph
    moc_by_community: dict[int, int]
    edge_records: list[EdgeRecord]
    node_records: dict[int, NodeRecord]


def build_structure(config: Config) -> Structure:
    G, raw_degree = build_sbm_graph(config)
    moc_by_community = select_mocs(G, raw_degree, config.n_communities)
    mark_moc_nodes(G, moc_by_community)
    add_moc_hub_edges(G, moc_by_community)
    roles_mod.assign_roles(G, moc_by_community, random.Random(config.seed), config.resource_fraction)
    edge_records = tag_edges(G, moc_by_community)
    titles = vocab_mod.assign_titles(G, moc_by_community)
    node_records = build_node_records(G, moc_by_community, titles, COMMUNITY_TOPICS)
    return Structure(G=G, moc_by_community=moc_by_community,
                     edge_records=edge_records, node_records=node_records)
