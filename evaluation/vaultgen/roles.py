"""Role assignment (Resource / Fleeting).

Independent of the graph; sets only the register of the prose. The only stage
that uses the seeded RNG, drawn in ascending node_id order.
"""

import random

import networkx as nx


def assign_roles(
    G: nx.Graph, moc_by_community: dict[int, int], rng: random.Random, resource_fraction: float
) -> None:
    moc_ids = set(moc_by_community.values())
    for n in sorted(G.nodes()):
        if n in moc_ids:
            continue  # role_type already set to "MOC" in graph.mark_moc_nodes
        G.nodes[n]["role_type"] = "Resource" if rng.random() < resource_fraction else "Fleeting"
