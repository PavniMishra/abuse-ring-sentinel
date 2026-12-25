"""Build a compact bipartite account–attribute graph.

A shared-attribute bucket with k accounts uses k incidence edges rather than
k(k-1)/2 account-pair edges. Two half-cost edges preserve the weighted distance
of a direct relationship. Target labels are never read or attached to nodes.
"""
import networkx as nx
import pandas as pd


def account_node(account_id):
    return ("account", str(account_id))


def build_graph(accounts: pd.DataFrame, cfg, min_weight=0.0):
    graph = nx.Graph()
    weights = cfg["graph"]["edge_weights"]
    if any(not 0 < float(w) <= 1 for w in weights.values()):
        raise ValueError("Graph weights must be in (0, 1].")
    for row in accounts.itertuples(index=False):
        node = account_node(row.account_id)
        graph.add_node(node, kind="account")
        for attr, strength in weights.items():
            value = getattr(row, attr, None)
            if strength < min_weight or pd.isna(value) or not str(value).strip():
                continue
            hub = (attr, str(value))
            graph.add_node(hub, kind=attr)
            graph.add_edge(node, hub, distance=0.5 / strength, relation=attr)
    return graph
