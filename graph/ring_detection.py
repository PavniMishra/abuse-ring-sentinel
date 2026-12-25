"""Connected components and bounded multi-source Dijkstra over observed evidence."""
import heapq
import itertools
import math
import networkx as nx
from graph.build_graph import account_node


def connected_components_v1(graph, known_fraud_ids):
    seeds = {account_node(i) for i in known_fraud_ids}
    result = {}
    for component_id, component in enumerate(nx.connected_components(graph)):
        members = {n for n in component if n[0] == "account"}
        seed_count = len(members & seeds)
        for node in members:
            result[node[1]] = {"component_id": component_id,
                "component_size": len(members),
                "confirmed_in_component": seed_count - int(node in seeds)}
    return result


def distance_to_fraud_v2(graph, known_fraud_ids, max_distance=8.0):
    """One bounded heap search from all *independently confirmed* seeds.

    Candidate accounts are never seeds. Distances, source IDs and predecessor
    pointers are computed in a single search, so no repeated per-candidate traversal.
    """
    if max_distance <= 0:
        raise ValueError("Distance cutoff must be positive.")
    seeds = sorted({account_node(i) for i in known_fraud_ids} & set(graph.nodes))
    distances, previous, origins = {}, {}, {}
    queue, order = [], itertools.count()
    for seed in seeds:
        distances[seed] = 0.0
        origins[seed] = seed
        heapq.heappush(queue, (0.0, next(order), seed))
    while queue:
        cost, _, node = heapq.heappop(queue)
        if cost != distances.get(node):
            continue
        for neighbor, attrs in graph[node].items():
            nxt = cost + attrs["distance"]
            if nxt <= max_distance and nxt < distances.get(neighbor, math.inf):
                distances[neighbor] = nxt
                previous[neighbor] = node
                origins[neighbor] = origins[node]
                heapq.heappush(queue, (nxt, next(order), neighbor))
    result = {}
    for node in graph.nodes:
        if node[0] != "account":
            continue
        distance = distances.get(node, math.inf)
        path = [node]
        while path[-1] in previous:
            path.append(previous[path[-1]])
        # Return relationship kinds and account IDs, not attribute identifiers.
        result[node[1]] = {
            "distance_to_fraud": distance,
            "reachable_within_cutoff": math.isfinite(distance),
            "nearest_confirmed_id": origins[node][1] if node in origins else None,
            "path": [{"type": p[0], "account_id": p[1] if p[0] == "account" else None} for p in path]
                    if math.isfinite(distance) else [],
        }
    return result


def run_all(strong_graph, full_graph, known_fraud_ids, max_distance=8.0):
    strong = connected_components_v1(strong_graph, known_fraud_ids)
    distances = distance_to_fraud_v2(full_graph, known_fraud_ids, max_distance)
    return {aid: {**strong[aid], **result} for aid, result in distances.items()}
