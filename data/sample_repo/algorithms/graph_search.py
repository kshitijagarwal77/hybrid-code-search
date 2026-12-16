"""Shortest-path and topological dependency resolution algorithms."""

from __future__ import annotations

from collections import deque
import heapq


def dijkstra_shortest_paths(
    graph: dict[str, list[tuple[str, float]]],
    source: str,
) -> dict[str, float]:
    """Compute single-source shortest path distances on non-negative weighted graphs."""
    dist: dict[str, float] = {source: 0.0}
    pq: list[tuple[float, str]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, weight in graph.get(u, []):
            nd = d + weight
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def kahn_topological_sort(dependencies: dict[str, list[str]]) -> list[str]:
    """Order DAG tasks respecting build dependencies and detect dependency cycles."""
    indegree: dict[str, int] = {node: 0 for node in dependencies}
    reverse_adj: dict[str, list[str]] = {node: [] for node in dependencies}
    for task, prereqs in dependencies.items():
        for p in prereqs:
            indegree.setdefault(p, 0)
            reverse_adj.setdefault(p, []).append(task)
            indegree[task] += 1

    queue = deque([n for n, deg in indegree.items() if deg == 0])
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in reverse_adj.get(cur, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(indegree):
        raise ValueError("Cycle detected in task dependency graph")
    return order
