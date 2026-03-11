

import heapq
import time
from typing import Dict, List, Tuple, Optional


def ucs(
    graph: Dict,
    start: str,
    goal: str,
    logger: Optional[list] = None
) -> Tuple[Optional[List[str]], float, dict]:
   
    t0 = time.time()

    open_heap = [(0, start, None)]
    g_best = {start: 0}
    came_from = {start: None}
    closed = set()
    expansion_order = []
    frontier_sizes = []
    nodes_expanded = 0

    while open_heap:
        frontier_sizes.append(len(open_heap))
        g, node, parent = heapq.heappop(open_heap)

        if node in closed:
            continue

        closed.add(node)
        came_from[node] = parent
        expansion_order.append(node)
        nodes_expanded += 1

        if logger is not None:
            logger.append({
                'step': nodes_expanded,
                'node': node,
                'g': g,
                'h': 0,
                'f': g,
                'frontier_size': len(open_heap)
            })

        if node == goal:
            path = _reconstruct(came_from, start, goal)
            elapsed = time.time() - t0
            return path, g, {
                'nodes_expanded': nodes_expanded,
                'expansion_order': expansion_order,
                'frontier_sizes': frontier_sizes,
                'cost': g, 'path': path, 'time': elapsed
            }

        if node not in graph:
            continue

        for neighbor, cost in graph[node]:
            new_g = g + cost
            if new_g < g_best.get(neighbor, float('inf')):
                g_best[neighbor] = new_g
                heapq.heappush(open_heap, (new_g, neighbor, node))

    elapsed = time.time() - t0
    return None, float('inf'), {
        'nodes_expanded': nodes_expanded,
        'expansion_order': expansion_order,
        'frontier_sizes': frontier_sizes,
        'cost': float('inf'), 'path': None, 'time': elapsed
    }


def _reconstruct(came_from, start, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    return path if path[0] == start else None
