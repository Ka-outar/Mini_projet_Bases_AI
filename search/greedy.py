

import heapq
import time
from typing import Dict, List, Tuple, Optional, Callable


def greedy_bfs(
    graph: Dict,
    start: str,
    goal: str,
    heuristic: Callable,
    logger: Optional[list] = None
) -> Tuple[Optional[List[str]], float, dict]:
    
    t0 = time.time()

    open_heap = [(heuristic(start), start, None, 0)]
    visited = set()
    came_from = {start: (None, 0)}
    expansion_order = []
    frontier_sizes = []
    nodes_expanded = 0

    while open_heap:
        frontier_sizes.append(len(open_heap))
        h, node, parent, g = heapq.heappop(open_heap)

        if node in visited:
            continue

        visited.add(node)
        came_from[node] = (parent, g)
        expansion_order.append(node)
        nodes_expanded += 1

        if logger is not None:
            logger.append({
                'step': nodes_expanded,
                'node': node,
                'g': g,
                'h': h,
                'f': h,
                'frontier_size': len(open_heap)
            })

        if node == goal:
            path = _reconstruct(came_from, start, goal)
            real_cost = came_from[goal][1]
            elapsed = time.time() - t0
            return path, real_cost, {
                'nodes_expanded': nodes_expanded,
                'expansion_order': expansion_order,
                'frontier_sizes': frontier_sizes,
                'cost': real_cost, 'path': path, 'time': elapsed
            }

        if node not in graph:
            continue

        for neighbor, cost in graph[node]:
            if neighbor not in visited:
                new_g = g + cost
                heapq.heappush(open_heap, (heuristic(neighbor), neighbor, node, new_g))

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
        node = came_from.get(node, (None, 0))[0]
    path.reverse()
    return path if path and path[0] == start else None
