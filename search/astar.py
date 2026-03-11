

import heapq
import time
from typing import Dict, List, Tuple, Optional, Callable


def astar(
    graph: Dict,
    start: str,
    goal: str,
    heuristic: Callable,
    logger: Optional[list] = None
) -> Tuple[Optional[List[str]], float, dict]:
    
    t0 = time.time()

    # OPEN: file de priorité (f, g, nœud, parent)
    open_heap = []
    heapq.heappush(open_heap, (heuristic(start), 0, start, None))

    # Meilleurs g connus
    g_best = {start: 0}
    # Parent pour reconstruction
    came_from = {start: None}
    # CLOSED
    closed = set()

    expansion_order = []
    frontier_sizes = []
    nodes_expanded = 0

    while open_heap:
        frontier_sizes.append(len(open_heap))
        f, g, node, parent = heapq.heappop(open_heap)

        # Si déjà traité avec un meilleur coût, ignorer
        if node in closed and g > g_best.get(node, float('inf')):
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
                'h': heuristic(node),
                'f': f,
                'frontier_size': len(open_heap)
            })

        if node == goal:
            path = _reconstruct_path(came_from, start, goal)
            elapsed = time.time() - t0
            stats = {
                'nodes_expanded': nodes_expanded,
                'expansion_order': expansion_order,
                'frontier_sizes': frontier_sizes,
                'cost': g,
                'path': path,
                'time': elapsed
            }
            return path, g, stats

        if node not in graph:
            continue

        for neighbor, cost in graph[node]:
            new_g = g + cost
            if new_g < g_best.get(neighbor, float('inf')):
                g_best[neighbor] = new_g
                f_new = new_g + heuristic(neighbor)
                heapq.heappush(open_heap, (f_new, new_g, neighbor, node))
                # Réouverture si dans CLOSED (heuristique non cohérente)
                if neighbor in closed:
                    closed.discard(neighbor)

    elapsed = time.time() - t0
    stats = {
        'nodes_expanded': nodes_expanded,
        'expansion_order': expansion_order,
        'frontier_sizes': frontier_sizes,
        'cost': float('inf'),
        'path': None,
        'time': elapsed
    }
    return None, float('inf'), stats


def _reconstruct_path(came_from, start, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    if path[0] == start:
        return path
    return None
