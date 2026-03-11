

import heapq
import time
import random
from typing import Dict, List, Tuple, Optional, Callable


# ──────────────────────────────────────────────────────────
# Weighted A*
# ──────────────────────────────────────────────────────────

def weighted_astar(
    graph: Dict,
    start: str,
    goal: str,
    heuristic: Callable,
    w: float = 1.5,
    logger: Optional[list] = None
) -> Tuple[Optional[List[str]], float, dict]:
    
    t0 = time.time()
    open_heap = []
    heapq.heappush(open_heap, (w * heuristic(start), 0, start, None))
    g_best = {start: 0}
    came_from = {start: None}
    closed = set()
    expansion_order = []
    nodes_expanded = 0
    frontier_sizes = []

    while open_heap:
        frontier_sizes.append(len(open_heap))
        f, g, node, parent = heapq.heappop(open_heap)
        if node in closed and g > g_best.get(node, float('inf')):
            continue
        closed.add(node)
        came_from[node] = parent
        expansion_order.append(node)
        nodes_expanded += 1
        if logger is not None:
            logger.append({'step': nodes_expanded, 'node': node,
                           'g': g, 'h': heuristic(node), 'f': f,
                           'frontier_size': len(open_heap)})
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
                f_new = new_g + w * heuristic(neighbor)
                heapq.heappush(open_heap, (f_new, new_g, neighbor, node))
                if neighbor in closed:
                    closed.discard(neighbor)

    elapsed = time.time() - t0
    return None, float('inf'), {
        'nodes_expanded': nodes_expanded, 'expansion_order': expansion_order,
        'frontier_sizes': frontier_sizes, 'cost': float('inf'),
        'path': None, 'time': elapsed
    }


def _reconstruct(came_from, start, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    return path if path and path[0] == start else None


# ──────────────────────────────────────────────────────────
# Journalisation
# ──────────────────────────────────────────────────────────

def print_log(log: list, algo_name: str = ""):
    """Affiche le journal d'exécution d'un algorithme."""
    print(f"\n{'='*60}")
    print(f"  Journal : {algo_name}")
    print(f"{'='*60}")
    print(f"{'Étape':>5} | {'Nœud':>6} | {'g':>6} | {'h':>6} | {'f':>6} | {'Frontière':>10}")
    print("-" * 60)
    for entry in log:
        print(f"{entry['step']:>5} | {entry['node']:>6} | "
              f"{entry['g']:>6.2f} | {entry['h']:>6.2f} | "
              f"{entry['f']:>6.2f} | {entry['frontier_size']:>10}")


def print_result(path, cost, stats, algo_name=""):
    """Affiche le résultat d'une recherche."""
    print(f"\n[{algo_name}]")
    print(f"  Chemin : {' -> '.join(path) if path else 'Aucun'}")
    print(f"  Coût   : {cost:.2f}")
    print(f"  Nœuds explorés : {stats['nodes_expanded']}")
    print(f"  Temps  : {stats['time']*1000:.3f} ms")


# ──────────────────────────────────────────────────────────
# Générateur de graphes aléatoires
# ──────────────────────────────────────────────────────────

def generate_random_graph(
    n_nodes: int = 10,
    edge_prob: float = 0.3,
    max_cost: int = 20,
    seed: int = 42
) -> Tuple[Dict, str, str]:
   
    random.seed(seed)
    nodes = [str(i) for i in range(n_nodes)]
    graph = {n: [] for n in nodes}

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j and random.random() < edge_prob:
                cost = random.randint(1, max_cost)
                graph[nodes[i]].append((nodes[j], cost))

    # S'assurer qu'il y a un chemin start -> goal (chaîne directe)
    start, goal = nodes[0], nodes[-1]
    for i in range(n_nodes - 1):
        if not any(v == nodes[i+1] for v, _ in graph[nodes[i]]):
            graph[nodes[i]].append((nodes[i+1], random.randint(1, max_cost)))

    return graph, start, goal


def trivial_heuristic(node):
   
    return 0
