
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')

from search.astar import astar
from search.ucs import ucs
from search.greedy import greedy_bfs
from search.utils import weighted_astar, print_log, print_result
from markov.absorbing_chain import analyze, print_analysis
from markov.simulation import (monte_carlo, print_monte_carlo,
    plot_markov_chain, plot_fundamental_matrix,
    plot_monte_carlo_convergence, plot_sensitivity)
from experiments.benchmarks import (
    GRAPH_COURS, H_ADMISSIBLE, H_ADM_NON_COH, H_NON_ADM, make_h,
    run_all_algorithms, plot_graph, plot_simulation, plot_comparison,
    plot_weighted, plot_heuristics, plot_random_benchmarks)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def partie_ii():
    print("\n" + "█"*70)
    print("  PARTIE II — Simulation pas à pas")
    print("  Graphe : S->A(1), S->B(4), A->C(2), A->D(5), B->D(1), C->G(5), D->G(3)")
    print("  Heuristique admissible : h(S)=8, h(A)=7, h(B)=4, h(C)=5, h(D)=3, h(G)=0")
    print("█"*70)
    h = make_h(H_ADMISSIBLE)
    log_g, log_a = [], []
    path_g, cost_g, stats_g = greedy_bfs(GRAPH_COURS,'S','G',h,log_g)
    path_a, cost_a, stats_a = astar(GRAPH_COURS,'S','G',h,log_a)
    print("\n── Greedy Best-First ──")
    print_log(log_g, "Greedy"); print_result(path_g, cost_g, stats_g, "Greedy")
    print("\n── A* ──")
    print_log(log_a, "A*"); print_result(path_a, cost_a, stats_a, "A*")
    print(f"\n  Note : Les deux chemins S->A->C->G et S->B->D->G ont le même coût optimal = 8")
    print("  [Figures 1-2 : graphe + simulation]")
    plot_graph(); plot_simulation()

def partie_iii_iv():
    print("\n" + "█"*70)
    print("  PARTIES III & IV — Benchmarks")
    print("█"*70)
    run_all_algorithms(GRAPH_COURS,'S','G',H_ADMISSIBLE,"Graphe du cours")
    h = make_h(H_ADMISSIBLE)
    print("\n── Weighted A* ──")
    print(f"  {'w':>5} | {'Coût':>6} | {'Noeuds':>6} | Chemin")
    print("  "+"-"*40)
    for w in [1.0,1.25,1.5,2.0,3.0,5.0]:
        path,cost,stats=weighted_astar(GRAPH_COURS,'S','G',h,w=w)
        p=" -> ".join(path) if path else "—"
        print(f"  {w:>5.2f} | {cost:>6.2f} | {stats['nodes_expanded']:>6} | {p}")
    print("\n  [Figures 3-6]")
    plot_comparison(); plot_weighted(); plot_heuristics(); plot_random_benchmarks()

def partie_v():
    print("\n" + "█"*70)
    print("  PARTIE V — Chaîne de Markov")
    print("█"*70)
    results = analyze(p=0.5, start_state=2)
    print_analysis(results)
    print("\n── Monte Carlo (100 000 essais) ──")
    sim = monte_carlo(start=2, p=0.5, n_trials=100_000)
    print_monte_carlo(sim, results)
    print("\n  [Figures 7-10]")
    plot_markov_chain(); plot_fundamental_matrix()
    plot_monte_carlo_convergence(); plot_sensitivity()

def main():
    print("\n" + "░"*70)
    print("  MINI-PROJET : Recherche Heuristique & MDP")
    print("  ENSET Mohammedia — Master SDIA 2025-2026")
    print("░"*70)
    partie_ii()
    partie_iii_iv()
    partie_v()
    print("\n" + "░"*70)
    print("  Terminé ! 10 figures dans : outputs/")
    for i in range(1,11):
        names={1:"graphe",2:"simulation",3:"comparaison",4:"weighted_astar",
               5:"heuristiques",6:"benchmark_random",7:"markov_chain",
               8:"matrice_fondamentale",9:"monte_carlo",10:"sensibilite"}
        print(f"  fig{i}_{names[i]}.png")
    print("░"*70 + "\n")

if __name__ == "__main__":
    main()
