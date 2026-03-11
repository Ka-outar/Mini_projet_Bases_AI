
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

from search.astar import astar
from search.ucs import ucs
from search.greedy import greedy_bfs
from search.utils import weighted_astar, generate_random_graph

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE, 'outputs')
DATA_DIR   = os.path.join(BASE, 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# ── Palette ──────────────────────────────────────────────────────────────
NAVY   = '#1A2B5F'
TEAL   = '#028090'
ORANGE = '#E67E22'
GREEN  = '#27AE60'
RED    = '#E74C3C'
PURPLE = '#8E44AD'
GRAY   = '#555555'
LGRAY  = '#ECEFF1'

plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.alpha':        0.25,
    'grid.linestyle':    '--',
    'figure.dpi':        150,
    'savefig.dpi':       150,
    'savefig.bbox':      'tight',
    'savefig.facecolor': 'white',
})

# ── Graphe et heuristiques ───────────────────────────────────────────────
GRAPH_COURS = {
    'S': [('A', 1), ('B', 4)],
    'A': [('C', 2), ('D', 5)],
    'B': [('D', 1)],
    'C': [('G', 5)],
    'D': [('G', 3)],
    'G': []
}
H_ADMISSIBLE  = {'S': 8, 'A': 7, 'B': 4, 'C': 5, 'D': 3, 'G': 0}
H_ADM_NON_COH = {'S': 8, 'A': 5, 'B': 4, 'C': 5, 'D': 3, 'G': 0}
H_NON_ADM     = {'S': 12,'A':10, 'B': 7, 'C': 8, 'D': 5, 'G': 0}

def make_h(hd): return lambda n: hd.get(n, 0)

def save(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path)
    plt.close('all')
    print(f"  => outputs/{filename}")

# ══════════════════════════════════════════════════════════════════
# FIG 1 : Graphe du cours (TikZ-style avec matplotlib)
# ══════════════════════════════════════════════════════════════════
def plot_graph():
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(-0.8, 11); ax.set_ylim(-2.5, 3.5); ax.axis('off')
    ax.set_title("Graphe orienté pondéré du cours — Support du module",
                 fontsize=15, fontweight='bold', color=NAVY, pad=12)

    pos = {'S':(0,0.5), 'A':(3.2,2.2), 'B':(3.2,-1.2),
           'C':(6.5,2.2), 'D':(6.5,-1.2), 'G':(9.7,0.5)}
    H   = H_ADMISSIBLE
    edges = [('S','A',1),('S','B',4),('A','C',2),
             ('A','D',5),('B','D',1),('C','G',5),('D','G',3)]

    # Arcs avec flèches
    for u,v,w in edges:
        x1,y1 = pos[u]; x2,y2 = pos[v]
        ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
            arrowprops=dict(arrowstyle="-|>", color='#34495E', lw=2,
                mutation_scale=20, connectionstyle="arc3,rad=0.0"))
        mx,my = (x1+x2)/2,(y1+y2)/2
        ax.text(mx, my, str(w), fontsize=13, color=ORANGE, fontweight='bold',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.25', fc='white',
                          ec=ORANGE, lw=1.2, alpha=0.95))

    # Noeuds
    for node,(x,y) in pos.items():
        if node == 'S':   fc, ec, lw = RED,   RED,   3
        elif node == 'G': fc, ec, lw = GREEN, GREEN, 3
        else:             fc, ec, lw = TEAL,  NAVY,  2
        circle = plt.Circle((x,y), 0.42, color=fc, zorder=5,
                             linewidth=lw, edgecolor=ec)
        ax.add_patch(circle)
        ax.text(x, y, node, fontsize=16, fontweight='bold', color='white',
                ha='center', va='center', zorder=6)
        # Heuristique sous le noeud
        yh = y - 0.75 if node not in ['D'] else y + 0.75
        ax.text(x, yh, f"h = {H[node]}", fontsize=10, color=NAVY,
                ha='center', va='center', style='italic',
                bbox=dict(boxstyle='round,pad=0.2', fc='#EBF5FB',
                          ec=TEAL, lw=0.8, alpha=0.9))

    # Légende
    legend_handles = [
        mpatches.Patch(color=RED,    label='État initial S'),
        mpatches.Patch(color=GREEN,  label='État but G'),
        mpatches.Patch(color=TEAL,   label='État intermédiaire'),
        mpatches.Patch(color=ORANGE, label='Coût de transition'),
    ]
    ax.legend(handles=legend_handles, loc='lower left',
              fontsize=9.5, framealpha=0.9, edgecolor=NAVY)

    # Chemins optimaux
    ax.text(4.8, -2.1,
        "Chemins optimaux (coût = 8) :   "
        "S→A→C→G   et   S→B→D→G",
        ha='center', fontsize=10, color=GRAY,
        style='italic',
        bbox=dict(boxstyle='round,pad=0.4', fc='#FFF9E6',
                  ec=ORANGE, lw=1, alpha=0.9))
    plt.tight_layout()
    save("fig1_graphe.png")


# ══════════════════════════════════════════════════════════════════
# FIG 2 : Simulation pas à pas
# ══════════════════════════════════════════════════════════════════
def plot_simulation():
    h = make_h(H_ADMISSIBLE)
    log_g, log_a = [], []
    path_g, cost_g, _ = greedy_bfs(GRAPH_COURS,'S','G',h,log_g)
    path_a, cost_a, _ = astar(GRAPH_COURS,'S','G',h,log_a)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("Simulation pas à pas sur le graphe du cours",
                 fontsize=14, fontweight='bold', color=NAVY, y=1.01)

    configs = [
        (axes[0], log_g, path_g, cost_g,
         "Greedy Best-First   [f(n) = h(n)]", ORANGE),
        (axes[1], log_a, path_a, cost_a,
         "A*   [f(n) = g(n) + h(n)]",         GREEN),
    ]
    for ax, log, path, cost, title, col in configs:
        ax.axis('off')
        ax.set_title(title, fontsize=12, fontweight='bold',
                     color=col, pad=8)

        headers = ["Étape","Nœud","g(n)","h(n)","f(n)","Taille OPEN"]
        cw      = [0.10, 0.12, 0.12, 0.12, 0.12, 0.32]
        cx      = [sum(cw[:i]) for i in range(len(cw))]
        rh = 0.13

        # En-tête coloré
        for ci,(txt,w) in enumerate(zip(headers,cw)):
            ax.add_patch(plt.Rectangle(
                (cx[ci], 1-rh), w*0.97, rh*0.9,
                fc=NAVY, ec='white', lw=0.8, zorder=3))
            ax.text(cx[ci]+w/2, 1-rh/2, txt,
                    ha='center', va='center', fontsize=9,
                    color='white', fontweight='bold', zorder=4)

        # Lignes données
        row_bg = ['#FFF3E0','white'] if col==ORANGE else ['#E8F8F5','white']
        for ri,entry in enumerate(log):
            y = 1-(ri+2)*rh
            bg = '#D5F5E3' if entry['node']=='G' else row_bg[ri%2]
            vals = [str(entry['step']), entry['node'],
                    f"{entry['g']:.0f}", f"{entry['h']:.0f}",
                    f"{entry['f']:.0f}", str(entry['frontier_size'])]
            for ci,(v,w) in enumerate(zip(vals,cw)):
                ax.add_patch(plt.Rectangle(
                    (cx[ci],y), w*0.97, rh*0.9,
                    fc=bg, ec='#DDDDDD', lw=0.3, zorder=2))
                is_node = ci==1
                ax.text(cx[ci]+w/2, y+rh/2, v,
                        ha='center', va='center', fontsize=9.5,
                        color=col if is_node else GRAY,
                        fontweight='bold' if is_node else 'normal',
                        zorder=3)

        # Résumé final
        ry = 1-(len(log)+2)*rh-0.06
        chm = "→".join(path) if path else "?"
        ax.text(0.5, ry,
                f"Chemin : {chm}     Coût = {cost}     "
                f"Nœuds développés : {len(log)}",
                ha='center', va='top', fontsize=10,
                fontweight='bold', color=col,
                bbox=dict(boxstyle='round,pad=0.4',
                          fc='#FFFDE7' if col==ORANGE else '#E8F8F5',
                          ec=col, lw=1.8))
        ax.set_xlim(-0.02,1.02)
        ax.set_ylim(ry-0.06, 1.06)

    plt.tight_layout()
    save("fig2_simulation.png")


# ══════════════════════════════════════════════════════════════════
# FIG 3 : Comparaison 5 algorithmes — barres groupées
# ══════════════════════════════════════════════════════════════════
def plot_comparison():
    h = make_h(H_ADMISSIBLE)
    algos  = ['UCS', 'Greedy', 'A*', 'W-A*\nw=1.5', 'W-A*\nw=2.0']
    colors = [TEAL, ORANGE, GREEN, PURPLE, RED]
    costs, nodes, times = [], [], []

    runs = [
        (ucs,           dict(graph=GRAPH_COURS, start='S', goal='G')),
        (greedy_bfs,    dict(graph=GRAPH_COURS, start='S', goal='G', heuristic=h)),
        (astar,         dict(graph=GRAPH_COURS, start='S', goal='G', heuristic=h)),
        (weighted_astar,dict(graph=GRAPH_COURS, start='S', goal='G', heuristic=h, w=1.5)),
        (weighted_astar,dict(graph=GRAPH_COURS, start='S', goal='G', heuristic=h, w=2.0)),
    ]
    for fn, kw in runs:
        _, c, s = fn(**kw)
        costs.append(c); nodes.append(s['nodes_expanded'])
        times.append(s['time']*1000)

    # Sauvegarder dans data/
    data = {'algorithmes': algos, 'couts': costs, 'noeuds': nodes, 'temps_ms': times}
    with open(os.path.join(DATA_DIR,'benchmark_cours.json'),'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Comparaison des algorithmes — Graphe du cours",
                 fontsize=14, fontweight='bold', color=NAVY)

    datasets = [
        (axes[0], costs, "Coût du chemin", f"Optimal = 8", 8),
        (axes[1], nodes, "Nœuds développés", None, None),
        (axes[2], times, "Temps (ms)", None, None),
    ]
    x = np.arange(len(algos))
    bar_w = 0.55

    for ax, vals, ylabel, annot, opt_val in datasets:
        bars = ax.bar(x, vals, width=bar_w, color=colors,
                      edgecolor='white', linewidth=1.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height() + max(vals)*0.02,
                    f"{v:.3f}" if max(vals)<1 else str(int(v)),
                    ha='center', va='bottom',
                    fontweight='bold', fontsize=11, color=GRAY)
        if opt_val:
            ax.axhline(opt_val, color=GREEN, ls='--', lw=2,
                       label=f'Optimal = {opt_val}', zorder=2)
            ax.legend(fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(algos, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(0, max(vals)*1.30)
        if annot:
            ax.set_title(annot, fontsize=11,
                         fontweight='bold', color=NAVY)

    axes[0].set_title("Coût de la solution", fontweight='bold', color=NAVY)
    axes[1].set_title("Nœuds développés",    fontweight='bold', color=NAVY)
    axes[2].set_title("Temps d'exécution",   fontweight='bold', color=NAVY)
    plt.tight_layout()
    save("fig3_comparaison.png")


# ══════════════════════════════════════════════════════════════════
# FIG 4 : Weighted A* — impact de w
# ══════════════════════════════════════════════════════════════════
def plot_weighted():
    h = make_h(H_ADMISSIBLE)
    w_vals   = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
    costs, nodes, guarantees = [], [], []
    optimal = 8
    records = []

    for w in w_vals:
        _, c, s = weighted_astar(GRAPH_COURS,'S','G',h, w=w)
        costs.append(c); nodes.append(s['nodes_expanded'])
        guarantees.append(w * optimal)
        records.append({'w': w, 'cout': c, 'noeuds': s['nodes_expanded'],
                        'garantie': w*optimal})

    with open(os.path.join(DATA_DIR,'weighted_astar.json'),'w') as f:
        json.dump(records, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Weighted A*  —  $f_w(n) = g(n) + w \\cdot h(n)$",
                 fontsize=14, fontweight='bold', color=NAVY)

    # --- Sous-figure gauche : Coût vs w (barres) ---
    ax = axes[0]
    bar_w = 0.4
    x = np.arange(len(w_vals))
    bars = ax.bar(x - bar_w/2, costs, bar_w,
                  color=[GREEN if c==optimal else RED for c in costs],
                  edgecolor='white', lw=1.5, label='Coût trouvé', zorder=3)
    ax.bar(x + bar_w/2, guarantees, bar_w,
           color='#BDC3C7', edgecolor='white', lw=1.5,
           label=f'Garantie (≤ w×{optimal})', zorder=3)
    for bar,v in zip(bars,costs):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.2, str(int(v)),
                ha='center', va='bottom', fontweight='bold',
                fontsize=11, color=NAVY)
    ax.axhline(optimal, color=GREEN, ls='--', lw=2,
               label=f'Optimal = {optimal}', zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"w={w}" for w in w_vals], fontsize=10)
    ax.set_ylabel("Coût du chemin", fontsize=11)
    ax.set_title("Coût vs. Garantie", fontweight='bold', color=NAVY)
    ax.set_ylim(0, max(guarantees)*1.25)
    ax.legend(fontsize=9)

    # --- Sous-figure droite : Nœuds développés ---
    ax2 = axes[1]
    ax2.plot(w_vals, nodes, 'o-', color=TEAL, lw=2.5, ms=9,
             label='Nœuds développés', zorder=3)
    ax2.fill_between(w_vals, nodes, alpha=0.15, color=TEAL)
    for wv, n in zip(w_vals, nodes):
        ax2.annotate(f" {n}", (wv, n),
                     textcoords="offset points", xytext=(6,4),
                     fontsize=10, color=TEAL, fontweight='bold')
    ax2.axhline(nodes[0], color=GREEN, ls='--', lw=1.5,
                label=f'A* (w=1) = {nodes[0]} nœuds', alpha=0.7)
    ax2.set_xlabel("Paramètre w", fontsize=11)
    ax2.set_ylabel("Nœuds développés", fontsize=11)
    ax2.set_title("Nœuds vs. w", fontweight='bold', color=NAVY)
    ax2.set_ylim(0, max(nodes)*1.4)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    save("fig4_weighted_astar.png")


# ══════════════════════════════════════════════════════════════════
# FIG 5 : Impact de la qualité de l'heuristique
# ══════════════════════════════════════════════════════════════════
def plot_heuristics():
    hconfigs = [
        ("$h_1$ Adm.+Coh.", H_ADMISSIBLE),
        ("$h_2$ Adm.\nnon Coh.",  H_ADM_NON_COH),
        ("$h_3$ Non\nadmissible",  H_NON_ADM),
    ]
    gc, gn, ac, an = [], [], [], []
    records = []
    for label, hd in hconfigs:
        hf = make_h(hd)
        _, cg, sg = greedy_bfs(GRAPH_COURS,'S','G',hf)
        _, ca, sa = astar(GRAPH_COURS,'S','G',hf)
        gc.append(cg); gn.append(sg['nodes_expanded'])
        ac.append(ca); an.append(sa['nodes_expanded'])
        records.append({'heuristique': label.replace('$','').replace('\n',' '),
                        'greedy_cout': cg, 'greedy_noeuds': sg['nodes_expanded'],
                        'astar_cout': ca,  'astar_noeuds':  sa['nodes_expanded']})

    with open(os.path.join(DATA_DIR,'impact_heuristiques.json'),'w') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    labels = [c[0] for c in hconfigs]
    x  = np.arange(len(labels))
    bw = 0.32

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Impact de la qualité de l'heuristique sur A* et Greedy",
                 fontsize=14, fontweight='bold', color=NAVY)

    for ax, gv, av, ylabel, title, ymax_extra in [
        (axes[0], gc, ac, "Coût du chemin",   "Coût de la solution", 2),
        (axes[1], gn, an, "Nœuds développés", "Nœuds développés",   3),
    ]:
        b1 = ax.bar(x-bw/2, gv, bw, label='Greedy Best-First',
                    color=ORANGE, edgecolor='white', lw=1.5, zorder=3)
        b2 = ax.bar(x+bw/2, av, bw, label='A*',
                    color=GREEN,  edgecolor='white', lw=1.5, zorder=3)
        for bars in [b1, b2]:
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x()+bar.get_width()/2,
                        v + max(max(gv),max(av))*0.02,
                        str(int(v)),
                        ha='center', va='bottom',
                        fontweight='bold', fontsize=12)
        if ylabel == "Coût du chemin":
            ax.axhline(8, color=GREEN, ls='--', lw=2,
                       alpha=0.7, label='Optimal = 8')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontweight='bold', color=NAVY)
        ax.set_ylim(0, max(max(gv),max(av)) + ymax_extra)
        ax.legend(fontsize=10)

    plt.tight_layout()
    save("fig5_heuristiques.png")


# ══════════════════════════════════════════════════════════════════
# FIG 6 : Scalabilité sur graphes aléatoires (E2)
# ══════════════════════════════════════════════════════════════════
def plot_random_benchmarks(sizes=(10,20,50,100), n_runs=5):
    h0 = lambda n: 0
    u_nodes, a_nodes = [], []
    u_times, a_times = [], []
    records = []

    for n in sizes:
        graph, start, goal = generate_random_graph(n_nodes=n, seed=42)
        r = {}
        for name, fn, kw in [
            ('ucs',  ucs,  dict(graph=graph, start=start, goal=goal)),
            ('astar',astar,dict(graph=graph, start=start, goal=goal, heuristic=h0)),
        ]:
            t_list, nd = [], 0
            for _ in range(n_runs):
                _, _, s = fn(**kw)
                t_list.append(s['time']*1000); nd = s['nodes_expanded']
            r[name] = {'noeuds': nd, 'temps_ms': sum(t_list)/n_runs}
        u_nodes.append(r['ucs']['noeuds']);  a_nodes.append(r['astar']['noeuds'])
        u_times.append(r['ucs']['temps_ms']);a_times.append(r['astar']['temps_ms'])
        records.append({'taille': n, **r})

    with open(os.path.join(DATA_DIR,'benchmark_random.json'),'w') as f:
        json.dump(records, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Scalabilité — Graphes aléatoires (Extension E2)",
                 fontsize=14, fontweight='bold', color=NAVY)

    for ax, uv, av, ylabel, title in [
        (axes[0], u_nodes, a_nodes, "Nœuds développés",  "Nœuds vs taille du graphe"),
        (axes[1], u_times, a_times, "Temps moyen (ms)",  "Temps d'exécution"),
    ]:
        ax.plot(sizes, uv, 'o-', color=TEAL,  lw=2.5, ms=9, label='UCS', zorder=3)
        ax.plot(sizes, av, 's-', color=GREEN, lw=2.5, ms=9, label='A* (h=0)', zorder=3)
        ax.fill_between(sizes, uv, alpha=0.10, color=TEAL)
        ax.fill_between(sizes, av, alpha=0.10, color=GREEN)
        for xi, (u,a) in zip(sizes, zip(uv, av)):
            ax.annotate(str(u), (xi,u), textcoords="offset points",
                        xytext=(0,7), fontsize=9, color=TEAL, ha='center')
            ax.annotate(str(a), (xi,a), textcoords="offset points",
                        xytext=(0,-14), fontsize=9, color=GREEN, ha='center')
        ax.set_xlabel("Nombre de nœuds du graphe", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontweight='bold', color=NAVY)
        ax.legend(fontsize=10)

    plt.tight_layout()
    save("fig6_benchmark_random.png")


# ══════════════════════════════════════════════════════════════════
# Fonctions utilitaires console
# ══════════════════════════════════════════════════════════════════
def run_all_algorithms(graph, start, goal, h_dict, label=""):
    h = make_h(h_dict)
    results = {}
    for name, fn, kw in [
        ("UCS",        ucs,          dict(graph=graph, start=start, goal=goal)),
        ("Greedy",     greedy_bfs,   dict(graph=graph, start=start, goal=goal, heuristic=h)),
        ("A*",         astar,        dict(graph=graph, start=start, goal=goal, heuristic=h)),
        ("W-A*(1.5)",  weighted_astar,dict(graph=graph, start=start, goal=goal, heuristic=h, w=1.5)),
        ("W-A*(2.0)",  weighted_astar,dict(graph=graph, start=start, goal=goal, heuristic=h, w=2.0)),
    ]:
        path, cost, stats = fn(**kw)
        results[name] = {'path': path, 'cost': cost,
                         'nodes': stats['nodes_expanded'],
                         'time':  stats['time']}
    if label:
        print(f"\n{'─'*72}\n  {label}\n{'─'*72}")
        print(f"  {'Algo':<12}|{'Coût':>8}|{'Nœuds':>7}|{'Temps(ms)':>10}| Chemin")
        print("  "+"-"*72)
        for a, r in results.items():
            p = " -> ".join(r['path']) if r['path'] else "Aucun"
            print(f"  {a:<12}|{r['cost']:>8.2f}|{r['nodes']:>7}|"
                  f"{r['time']*1000:>10.3f}| {p}")
    return results


if __name__ == "__main__":
    print("\n=== Benchmarks & Visualisations ===\n")
    run_all_algorithms(GRAPH_COURS,'S','G', H_ADMISSIBLE,
                       "Graphe du cours — h admissible+cohérente")
    print("\nGénération des figures dans outputs/ ...")
    plot_graph()
    plot_simulation()
    plot_comparison()
    plot_weighted()
    plot_heuristics()
    plot_random_benchmarks()
    print(f"\nFichiers JSON sauvegardés dans data/")
    print("Terminé.")
