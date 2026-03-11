# Mini-Projet — Recherche Heuristique, A* et MDP
## ENSET Mohammedia — Master SDIA 2025-2026

## Installation
```bash
pip install numpy matplotlib
```

## Exécution
```bash
cd project
python main.py        # Lance tout : simulations + figures + benchmarks
```

## Structure
```
project/
├── main.py                    # Point d'entrée principal
├── search/
│   ├── astar.py               # A* complet (OPEN/CLOSED, réouvertures, log)
│   ├── ucs.py                 # Uniform Cost Search
│   ├── greedy.py              # Greedy Best-First Search
│   └── utils.py               # Weighted A*, journalisation, graphes aléatoires
├── markov/
│   ├── absorbing_chain.py     # Calcul analytique : P, Q, R, N, B, t
│   └── simulation.py          # Monte Carlo (100k essais) + figures 7-10
├── experiments/
│   ├── benchmarks.py          # Figures 1-6 + benchmarks comparatifs
│   └── graphs.py              # Définitions des graphes de test
├── data/                      # Résultats JSON sauvegardés automatiquement
│   ├── benchmark_cours.json   # Résultats des 5 algos sur le graphe du cours
│   ├── benchmark_random.json  # Scalabilité sur graphes aléatoires
│   ├── weighted_astar.json    # Impact de w sur Weighted A*
│   ├── impact_heuristiques.json # Effet du type d'heuristique
│   ├── monte_carlo_convergence.json # Convergence Monte Carlo
│   └── sensibilite_markov.json     # Sensibilité E[T] et p asymétrique
├── outputs/                   # Figures PNG générées (fig1..fig10)
└── README.md
```

## Graphe du cours (image du prof)
```
S->A(1), S->B(4), A->C(2), A->D(5), B->D(1), C->G(5), D->G(3)
Heuristique: h(S)=8, h(A)=7, h(B)=4, h(C)=5, h(D)=3, h(G)=0
Chemins optimaux (coût=8): S->A->C->G  et  S->B->D->G
```

## Résultats clés
| Algorithme   | Chemin         | Coût | Nœuds | Optimal |
|--------------|----------------|------|-------|---------|
| UCS          | S→A→C→G        | 8    | 6     | Oui     |
| Greedy       | S→B→D→G        | 8    | 4     | Oui*    |
| A*           | S→A→C→G        | 8    | 6     | Oui     |
| W-A* (w=1.5) | S→B→D→G        | 8    | 4     | Oui (w-opt) |

(*) Optimal par coïncidence sur ce graphe.

## Chaîne de Markov (départ état 2, p=0.5)
- P(ruine)   = 2/3 ≈ 0.6667
- P(succès)  = 1/3 ≈ 0.3333
- E[T]       = 8.0 étapes
- Monte Carlo (100k): erreur < 0.001
