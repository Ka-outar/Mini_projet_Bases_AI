

import numpy as np


def build_transition_matrix(p: float = 0.5) -> np.ndarray:
    
    q = 1 - p
    n = 7
    P = np.zeros((n, n))

    # États absorbants (restes sur place)
    P[0, 0] = 1.0
    P[6, 6] = 1.0

    # États transitoires 1..5
    for i in range(1, 6):
        P[i, i + 1] = p   # gain
        P[i, i - 1] = q   # perte

    return P


def canonical_form(P: np.ndarray):
   
    # Indices absorbants: 0, 6 → positions 0,1 dans P_canon
    # Indices transitoires: 1,2,3,4,5 → positions 2..6 dans P_canon
    absorbing = [0, 6]
    transient = [1, 2, 3, 4, 5]
    order = absorbing + transient

    P_canon = P[np.ix_(order, order)]

    n_abs = len(absorbing)
    n_tr = len(transient)

    # I (n_abs x n_abs)
    # 0 (n_abs x n_tr)
    # R (n_tr x n_abs)
    # Q (n_tr x n_tr)
    R = P_canon[n_abs:, :n_abs]
    Q = P_canon[n_abs:, n_abs:]

    return P_canon, Q, R


def fundamental_matrix(Q: np.ndarray) -> np.ndarray:
    
    I = np.eye(Q.shape[0])
    return np.linalg.inv(I - Q)


def absorption_probabilities(N: np.ndarray, R: np.ndarray) -> np.ndarray:
    
    return N @ R


def expected_absorption_time(N: np.ndarray) -> np.ndarray:
   
    return N @ np.ones(N.shape[1])


def analyze(p: float = 0.5, start_state: int = 2):
    
    P = build_transition_matrix(p)
    P_canon, Q, R = canonical_form(P)
    N = fundamental_matrix(Q)
    B = absorption_probabilities(N, R)
    t = expected_absorption_time(N)

    # L'état start_state correspond à l'index (start_state - 1) dans les transitoires
    idx = start_state - 1  # transitoires indexés 0..4 pour états 1..5

    results = {
        'P': P,
        'P_canon': P_canon,
        'Q': Q,
        'R': R,
        'N': N,
        'B': B,
        't': t,
        'p_absorb_0': B[idx, 0],   # prob d'absorption en 0
        'p_absorb_6': B[idx, 1],   # prob d'absorption en 6
        'expected_time': t[idx],
        'start_state': start_state,
        'p': p
    }
    return results


def print_analysis(results: dict):
    """Affiche les résultats de l'analyse."""
    s = results['start_state']
    p = results['p']
    print(f"\n{'='*60}")
    print(f"  Chaîne de Markov Absorbante — Ruine du Joueur")
    print(f"  p={p}, q={1-p}, état initial = {s}")
    print(f"{'='*60}")

    print("\n── Matrice de transition P ──")
    P = results['P']
    print("     " + "  ".join(f"{i:5d}" for i in range(7)))
    for i in range(7):
        row = "  ".join(f"{P[i,j]:5.2f}" for j in range(7))
        print(f"  {i}: {row}")

    print("\n── Matrice Q (états transitoires 1-5) ──")
    Q = results['Q']
    labels = [1, 2, 3, 4, 5]
    print("     " + "  ".join(f"{l:5d}" for l in labels))
    for i, li in enumerate(labels):
        row = "  ".join(f"{Q[i,j]:5.2f}" for j in range(5))
        print(f"  {li}: {row}")

    print("\n── Matrice fondamentale N = (I-Q)^{-1} ──")
    N = results['N']
    print("     " + "  ".join(f"{l:7d}" for l in labels))
    for i, li in enumerate(labels):
        row = "  ".join(f"{N[i,j]:7.4f}" for j in range(5))
        print(f"  {li}: {row}")

    print("\n── Probabilités d'absorption B = N*R ──")
    B = results['B']
    print(f"  {'État':>5} | {'P(→0)':>8} | {'P(→6)':>8}")
    print("  " + "-"*30)
    for i, li in enumerate(labels):
        print(f"  {li:>5} | {B[i,0]:>8.4f} | {B[i,1]:>8.4f}")

    print(f"\n── Résultats pour départ en état {s} ──")
    print(f"  P(ruine, absorption en 0) = {results['p_absorb_0']:.6f}")
    print(f"  P(succès, absorption en 6) = {results['p_absorb_6']:.6f}")
    print(f"  Espérance du temps d'absorption = {results['expected_time']:.4f} étapes")
