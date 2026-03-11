
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
import matplotlib.gridspec as gridspec
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE, 'outputs')
DATA_DIR   = os.path.join(BASE, 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

NAVY   = '#1A2B5F'
TEAL   = '#028090'
ORANGE = '#E67E22'
GREEN  = '#27AE60'
RED    = '#E74C3C'
GRAY   = '#555555'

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
    'savefig.dpi':       150,
    'savefig.bbox':      'tight',
    'savefig.facecolor': 'white',
})

def save(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path)
    plt.close('all')
    print(f"  => outputs/{filename}")

# ── Simulation Monte Carlo ────────────────────────────────────────────────
def simulate_gambler(start, p=0.5, absorbing=(0,6), max_steps=10_000):
    state = start; steps = 0
    while state not in absorbing and steps < max_steps:
        state += 1 if random.random() < p else -1
        steps += 1
    return state, steps

def monte_carlo(start=2, p=0.5, n_trials=100_000, seed=42):
    random.seed(seed)
    count_0 = count_6 = total_steps = 0
    for _ in range(n_trials):
        fs, steps = simulate_gambler(start, p)
        total_steps += steps
        if fs == 0: count_0 += 1
        else:       count_6 += 1
    result = {
        'n_trials':               n_trials,
        'start':                  start,
        'p':                      p,
        'p_absorb_0_empirical':   count_0 / n_trials,
        'p_absorb_6_empirical':   count_6 / n_trials,
        'expected_time_empirical':total_steps / n_trials,
        'count_0': count_0, 'count_6': count_6,
    }
    return result

def print_monte_carlo(sim, analytical):
    print(f"\n{'='*65}")
    print(f"  Comparaison Analytique vs Monte Carlo")
    print(f"  n={sim['n_trials']:,}  départ={sim['start']}  p={sim['p']}")
    print(f"{'='*65}")
    for label, ana, emp in [
        ("P(absorption en 0)", analytical['p_absorb_0'],    sim['p_absorb_0_empirical']),
        ("P(absorption en 6)", analytical['p_absorb_6'],    sim['p_absorb_6_empirical']),
        ("E[temps absorption]",analytical['expected_time'],  sim['expected_time_empirical']),
    ]:
        err = abs(ana-emp)
        print(f"  {label:<24} Ana={ana:.6f}  MC={emp:.6f}  Err={err:.6f}")

# ══════════════════════════════════════════════════════════════════
# FIG 7 : Diagramme chaîne de Markov
# ══════════════════════════════════════════════════════════════════
def plot_markov_chain():
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.axis('off')
    ax.set_title("Chaîne de Markov absorbante — Problème de la Ruine du Joueur  ($p = q = 0.5$)",
                 fontsize=13, fontweight='bold', color=NAVY, pad=12)

    xs = np.linspace(0.09, 0.91, 7)
    y  = 0.55

    # Arcs p et q
    for i in range(1, 6):
        # -> droite (gain p)
        ax.annotate("", xy=(xs[i+1], y), xytext=(xs[i], y),
            arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2,
                connectionstyle="arc3,rad=-0.40", mutation_scale=18))
        ax.text((xs[i]+xs[i+1])/2, y+0.28, "p=0.5",
                fontsize=9.5, color=GREEN, ha='center', fontweight='bold')
        # -> gauche (perte q)
        ax.annotate("", xy=(xs[i-1], y), xytext=(xs[i], y),
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2,
                connectionstyle="arc3,rad=-0.40", mutation_scale=18))
        ax.text((xs[i]+xs[i-1])/2, y-0.28, "q=0.5",
                fontsize=9.5, color=RED, ha='center', fontweight='bold')

    # Boucles absorbants
    for xi, col, lbl in [(xs[0], RED, "0"), (xs[6], GREEN, "6")]:
        ax.annotate("", xy=(xi-0.015, y+0.02), xytext=(xi+0.015, y+0.02),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=2,
                connectionstyle="arc3,rad=-1.5", mutation_scale=16))
        ax.text(xi, y+0.38, "p=1", fontsize=9, color=col,
                ha='center', fontweight='bold')

    # Nœuds
    for i, s in enumerate(range(7)):
        if s == 0:   fc, ec = RED,   RED
        elif s == 6: fc, ec = GREEN, GREEN
        else:        fc, ec = TEAL,  NAVY

        circle = plt.Circle((xs[i], y), 0.055, color=fc,
                             zorder=5, linewidth=2)
        ax.add_patch(circle)
        ax.text(xs[i], y, str(s), fontsize=15, fontweight='bold',
                color='white', ha='center', va='center', zorder=6)

        label = ("État 0\n(Ruine)" if s == 0
                 else ("État 6\n(Succès)" if s == 6
                       else f"Fortune\n= {s}"))
        fs_lbl = 9.5 if s in [0,6] else 8.5
        fw_lbl = 'bold' if s in [0,6] else 'normal'
        ax.text(xs[i], y-0.55, label,
                fontsize=fs_lbl, ha='center', va='top',
                color=fc, fontweight=fw_lbl)

    ax.set_xlim(0, 1); ax.set_ylim(0, 1.1)

    # Légende
    ax.legend(handles=[
        mpatches.Patch(color=RED,   label='État absorbant 0 (Ruine)'),
        mpatches.Patch(color=GREEN, label='État absorbant 6 (Succès)'),
        mpatches.Patch(color=TEAL,  label='État transitoire {1..5}'),
    ], loc='upper right', fontsize=9.5, framealpha=0.9)

    ax.text(0.5, 0.04,
            "Départ état 2 :  P(ruine) = 2/3 ≈ 0.6667   "
            "P(succès) = 1/3 ≈ 0.3333   E[T] = 8 étapes",
            ha='center', fontsize=10.5, color=NAVY, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', fc='#EBF5FB',
                      ec=TEAL, lw=1.2))

    plt.tight_layout()
    save("fig7_markov_chain.png")


# ══════════════════════════════════════════════════════════════════
# FIG 8 : Matrice fondamentale + Probabilités d'absorption
# ══════════════════════════════════════════════════════════════════
def plot_fundamental_matrix():
    N = np.array([
        [1.6667, 1.3333, 1.0000, 0.6667, 0.3333],
        [1.3333, 2.6667, 2.0000, 1.3333, 0.6667],
        [1.0000, 2.0000, 3.0000, 2.0000, 1.0000],
        [0.6667, 1.3333, 2.0000, 2.6667, 1.3333],
        [0.3333, 0.6667, 1.0000, 1.3333, 1.6667],
    ])
    B = np.array([
        [0.8333, 0.1667], [0.6667, 0.3333],
        [0.5000, 0.5000], [0.3333, 0.6667],
        [0.1667, 0.8333],
    ])
    states = ['1', '2', '3', '4', '5']

    fig = plt.figure(figsize=(15, 6))
    fig.suptitle("Matrice fondamentale  $N = (I - Q)^{-1}$  et "
                 "probabilités d'absorption  $B = N \\cdot R$",
                 fontsize=14, fontweight='bold', color=NAVY)

    gs = gridspec.GridSpec(1, 2, width_ratios=[1.1, 1], wspace=0.35)

    # --- Heatmap de N ---
    ax1 = fig.add_subplot(gs[0])
    cmap = LinearSegmentedColormap.from_list(
        'navy_teal', ['#EBF5FB', '#028090', '#1A2B5F'])
    im = ax1.imshow(N, cmap=cmap, aspect='auto', vmin=0, vmax=3)
    ax1.set_xticks(range(5))
    ax1.set_xticklabels([f"j = {s}" for s in states], fontsize=10)
    ax1.set_yticks(range(5))
    ax1.set_yticklabels([f"i = {s}" for s in states], fontsize=10)
    ax1.set_title("$N_{ij}$ = E[nb visites en j depuis i]",
                  fontsize=11, color=NAVY, fontweight='bold')
    for i in range(5):
        for j in range(5):
            v = N[i,j]
            ax1.text(j, i, f"{v:.4f}",
                     ha='center', va='center', fontsize=10,
                     color='white' if v > 1.8 else NAVY,
                     fontweight='bold')
    cb = plt.colorbar(im, ax=ax1, shrink=0.85, pad=0.02)
    cb.set_label("Valeur $N_{ij}$", fontsize=9)
    # Encadrer ligne i=2 (état de départ demandé)
    ax1.add_patch(plt.Rectangle((-0.5, 0.5), 5, 1,
                                fill=False, edgecolor=RED,
                                lw=2.5, zorder=5))
    ax1.text(4.6, 1, "← état 2\n(demandé)", fontsize=8.5,
             color=RED, va='center', fontweight='bold')

    # --- Barres B ---
    ax2 = fig.add_subplot(gs[1])
    x  = np.arange(5)
    bw = 0.34
    b1 = ax2.bar(x - bw/2, B[:,0], bw,
                 label='P(→ 0, ruine)',   color=RED,   edgecolor='white', lw=1.5)
    b2 = ax2.bar(x + bw/2, B[:,1], bw,
                 label='P(→ 6, succès)', color=GREEN, edgecolor='white', lw=1.5)

    for bars in [b1, b2]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x()+bar.get_width()/2,
                     v + 0.015, f"{v:.4f}",
                     ha='center', va='bottom',
                     fontsize=8.5, fontweight='bold')

    # Annoter état 2
    ax2.annotate("État 2\n(demandé)",
                 xy=(1 - bw/2, B[1,0]),
                 xytext=(1.8, 0.85),
                 fontsize=9, color=RED, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=RED, lw=1.5))

    ax2.axhline(0.5, color=GRAY, ls=':', lw=1.5, alpha=0.6, label='0.5')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"État {s}" for s in states], fontsize=10)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Probabilité d'absorption", fontsize=11)
    ax2.set_title("$B = N \\cdot R$ — Probabilités d'absorption",
                  fontsize=11, color=NAVY, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper right')

    save("fig8_matrice_fondamentale.png")


# ══════════════════════════════════════════════════════════════════
# FIG 9 : Convergence Monte Carlo
# ══════════════════════════════════════════════════════════════════
def plot_monte_carlo_convergence(start=2, p=0.5, n_total=100_000, seed=42):
    random.seed(seed)
    cache = [simulate_gambler(start, p) for _ in range(n_total)]

    checkpoints = [100, 500, 1000, 5000, 10_000, 50_000, 100_000]
    p0_emp, et_emp = [], []
    for cp in checkpoints:
        sub = cache[:cp]
        p0_emp.append(sum(1 for s,_ in sub if s == 0) / cp)
        et_emp.append(np.mean([t for _, t in sub]))

    from markov.absorbing_chain import analyze
    res = analyze(p=p, start_state=start)
    ana_p0 = res['p_absorb_0']
    ana_et = res['expected_time']

    # Sauvegarder convergence dans data/
    data = [{'n': cp, 'p0_mc': float(p0e), 'et_mc': float(ete),
              'p0_ana': ana_p0, 'et_ana': ana_et}
            for cp, p0e, ete in zip(checkpoints, p0_emp, et_emp)]
    with open(os.path.join(DATA_DIR,'monte_carlo_convergence.json'),'w') as f:
        json.dump(data, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"Convergence Monte Carlo — Départ état {start}, $p = {p}$",
                 fontsize=14, fontweight='bold', color=NAVY)

    for ax, emp, ana, ylabel, title, color in [
        (axes[0], p0_emp, ana_p0,
         "P(absorption en état 0)", "Estimation de P(ruine | départ=2)", RED),
        (axes[1], et_emp, ana_et,
         "E[temps d'absorption]",  "Estimation de E[T | départ=2]",     TEAL),
    ]:
        # Zone IC 95% (borne de Hoeffding simplifiée)
        lower = [max(0, ana - 2/np.sqrt(cp)) for cp in checkpoints]
        upper = [min(1, ana + 2/np.sqrt(cp)) for cp in checkpoints]
        ax.fill_between(checkpoints, lower, upper,
                        alpha=0.20, color=GREEN, label='IC 95% théorique')

        ax.semilogx(checkpoints, emp, 'o-',
                    color=color, lw=2.5, ms=8,
                    markeredgecolor='white', markeredgewidth=1.5,
                    label='Monte Carlo', zorder=4)
        ax.axhline(ana, color=GREEN, ls='--', lw=2.2,
                   label=f'Valeur analytique = {ana:.4f}', zorder=3)

        # Annotations aux extrêmes
        ax.annotate(f"n=100\n±{abs(emp[0]-ana):.4f}",
                    xy=(checkpoints[0], emp[0]),
                    xytext=(checkpoints[0]*1.5, emp[0]+abs(emp[0]-ana)*3+0.01),
                    fontsize=8.5, color=color,
                    arrowprops=dict(arrowstyle='->', color=color, lw=1))
        ax.annotate(f"n=100k\n±{abs(emp[-1]-ana):.4f}",
                    xy=(checkpoints[-1], emp[-1]),
                    xytext=(checkpoints[-1]*0.4, emp[-1]+abs(emp[0]-ana)*2+0.01),
                    fontsize=8.5, color=GREEN,
                    arrowprops=dict(arrowstyle='->', color=GREEN, lw=1))

        ax.set_xlabel("Nombre d'essais (échelle log)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontweight='bold', color=NAVY)
        ax.legend(fontsize=9, loc='upper right')
        ax.set_xlim(80, 150_000)

    plt.tight_layout()
    save("fig9_monte_carlo.png")


# ══════════════════════════════════════════════════════════════════
# FIG 10 : Sensibilité E4 + E5
# ══════════════════════════════════════════════════════════════════
def plot_sensitivity():
    from markov.absorbing_chain import analyze

    # E5 : E[T] par état initial (p=0.5)
    states = [1, 2, 3, 4, 5]
    et_ana = [analyze(p=0.5, start_state=s)['expected_time'] for s in states]
    et_mc  = [monte_carlo(start=s, p=0.5, n_trials=50_000)
              ['expected_time_empirical'] for s in states]

    # E4 : sensibilité à p (départ=2)
    p_vals = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    p0v, p6v, etv = [], [], []
    for pv in p_vals:
        r = analyze(p=pv, start_state=2)
        p0v.append(r['p_absorb_0']); p6v.append(r['p_absorb_6'])
        etv.append(r['expected_time'])

    # Sauvegarder dans data/
    sens_data = {
        'par_etat': [{'etat': s, 'ET_ana': float(a), 'ET_mc': float(m)}
                     for s, a, m in zip(states, et_ana, et_mc)],
        'par_p':    [{'p': pv, 'p_ruine': float(p0), 'p_succes': float(p6), 'ET': float(et)}
                     for pv, p0, p6, et in zip(p_vals, p0v, p6v, etv)],
    }
    with open(os.path.join(DATA_DIR,'sensibilite_markov.json'),'w') as f:
        json.dump(sens_data, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Analyse de sensibilité — Chaîne de Markov absorbante (E4 + E5)",
                 fontsize=14, fontweight='bold', color=NAVY)

    # --- Gauche : E[T] par état initial ---
    ax1 = axes[0]
    x  = np.arange(len(states))
    bw = 0.34
    b1 = ax1.bar(x-bw/2, et_ana, bw,
                 label='Analytique ($k(N{-}k)$)',
                 color=TEAL, edgecolor='white', lw=1.5)
    b2 = ax1.bar(x+bw/2, et_mc, bw,
                 label='Monte Carlo (50k essais)',
                 color=ORANGE, edgecolor='white', lw=1.5, alpha=0.9)
    for bars, vals in [(b1,et_ana),(b2,et_mc)]:
        for bar,v in zip(bars,vals):
            ax1.text(bar.get_x()+bar.get_width()/2,
                     bar.get_height()+0.12, f"{v:.1f}",
                     ha='center', va='bottom',
                     fontweight='bold', fontsize=10)
    # Courbe analytique
    ax1.plot(x, et_ana, 'o--', color=NAVY, lw=1.5, ms=7,
             zorder=5, label='Courbe analytique')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"État {s}" for s in states], fontsize=10)
    ax1.set_ylabel("$E[T]$ — Espérance du temps d'absorption", fontsize=10)
    ax1.set_title("E5 — Sensibilité de E[T] selon la fortune initiale ($p=0.5$)",
                  fontweight='bold', color=NAVY, fontsize=11)
    ax1.set_ylim(0, 11.5)
    ax1.legend(fontsize=9)

    # Annoter le maximum
    idx_max = np.argmax(et_ana)
    ax1.annotate(f"Maximum\n$E[T]={et_ana[idx_max]:.0f}$\n(état central)",
                 xy=(idx_max, et_ana[idx_max]),
                 xytext=(idx_max+1.2, et_ana[idx_max]+0.5),
                 fontsize=8.5, color=NAVY,
                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.5))

    # --- Droite : sensibilité à p ---
    ax2 = axes[1]
    ax2b = ax2.twinx()

    l1, = ax2.plot(p_vals, p0v, 'o-', color=RED,  lw=2.5, ms=8,
                   label='P(ruine | départ=2)', zorder=3)
    l2, = ax2.plot(p_vals, p6v, 's-', color=GREEN, lw=2.5, ms=8,
                   label='P(succès | départ=2)', zorder=3)
    l3, = ax2b.plot(p_vals, etv, '^--', color=TEAL, lw=2, ms=8,
                    label='$E[T]$ (axe droit)', zorder=3)

    ax2.fill_between(p_vals, p0v, p6v, alpha=0.08, color=GRAY)
    ax2.axvline(0.5, color=GRAY, ls=':', lw=1.8, alpha=0.7, label='p = 0.5')
    ax2.axhline(0.5, color=GRAY, ls='--', lw=1.2, alpha=0.4)

    # Annoter p=0.3
    idx_03 = p_vals.index(0.30)
    ax2.annotate(f"p=0.3:\nP(ruine)≈{p0v[idx_03]:.2f}",
                 xy=(0.30, p0v[idx_03]),
                 xytext=(0.33, 0.75),
                 fontsize=9, color=RED, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=RED, lw=1.5))

    ax2.set_xlabel("Probabilité de gain $p$", fontsize=11)
    ax2.set_ylabel("Probabilité d'absorption", fontsize=11)
    ax2b.set_ylabel("$E[T]$ (espérance du temps)", color=TEAL, fontsize=11)
    ax2b.tick_params(axis='y', labelcolor=TEAL)
    ax2.set_title("E4 — Impact de $p$ asymétrique (départ = état 2)",
                  fontweight='bold', color=NAVY, fontsize=11)
    ax2.set_ylim(-0.05, 1.15)

    lines = [l1, l2, l3]
    ax2.legend(lines, [l.get_label() for l in lines],
               fontsize=9.5, loc='upper left')

    plt.tight_layout()
    save("fig10_sensibilite.png")


if __name__ == "__main__":
    print("\n=== Simulation Monte Carlo & Visualisations ===\n")
    from markov.absorbing_chain import analyze, print_analysis
    results = analyze(p=0.5, start_state=2)
    print_analysis(results)
    sim = monte_carlo(start=2, p=0.5, n_trials=100_000)
    print_monte_carlo(sim, results)
    print("\nGénération des figures dans outputs/ ...")
    plot_markov_chain()
    plot_fundamental_matrix()
    plot_monte_carlo_convergence()
    plot_sensitivity()
    print(f"\nFichiers JSON sauvegardés dans data/")
    print("Terminé.")
