"""
Figure 1: 2D Markov Loss-Chasing Phase Diagram & Tail-Risk Decomposition
========================================================================
Uses the unified, bug-free simulate_markov_paths() and exact official Fed SCF
2022 liquid buffer from model_core.py.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from model_core import simulate_markov_paths, liquid_savings_buffer


def main():
    # Official Fed SCF 2022 liquid buffer for NY $50k 25-34 Single Male Renter
    liq_thresh = liquid_savings_buffer(50_000.0, "25-34", "renter")
    print(f"Benchmark Fed SCF 2022 Liquid Savings Buffer (Male 25-34, $50k, Renter): ${liq_thresh:,.0f}")

    # Panel A: 2D Phase Diagram over (p_tilt, alpha_stake)
    p_grid = np.linspace(0.0, 0.55, 18)
    a_grid = np.linspace(1.0, 3.2, 18)
    Z = np.zeros((len(a_grid), len(p_grid)))

    for i, a in enumerate(a_grid):
        for j, p in enumerate(p_grid):
            res = simulate_markov_paths(
                n_paths=4_000, n_bets=160, base_unit=45.0,
                p_tilt=p, alpha_stake=a, shift_odds=True, seed=100 + i * 20 + j
            )
            Z[i, j] = 100.0 * float(np.mean(res["max_dd"] > liq_thresh))

    # Panel B: 25,000-path high-precision tail decomposition
    dd_iid = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.0, alpha_stake=1.0, shift_odds=False, seed=777)["max_dd"]
    dd_odds = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.35, alpha_stake=1.0, shift_odds=True, seed=777)["max_dd"]
    dd_stake = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.35, alpha_stake=2.2, shift_odds=False, seed=777)["max_dd"]
    dd_chaser = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.35, alpha_stake=2.2, shift_odds=True, seed=777)["max_dd"]
    dd_brk3 = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.35, alpha_stake=2.2, shift_odds=True, breaker_streak=3, breaker_reset_prob=1.0, seed=777)["max_dd"]
    dd_brk4_50 = simulate_markov_paths(25_000, 160, 45.0, p_tilt=0.35, alpha_stake=2.2, shift_odds=True, breaker_streak=4, breaker_reset_prob=0.50, seed=777)["max_dd"]

    w_iid = 100.0 * np.mean(dd_iid > liq_thresh)
    w_odds = 100.0 * np.mean(dd_odds > liq_thresh)
    w_stake = 100.0 * np.mean(dd_stake > liq_thresh)
    w_chaser = 100.0 * np.mean(dd_chaser > liq_thresh)
    w_brk3 = 100.0 * np.mean(dd_brk3 > liq_thresh)
    w_brk4_50 = 100.0 * np.mean(dd_brk4_50 > liq_thresh)

    print(f"i.i.d. Baseline:           P(DD>${liq_thresh:,.0f})={w_iid:.1f}%, P99=${np.percentile(dd_iid,99):,.0f}")
    print(f"Odds-Shift Only:           P(DD>${liq_thresh:,.0f})={w_odds:.1f}%, P99=${np.percentile(dd_odds,99):,.0f}")
    print(f"Stake-Escalation Only:     P(DD>${liq_thresh:,.0f})={w_stake:.1f}%, P99=${np.percentile(dd_stake,99):,.0f}")
    print(f"Coupled Stake+Parlay:      P(DD>${liq_thresh:,.0f})={w_chaser:.1f}%, P99=${np.percentile(dd_chaser,99):,.0f}")
    print(f"Coupled + 3-Loss (100%):   P(DD>${liq_thresh:,.0f})={w_brk3:.1f}%, P99=${np.percentile(dd_brk3,99):,.0f}")
    print(f"Coupled + 4-Loss (50%):    P(DD>${liq_thresh:,.0f})={w_brk4_50:.1f}%, P99=${np.percentile(dd_brk4_50,99):,.0f}")

    # --- Plot Publication-Grade 2-Panel Figure ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=220)

    cmap = LinearSegmentedColormap.from_list("risk", ["#EAF2F8", "#A9CCE3", "#F9E79F", "#EB984E", "#C0392B", "#641E16"])
    cf = ax1.contourf(p_grid, a_grid, Z, levels=np.linspace(5, 70, 14), cmap=cmap, extend="both")
    cs = ax1.contour(p_grid, a_grid, Z, levels=[10, 20, 35, 50, 65], colors="#1B2631", linewidths=1.0, linestyles="--")
    ax1.clabel(cs, fmt="%d%%", fontsize=8.5, inline=True, inline_spacing=4)

    cbar = fig.colorbar(cf, ax=ax1, pad=0.02, shrink=0.92)
    cbar.set_label(f"1-Yr Liquidity Wipeout Prob. (DD > ${liq_thresh:,.0f}, %)", fontsize=9.2)

    ax1.scatter([0.005], [1.02], s=65, color="#1F4E78", edgecolor="white", linewidth=1.2, zorder=5)
    ax1.annotate(f"i.i.d. Baseline\n({w_iid:.1f}%)", xy=(0.005, 1.02), xytext=(0.015, 1.62),
                 fontsize=8.2, fontweight="bold", color="#1F4E78",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1F4E78", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#1F4E78", lw=1.0))

    ax1.scatter([0.08], [1.20], s=65, color="#2E86C1", edgecolor="white", linewidth=1.2, zorder=5)
    ax1.annotate("Recreational\nBettor (~9%)", xy=(0.08, 1.20), xytext=(0.17, 1.07),
                 fontsize=8.2, fontweight="bold", color="#1B4F72",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2E86C1", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.0))

    ax1.scatter([0.35], [2.20], s=85, color="#922B21", edgecolor="white", linewidth=1.4, zorder=6)
    ax1.annotate(f"High-Chasing Bettor\n({w_chaser:.0f}% wipeout)",
                 xy=(0.35, 2.20), xytext=(0.24, 2.82),
                 fontsize=8.3, fontweight="bold", color="#641E16",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#922B21", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#641E16", lw=1.2))

    ax1.annotate("", xy=(0.08, 1.32), xytext=(0.34, 2.16),
                 arrowprops=dict(arrowstyle="->", color="#1E8449", lw=2.2, connectionstyle="arc3,rad=0.18"))
    ax1.text(0.11, 2.02, f"3-Loss Cool-Off\nCircuit Breaker\n({w_chaser:.0f}% → {w_brk3:.0f}%)",
             fontsize=8.2, fontweight="bold", color="#145A32",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EAFAF1", ec="#1E8449", alpha=0.95))

    ax1.set_xlabel("Loss-Chasing Transition Probability, $p_{\\mathrm{tilt}}$ (after $\\geq 2$ losses)", fontsize=10)
    ax1.set_ylabel("Stake Escalation Multiplier in Tilt, $\\alpha_{\\mathrm{stake}}$", fontsize=10)
    ax1.set_title("A. Phase Diagram of 1-Year Liquidity Wipeout", fontsize=11, fontweight="bold", pad=8)

    # Panel B: CCDF Survival Curves (Log Scale)
    xs = np.linspace(0, 7500, 300)
    curves = [
        ("i.i.d. Baseline (No Chasing)",                  dd_iid,     "#1F4E78", "-",  2.0),
        ("Odds/Parlay-Shift Only ($\\alpha=1.0\\times$)", dd_odds,    "#2E86C1", "--", 1.8),
        ("Stake-Escalation Only ($\\alpha=2.2\\times$)",  dd_stake,   "#D95F02", "-.", 2.0),
        ("Coupled Stake + Parlay Chasing",                dd_chaser,  "#C0392B", "-",  2.4),
        ("Coupled + 4-Loss Pause (50% efficacy)",         dd_brk4_50, "#7D3C98", ":",  2.1),
        ("Coupled + 3-Loss Pause (100% reset)",           dd_brk3,    "#1E8449", "-",  2.2),
    ]
    for name, arr, col, ls, lw in curves:
        ccdf = np.array([np.mean(arr > x) for x in xs])
        ax2.plot(xs, np.maximum(ccdf, 1e-4), label=name, color=col, linestyle=ls, linewidth=lw)

    ax2.axvline(liq_thresh, color="#566573", linestyle=":", linewidth=1.3)
    ax2.text(liq_thresh + 120, 0.72, f"Fed SCF Liquid\nBuffer (${liq_thresh:,.0f})", fontsize=8.5, color="#2C3E50")

    ax2.set_yscale("log")
    ax2.set_ylim(3e-4, 1.15)
    ax2.set_xlim(0, 7500)
    ax2.set_xlabel("1-Year Maximum Drawdown ($ USD)", fontsize=10)
    ax2.set_ylabel("Survival Probability, $\\Pr(\\mathrm{Max\\ Drawdown} > x)$", fontsize=10)
    ax2.set_title("B. Multidimensional Chasing & Tail-Risk Decomposition", fontsize=11, fontweight="bold", pad=8)
    ax2.grid(True, which="major", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(w_pad=2.4)
    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "markov_phase_diagram.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()
