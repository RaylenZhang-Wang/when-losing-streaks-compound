"""
Exact Analytical 12-State Markov Theory vs. 20,000-Path Monte Carlo (Table 2)
+ Partial-Efficacy & Interruption-Burden Circuit-Breaker Sensitivity Analysis
=============================================================================
Imports unified parameters and bug-free Markov engine from model_core.py.
"""

import numpy as np
import pandas as pd
from model_core import (
    ALPHA_STAKE_BASE,
    P_COOL_WIN,
    P_COOL_NAT,
    state_moments,
    simulate_markov_paths,
    liquid_savings_buffer,
)


def exact_12state_stationary(
    p_tilt: float,
    p_deep: float,
    p_cool_win: float = P_COOL_WIN,
    p_nat: float = P_COOL_NAT,
    circuit_breaker: bool = False,
):
    """Exact 12x12 transition matrix on (s in {0,1,2}, L in {0,1,2,3+}) matching simulate_markov_paths."""
    p_bar, _, _ = state_moments()
    P = np.zeros((12, 12), dtype=float)

    for s in range(3):
        for L in range(4):
            i = s * 4 + L
            pw = p_bar[s]
            pl = 1.0 - pw

            # Branch 1: WIN -> L_next = 0
            for sA, prA in ([(s - 1, p_cool_win), (s, 1.0 - p_cool_win)] if s > 0 else [(0, 1.0)]):
                for sB, prB in ([(sA - 1, p_nat), (sA, 1.0 - p_nat)] if sA > 0 else [(0, 1.0)]):
                    P[i, sB * 4 + 0] += pw * prA * prB

            # Branch 2: LOSS -> L_next = min(3, L + 1); at most 1 escalation step per bet
            L_new = min(3, L + 1)
            if s == 0 and L_new >= 2:
                stepA_dist = [(1, p_tilt), (0, 1.0 - p_tilt)]
            elif s == 1 and L_new >= 3:
                stepA_dist = [(2, p_deep), (1, 1.0 - p_deep)]
            else:
                stepA_dist = [(s, 1.0)]

            for sA, prA in stepA_dist:
                for sB, prB in ([(sA - 1, p_nat), (sA, 1.0 - p_nat)] if sA > 0 else [(0, 1.0)]):
                    if circuit_breaker and L_new >= 3:
                        P[i, 0] += pl * prA * prB
                    else:
                        P[i, sB * 4 + L_new] += pl * prA * prB

    A = P.T - np.eye(12)
    A[-1, :] = 1.0
    b = np.zeros(12)
    b[-1] = 1.0
    pi_12 = np.linalg.solve(A, b)
    pi_3 = np.array([pi_12[0:4].sum(), pi_12[4:8].sum(), pi_12[8:12].sum()])
    return pi_3, pi_12, P


def main():
    p_bar, mu_loss, var_profit = state_moments(base_unit=45.0, alpha_stake=ALPHA_STAKE_BASE)
    print("=== EXACT SINGLE-BET STATE MOMENTS ($45 BASE UNIT, UNIFIED alpha_2 = 1.8^1.55 = 2.49) ===")
    for s, name in enumerate(["State 0 (Calm)", "State 1 (Tilted)", "State 2 (Deep Tilt)"]):
        print(f"  {name:20s}: WinProb={p_bar[s]:.3f}, E[Loss/bet]=${mu_loss[s]:.2f} ({mu_loss[s]/mu_loss[0]:.2f}x), SD/bet=${np.sqrt(var_profit[s]):.2f}")

    print("\n=== TABLE 2: EXACT 12-STATE ANALYTICAL vs. 20,000-PATH MONTE CARLO (160 BETS/YR) ===")
    cases = [
        ("i.i.d. baseline (p_tilt=0)",     0.00, False),
        ("Mild chasing (p_tilt=0.20)",     0.20, False),
        ("Strong chasing (p_tilt=0.35)",   0.35, False),
        ("Compulsive (p_tilt=0.55)",       0.55, False),
        ("Strong + 3-loss pause",          0.35, True),
    ]
    rows = []
    for label, pt, brk in cases:
        pi_exact, _, _ = exact_12state_stationary(pt, 0.70 * pt, circuit_breaker=brk)
        mc = simulate_markov_paths(
            n_paths=20_000, n_bets=160, base_unit=45.0,
            p_tilt=pt, alpha_stake=ALPHA_STAKE_BASE,
            breaker_streak=(3 if brk else None), breaker_reset_prob=1.0, seed=2026
        )
        loss_exact = 160.0 * float(np.dot(pi_exact, mu_loss))
        loss_mc = float(np.mean(mc["losses"]))
        A_exact = float(np.dot(pi_exact, mu_loss) / mu_loss[0])
        A_mc = loss_mc / (160.0 * mu_loss[0])
        rows.append({
            "Regime": label,
            "Tilted_Exact%": 100.0 * (pi_exact[1] + pi_exact[2]),
            "Tilted_MC%": mc["pct_tilted"],
            "Loss_Exact": loss_exact,
            "Loss_MC": loss_mc,
            "A_Exact": A_exact,
            "A_MC": A_mc,
        })
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== CIRCUIT-BREAKER REALISM: PARTIAL COOLING EFFICACY & CALM-BETTOR INTERRUPTIONS ===")
    liq_bench = liquid_savings_buffer(50_000.0, "25-34", "renter")
    print(f"(Benchmark NY $50k 25-34 Male Renter, Fed SCF Liquid Buffer = ${liq_bench:,.0f}; High-Chaser p_tilt=0.35, alpha=2.2)")
    cb_rows = []
    for L in [None, 3, 4, 5]:
        resets = [1.0] if L is None else [0.25, 0.50, 0.75, 1.00]
        for pr in resets:
            mc_hi = simulate_markov_paths(
                n_paths=20_000, n_bets=160, base_unit=45.0,
                p_tilt=0.35, alpha_stake=2.2,
                breaker_streak=L, breaker_reset_prob=pr, seed=2026
            )
            mc_calm = simulate_markov_paths(
                n_paths=10_000, n_bets=160, base_unit=45.0,
                p_tilt=0.0, alpha_stake=1.0,
                breaker_streak=L, breaker_reset_prob=pr, seed=2026
            )
            cb_rows.append({
                "Trigger_L": "None" if L is None else f"{L}-loss",
                "ResetProb": "—" if L is None else f"{int(pr*100)}%",
                "HighChaser_Wipeout%": 100.0 * float(np.mean(mc_hi["max_dd"] > liq_bench)),
                "HighChaser_P99_DD": float(np.percentile(mc_hi["max_dd"], 99)),
                "HighChaser_Pauses/Yr": mc_hi["mean_pauses"],
                "CalmBettor_Pauses/Yr": mc_calm["mean_pauses"],
            })
    print(pd.DataFrame(cb_rows).to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
