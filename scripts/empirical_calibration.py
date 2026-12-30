"""
Figure 2, Table 3 (AGA 2025 National Calibration), and Sobol Global Sensitivity
===============================================================================
Imports all fits and bug-free Markov transitions from model_core.py.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from model_core import (
    CEX_GROSS, CEX_NET, CEX_ESSENTIAL, ENGEL_E0, ENGEL_A, ENGEL_GAMMA, CEX_R2, CEX_RMSE,
    SCF_INC, SCF_LIQ, SCF_C, SCF_BETA, SCF_R2_LOG, SCF_AGE_MULT, SCF_HOUSE_MULT,
    AGE_LABELS, FREQ_JOINT, SIZE_JOINT_2019, CPI_2019_TO_2025, WAGER_INCOME_ELASTICITY,
    PARTICIPATION_RATE, WIN_PROBS, WIN_MULTS, BASE_STAKE_RATIO, STATE_BET_MIX,
    P_COOL_WIN, P_COOL_NAT, ARCH_PROBS, ARCH_P_TILT, ARCH_ALPHA, ARCH_VOL_SCALE,
    simulate_markov_paths,
)

US_ADULT_POP = 255_000_000.0
AGE_POP_WEIGHTS = np.array([0.075, 0.185, 0.175, 0.165, 0.170, 0.230])
PART_MALE = np.array([PARTICIPATION_RATE[(a, "Male")] for a in AGE_LABELS])
PART_FEM = np.array([PARTICIPATION_RATE[(a, "Female")] for a in AGE_LABELS])


def run_national_cohort(
    n_sim_bettors: int = 25_000,
    breaker_streak: int | None = None,
    breaker_reset_prob: float = 1.0,
    seed: int = 2026,
):
    rng = np.random.default_rng(seed)

    w_m = 0.50 * AGE_POP_WEIGHTS * PART_MALE
    w_f = 0.50 * AGE_POP_WEIGHTS * PART_FEM
    total_part_rate = float(w_m.sum() + w_f.sum())  # 0.165 -> 42.2M active U.S. adult bettors
    n_us_bettors = US_ADULT_POP * total_part_rate

    probs_cell = np.concatenate([w_m, w_f]) / total_part_rate
    cells = rng.choice(12, size=n_sim_bettors, p=probs_cell)
    is_male = cells < 6
    age_idx = cells % 6
    gen_idx = np.where(is_male, 0, 1)

    gross_inc = np.clip(rng.lognormal(mean=np.log(78_000.0), sigma=0.72, size=n_sim_bettors), 18_000.0, 450_000.0)
    p_rent = np.clip(0.75 - 0.09 * age_idx - 0.18 * (gross_inc / 100_000.0), 0.10, 0.85)
    is_renter = rng.random(n_sim_bettors) < p_rent

    age_mult = np.array([SCF_AGE_MULT[AGE_LABELS[a]] for a in age_idx])
    house_mult = np.where(is_renter, SCF_HOUSE_MULT["renter"], SCF_HOUSE_MULT["owner"])
    liq_buf = SCF_C * ((gross_inc / 75_000.0) ** SCF_BETA) * age_mult * house_mult

    arch = rng.choice([0, 1, 2], size=n_sim_bettors, p=ARCH_PROBS)
    p_tilt_arr = ARCH_P_TILT[arch]
    alpha_arr = ARCH_ALPHA[arch]
    vol_mult = rng.lognormal(mean=-0.5 * 1.15**2, sigma=1.15, size=n_sim_bettors) * ARCH_VOL_SCALE[arch]

    base_freq = FREQ_JOINT[age_idx, gen_idx]
    base_unit = SIZE_JOINT_2019[age_idx, gen_idx] * CPI_2019_TO_2025
    inc_mult = np.clip((gross_inc / 75_000.0) ** WAGER_INCOME_ELASTICITY, 0.45, 2.50)

    n_bets_arr = np.clip(np.round(base_freq * (vol_mult ** 0.40)), 5, 600).astype(int)
    unit_arr = base_unit * inc_mult * (vol_mult ** 0.60)
    max_bets = int(n_bets_arr.max())

    state = np.zeros(n_sim_bettors, dtype=np.int32)
    loss_streak = np.zeros(n_sim_bettors, dtype=np.int32)
    cum_profit = np.zeros(n_sim_bettors, dtype=np.float64)
    min_profit = np.zeros(n_sim_bettors, dtype=np.float64)
    total_wagered = np.zeros(n_sim_bettors, dtype=np.float64)
    pause_count = np.zeros(n_sim_bettors, dtype=np.int32)
    mix_cdf = np.cumsum(STATE_BET_MIX, axis=1)

    for step in range(max_bets):
        active = step < n_bets_arr
        if not np.any(active):
            break

        s_prev = state[active]
        u_type = rng.random(s_prev.size)
        cdf_row = mix_cdf[s_prev]
        btype = (u_type > cdf_row[:, 0]).astype(np.int32) + (u_type > cdf_row[:, 1]).astype(np.int32)

        a_act = alpha_arr[active]
        smult = np.where(s_prev == 0, 1.0, np.where(s_prev == 1, a_act, np.minimum(4.5, a_act ** 1.55)))
        stake = unit_arr[active] * BASE_STAKE_RATIO[btype] * smult

        win = rng.random(s_prev.size) < WIN_PROBS[btype]
        total_wagered[active] += stake
        cum_profit[active] += np.where(win, stake * WIN_MULTS[btype], -stake)
        min_profit[active] = np.minimum(min_profit[active], cum_profit[active])

        ls = np.where(win, 0, loss_streak[active] + 1)
        u_tr = rng.random(s_prev.size)
        pt = p_tilt_arr[active]

        s_next = s_prev.copy()
        s_next = np.where(win & (s_prev > 0) & (u_tr < P_COOL_WIN), s_prev - 1, s_next)
        s_next = np.where((~win) & (s_prev == 0) & (ls >= 2) & (u_tr < pt), 1, s_next)
        s_next = np.where((~win) & (s_prev == 1) & (ls >= 3) & (u_tr < 0.70 * pt), 2, s_next)
        s_next = np.where((s_next > 0) & (rng.random(s_prev.size) < P_COOL_NAT), s_next - 1, s_next)

        if breaker_streak is not None:
            brk = ls >= breaker_streak
            pause_count[active] += brk
            if breaker_reset_prob >= 1.0:
                s_next = np.where(brk, 0, s_next)
            else:
                u_b = rng.random(s_prev.size)
                full_r = brk & (u_b < breaker_reset_prob)
                part_c = brk & (~full_r) & (s_next > 0) & (rng.random(s_prev.size) < 0.5)
                s_next = np.where(full_r, 0, np.where(part_c, s_next - 1, s_next))
            ls = np.where(brk, 0, ls)

        state[active] = s_next
        loss_streak[active] = ls

    scale = n_us_bettors / n_sim_bettors
    us_handle_B = (total_wagered.sum() * scale) / 1e9
    us_ggr_B = (-cum_profit.sum() * scale) / 1e9
    hold_pct = 100.0 * (us_ggr_B / us_handle_B)

    max_dd = -min_profit
    young_male_low = is_male & (age_idx <= 1) & (gross_inc <= 55_000)
    return {
        "PartRate_%": 100.0 * total_part_rate,
        "US_Bettors_M": n_us_bettors / 1e6,
        "Handle_B": us_handle_B,
        "GGR_B": us_ggr_B,
        "Hold_%": hold_pct,
        "Top6%_Handle_Share": 100.0 * (total_wagered[arch == 2].sum() / total_wagered.sum()),
        "Wipeout_All_%": 100.0 * np.mean(max_dd > liq_buf),
        "Wipeout_High_%": 100.0 * np.mean(max_dd[arch == 2] > liq_buf[arch == 2]),
        "Wipeout_YML_%": 100.0 * np.mean(max_dd[young_male_low] > liq_buf[young_male_low]),
        "MeanPauses_Rec": float(np.mean(pause_count[arch == 0])),
    }


def eval_wipeout_prob_sobol(params_matrix, n_mc_inner: int = 500, seed: int = 99):
    """Uses the bug-free simulate_markov_paths() from model_core.py."""
    n_eval = params_matrix.shape[0]
    out = np.zeros(n_eval)
    for idx in range(n_eval):
        inc, bmult, pt, alpha, pshift, nb = params_matrix[idx]
        liq = SCF_C * ((inc / 75_000.0) ** SCF_BETA) * SCF_AGE_MULT["25-34"] * SCF_HOUSE_MULT["renter"] * bmult
        base_u = 48.0 * float(np.clip((inc / 75_000.0) ** WAGER_INCOME_ELASTICITY, 0.45, 2.50))
        res = simulate_markov_paths(
            n_paths=n_mc_inner, n_bets=int(round(nb)), base_unit=base_u,
            p_tilt=pt, alpha_stake=alpha, shift_odds=True, parlay_shift_scale=pshift,
            seed=seed + idx
        )
        out[idx] = float(np.mean(res["max_dd"] > liq))
    return out


def run_sobol_sensitivity(n_base: int = 240, seed: int = 2026):
    bounds = np.array([
        [30_000.0, 120_000.0],
        [0.50, 1.80],
        [0.00, 0.50],
        [1.00, 2.80],
        [0.00, 1.50],
        [60.0, 260.0],
    ])
    names = ["Gross Income", "Liquid Buffer\n(SCF Mult.)", "Tilt Prob.\n($p_{\\mathrm{tilt}}$)",
             "Stake Escalation\n($\\alpha_{\\mathrm{stake}}$)", "Parlay Shift\n($\\Delta p_{\\mathrm{parlay}}$)", "Annual Bet\nFrequency"]
    d = bounds.shape[0]
    rng = np.random.default_rng(seed)
    A = bounds[:, 0] + rng.random((n_base, d)) * (bounds[:, 1] - bounds[:, 0])
    B = bounds[:, 0] + rng.random((n_base, d)) * (bounds[:, 1] - bounds[:, 0])

    fA = eval_wipeout_prob_sobol(A, n_mc_inner=500, seed=101)
    fB = eval_wipeout_prob_sobol(B, n_mc_inner=500, seed=202)
    var_Y = np.var(np.concatenate([fA, fB]))

    S1 = np.zeros(d)
    ST = np.zeros(d)
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        fAB_i = eval_wipeout_prob_sobol(AB_i, n_mc_inner=500, seed=300 + i * 1000)
        S1[i] = np.mean((fB - np.mean(fB)) * (fAB_i - fA)) / var_Y
        ST[i] = 0.5 * np.mean((fA - fAB_i) ** 2) / var_Y
    return names, np.clip(S1, 0, 1), np.clip(ST, 0, 1)


def main():
    print("=== 1. BLS CEX 2023 ENGEL CURVE FIT (OFFICIAL TABLE 1101) ===")
    print(f"Fitted: E_ess = ${ENGEL_E0:,.1f} + {ENGEL_A:.4f} * (Y_net)^{ENGEL_GAMMA:.4f}  (R^2 = {CEX_R2:.4f}, RMSE = ${CEX_RMSE:,.0f})")

    print("\n=== 2. FED SCF 2022 LIQUID SAVINGS FIT (OFFICIAL TABLE 1 & TABLE 6) ===")
    print(f"Fitted: B_liq = ${SCF_C:,.0f} * (Gross / $75,000)^{SCF_BETA:.3f}  (log-log R^2 = {SCF_R2_LOG:.4f})")

    print("\n=== 3. AGA 2025 NATIONAL CALIBRATION & COUNTERFACTUALS (25,000-BETTOR COHORT) ===")
    res_base = run_national_cohort(25_000, breaker_streak=None, seed=2026)
    res_b3 = run_national_cohort(25_000, breaker_streak=3, breaker_reset_prob=1.0, seed=2026)
    res_b4_50 = run_national_cohort(25_000, breaker_streak=4, breaker_reset_prob=0.50, seed=2026)

    print(f"  Cohort Size: {res_base['US_Bettors_M']:.1f}M active U.S. adult bettors ({res_base['PartRate_%']:.1f}% of 255M adults)")
    print(f"  AGA 2025 ACTUALS:             Handle = $166.94B | GGR = $16.96B | Hold = 10.16%")
    print(f"  SIMULATED (Baseline):         Handle = ${res_base['Handle_B']:6.2f}B | GGR = ${res_base['GGR_B']:5.2f}B | Hold = {res_base['Hold_%']:5.2f}% | Top-6% Share = {res_base['Top6%_Handle_Share']:.1f}%")
    print(f"    -> 1-Yr Wipeout: All={res_base['Wipeout_All_%']:.1f}%, High-Chasers={res_base['Wipeout_High_%']:.1f}%, Young Low-Inc Men={res_base['Wipeout_YML_%']:.1f}%")
    print(f"  SIMULATED (+3-Loss 100%):     Handle = ${res_b3['Handle_B']:6.2f}B | GGR = ${res_b3['GGR_B']:5.2f}B | Hold = {res_b3['Hold_%']:5.2f}% | Rec Pauses/Yr = {res_b3['MeanPauses_Rec']:.1f}")
    print(f"    -> 1-Yr Wipeout: All={res_b3['Wipeout_All_%']:.1f}%, High-Chasers={res_b3['Wipeout_High_%']:.1f}%, Young Low-Inc Men={res_b3['Wipeout_YML_%']:.1f}%")
    print(f"  SIMULATED (+4-Loss 50% eff):  Handle = ${res_b4_50['Handle_B']:6.2f}B | GGR = ${res_b4_50['GGR_B']:5.2f}B | Hold = {res_b4_50['Hold_%']:5.2f}% | Rec Pauses/Yr = {res_b4_50['MeanPauses_Rec']:.1f}")
    print(f"    -> 1-Yr Wipeout: All={res_b4_50['Wipeout_All_%']:.1f}%, High-Chasers={res_b4_50['Wipeout_High_%']:.1f}%, Young Low-Inc Men={res_b4_50['Wipeout_YML_%']:.1f}%")

    print("\n=== 4. SOBOL GLOBAL SENSITIVITY ANALYSIS (BUG-FREE MARKOV ENGINE) ===")
    names, S1, ST = run_sobol_sensitivity(n_base=240, seed=2026)
    for nm, s1, st in zip(names, S1, ST):
        print(f"  {nm.replace(chr(10), ' '):30s}: S1 = {s1:.3f}, ST = {st:.3f}")

    # --- Plot Publication-Grade 3-Panel Figure 2 ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=220)

    x_net = np.linspace(12_000, 220_000, 200)
    y_ess = ENGEL_E0 + ENGEL_A * (x_net ** ENGEL_GAMMA)
    ax1.plot(x_net / 1e3, y_ess / 1e3, color="#1F4E78", lw=2.2, label=f"Engel Fit (RMSE=${CEX_RMSE:,.0f})")
    ax1.scatter(CEX_NET / 1e3, CEX_ESSENTIAL / 1e3, s=65, color="#D95F02", edgecolor="white", lw=1.2, zorder=5, label="BLS CEX 2023 Quintiles")
    ax1.plot(x_net / 1e3, x_net / 1e3, color="#7F8C8D", ls="--", lw=1.2, label="100% of Post-Tax Income")
    ax1.fill_between(x_net / 1e3, y_ess / 1e3, x_net / 1e3, where=(x_net > y_ess), color="#D6EAF8", alpha=0.45, label="Discretionary Income")
    ax1.set_xlabel("Post-Tax Household Income ($k)")
    ax1.set_ylabel("Annual Essential Expenditures ($k)")
    ax1.set_title("A. BLS CEX 2023 Engel Curve Calibration", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    x_inc = np.linspace(18_000, 410_000, 200)
    ax2.plot(x_inc / 1e3, (SCF_C * ((x_inc / 75_000.0) ** SCF_BETA)) / 1e3, color="#1F4E78", lw=2.2,
             label=f"Power-Law Fit ($\\beta={SCF_BETA:.3f}$, $R^2={SCF_R2_LOG:.3f}$)")
    ax2.scatter(SCF_INC / 1e3, SCF_LIQ / 1e3, s=65, color="#D95F02", edgecolor="white", lw=1.2, zorder=5, label="Fed SCF 2022 Medians")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Gross Household Income ($k, log scale)")
    ax2.set_ylabel("Median Liquid Savings ($k, log scale)")
    ax2.set_title("B. Fed SCF 2022 Liquid Buffer Calibration", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax2.grid(True, which="major", alpha=0.25)

    order = np.argsort(ST)
    y_pos = np.arange(len(names))
    bar_h = 0.36
    ax3.barh(y_pos + bar_h / 2, ST[order], height=bar_h, color="#1F4E78", label="Total-Order ($S_T$)")
    ax3.barh(y_pos - bar_h / 2, S1[order], height=bar_h, color="#D95F02", label="First-Order ($S_1$)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([names[i] for i in order], fontsize=8.5)
    ax3.set_xlabel("Sobol Sensitivity Index (Fraction of Variance)")
    ax3.set_title("C. Global Sensitivity (1-Yr Liquidity Wipeout)", fontweight="bold", pad=8)
    ax3.set_xlim(0, max(0.75, float(ST.max()) + 0.12))
    ax3.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)
    ax3.grid(True, axis="x", alpha=0.25)

    plt.tight_layout(w_pad=2.0)
    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "empirical_calibration_fig.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"\nSaved 3-panel calibration figure to: {out_path}")


if __name__ == "__main__":
    main()
