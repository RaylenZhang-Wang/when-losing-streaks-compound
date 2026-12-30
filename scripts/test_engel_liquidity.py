"""
Table 1 & Demographic Sweep — Unified with model_core.py
========================================================
Uses the exact official BLS CEX 2023 Engel curve, exact official Fed SCF 2022
liquid savings buffer, unified 12-state Markov behavioral mixture (72/22/6%),
and 1-year maximum drawdown (matching Table 3 and Figure 1 consistently).
"""

import numpy as np
import pandas as pd
from model_core import (
    AGE_LABELS,
    FREQ_JOINT,
    SIZE_JOINT_2019,
    CPI_2019_TO_2025,
    WAGER_INCOME_ELASTICITY,
    PARTICIPATION_RATE,
    WIN_PROBS,
    WIN_MULTS,
    BASE_STAKE_RATIO,
    STATE_BET_MIX,
    P_COOL_WIN,
    P_COOL_NAT,
    ARCH_PROBS,
    ARCH_P_TILT,
    ARCH_ALPHA,
    ARCH_VOL_SCALE,
    post_tax_income,
    disposable_income,
    liquid_savings_buffer,
)


def simulate_demographic_cell(
    age: str,
    gender: str,
    gross_income: float,
    disp_inc: float,
    liq_buf: float,
    n_bettors: int = 12_000,
    years: int = 1,
    seed: int = 2026,
):
    """
    Simulates a heterogeneous population of active bettors in a single demographic cell
    using the exact same Markov behavioral mixture and volume calibration as Table 3.
    """
    rng = np.random.default_rng(seed)
    a_idx = AGE_LABELS.index(age)
    g_idx = 0 if gender == "Male" else 1

    arch = rng.choice([0, 1, 2], size=n_bettors, p=ARCH_PROBS)
    p_tilt_arr = ARCH_P_TILT[arch]
    alpha_arr = ARCH_ALPHA[arch]
    vol_mult = rng.lognormal(mean=-0.5 * 1.15**2, sigma=1.15, size=n_bettors) * ARCH_VOL_SCALE[arch]

    base_freq = FREQ_JOINT[a_idx, g_idx]
    base_unit = SIZE_JOINT_2019[a_idx, g_idx] * CPI_2019_TO_2025
    inc_mult = float(np.clip((gross_income / 75_000.0) ** WAGER_INCOME_ELASTICITY, 0.45, 2.50))

    n_bets_arr = np.clip(np.round(base_freq * years * (vol_mult ** 0.40)), 5, 600 * years).astype(int)
    unit_arr = base_unit * inc_mult * (vol_mult ** 0.60)
    max_bets = int(n_bets_arr.max())

    state = np.zeros(n_bettors, dtype=np.int32)
    loss_streak = np.zeros(n_bettors, dtype=np.int32)
    cum_profit = np.zeros(n_bettors, dtype=np.float64)
    min_profit = np.zeros(n_bettors, dtype=np.float64)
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

        state[active] = s_next
        loss_streak[active] = ls

    max_dd = -min_profit
    tot_loss = -cum_profit
    insolv_thresh = max(0.0, disp_inc) + liq_buf
    return {
        "mean_loss": float(np.mean(tot_loss)),
        "p_wipe_1yr": float(np.mean(max_dd > liq_buf)),
        "p_insolv": float(np.mean(tot_loss > insolv_thresh)),
    }


def main():
    t1_profiles = [
        ("NY Single 1 Renter $50k, M 25-34",       50_000, "NY", "single",  "1",  "renter",   "25-34", "Male"),
        ("TX Married 3+ Owner $100k, M 35-44",    100_000, "TX", "married", "3+", "owner",    "35-44", "Male"),
        ("OR Married 2 Mortgage $75k, F 25-34",    75_000, "OR", "married", "2",  "mortgage", "25-34", "Female"),
        ("NV Single 2 Owner $200k, F 55-64",      200_000, "NV", "single",  "2",  "owner",    "55-64", "Female"),
    ]

    print("=== TABLE 1 (UNIFIED BLS CEX 2023 ENGEL + FED SCF 2022 BUFFER + MARKOV MIXTURE + MAX DRAWDOWN) ===")
    rows = []
    for i, (label, inc, st, ms, hh, hs, age, gen) in enumerate(t1_profiles):
        net = post_tax_income(inc, st, ms)
        di = disposable_income(inc, st, ms, hh, hs)
        liq = liquid_savings_buffer(inc, age, hs)
        r1 = simulate_demographic_cell(age, gen, inc, di, liq, n_bettors=15_000, years=1, seed=2026 + i)
        r5 = simulate_demographic_cell(age, gen, inc, di, liq, n_bettors=10_000, years=5, seed=3026 + i)
        part = PARTICIPATION_RATE[(age, gen)]
        rows.append({
            "Household": label,
            "PostTax": round(net, 0),
            "Engel_DI": round(di, 0),
            "LiqSav": round(liq, 0),
            "MeanLoss_1yr": round(r1["mean_loss"], 0),
            "1yr_Wipeout(Cond)": f"{100*r1['p_wipe_1yr']:.1f}%",
            "5yr_Insolv(Cond)": f"{100*r5['p_insolv']:.1f}%",
            "PartRate": f"{100*part:.0f}%",
            "Pop_5yr_Insolv": f"{100*part*r5['p_insolv']:.2f}%",
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== DEMOGRAPHIC SWEEP (NY SINGLE, $35k-$120k, TOP 10 BY 1-YR POP WIPEOUT) ===")
    sweep = []
    for age in ["21-24", "25-34", "35-44", "45-54", "55-64", "65+"]:
        for gen in ["Male", "Female"]:
            for inc in [35_000, 50_000, 75_000, 120_000]:
                for hs in ["renter", "mortgage"]:
                    di = disposable_income(inc, "NY", "single", "1", hs)
                    liq = liquid_savings_buffer(inc, age, hs)
                    r1 = simulate_demographic_cell(age, gen, inc, di, liq, n_bettors=8_000, years=1, seed=5000)
                    part = PARTICIPATION_RATE[(age, gen)]
                    sweep.append({
                        "Age": age, "Gender": gen, "Income": inc, "Housing": hs,
                        "Engel_DI": round(di, 0), "LiqSav": round(liq, 0),
                        "MeanLoss_1yr": round(r1["mean_loss"], 0),
                        "1yr_Wipe_Cond%": 100.0 * r1["p_wipe_1yr"],
                        "Pop_1yr_Wipe%": 100.0 * part * r1["p_wipe_1yr"],
                    })
    df = pd.DataFrame(sweep)
    print(df.sort_values("Pop_1yr_Wipe%", ascending=False).head(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
