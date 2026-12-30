"""
Corrected Demographic + Stochastic Sports Betting Financial Distress Model
=========================================================================
Fixes the 5 M3 Challenge 14-hour-sprint bugs and sweeps US demographic groups
to answer: "Which group of people actually faces the biggest financial trouble?"
"""

import numpy as np
import pandas as pd

# =============================================================================
# 1. PROGRESSIVE TAX MODEL (2025 Federal + FICA + State)
# =============================================================================
FED_STD_DED = {"single": 15_000.0, "married": 30_000.0}
FED_BRACKETS = {
    "single": [
        (0, 0.10), (11_925, 0.12), (48_475, 0.22), (103_350, 0.24),
        (197_300, 0.32), (250_525, 0.35), (626_350, 0.37),
    ],
    "married": [
        (0, 0.10), (23_850, 0.12), (96_950, 0.22), (206_700, 0.24),
        (394_600, 0.32), (501_050, 0.35), (751_600, 0.37),
    ],
}

STATE_BRACKETS = {
    "TX": {"single": [(0, 0.0)], "married": [(0, 0.0)]},
    "NV": {"single": [(0, 0.0)], "married": [(0, 0.0)]},
    "OR": {
        "single": [(0, 0.0475), (4_400, 0.0675), (11_050, 0.0875), (125_000, 0.099)],
        "married": [(0, 0.0475), (8_800, 0.0675), (22_100, 0.0875), (250_000, 0.099)],
    },
    "NY": {
        "single": [(0, 0.04), (8_500, 0.045), (11_700, 0.0525), (13_900, 0.055),
                   (80_650, 0.06), (215_400, 0.0685), (1_077_550, 0.0965)],
        "married": [(0, 0.04), (17_150, 0.045), (23_600, 0.0525), (27_900, 0.055),
                    (161_550, 0.06), (323_200, 0.0685), (2_155_350, 0.0965)],
    },
    "CA": {
        "single": [(0, 0.01), (10_756, 0.02), (25_499, 0.04), (40_245, 0.06),
                   (55_866, 0.08), (70_606, 0.093), (360_659, 0.103)],
        "married": [(0, 0.01), (21_512, 0.02), (50_998, 0.04), (80_490, 0.06),
                    (111_732, 0.08), (141_732, 0.093), (721_318, 0.103)],
    },
}

# BEA Regional Price Parities (2023/2024, US avg = 1.00)
STATE_RPP = {"TX": 0.975, "NV": 0.984, "OR": 1.055, "NY": 1.076, "CA": 1.126}


def progressive_tax(taxable_income: float, brackets: list) -> float:
    if taxable_income <= 0:
        return 0.0
    tax = 0.0
    for i, (start, rate) in enumerate(brackets):
        end = brackets[i + 1][0] if i + 1 < len(brackets) else float("inf")
        if taxable_income > start:
            tax += (min(taxable_income, end) - start) * rate
    return tax


def post_tax_income(gross: float, state: str, marital: str) -> float:
    fed_taxable = max(0.0, gross - FED_STD_DED[marital])
    fed_tax = progressive_tax(fed_taxable, FED_BRACKETS[marital])
    # Approximate state standard deduction (~half of federal for simplicity)
    st_ded = 8_000.0 if marital == "single" else 16_000.0
    st_tax = progressive_tax(max(0.0, gross - st_ded), STATE_BRACKETS[state][marital])
    # FICA: 6.2% SS up to 176,100 + 1.45% Medicare
    fica = 0.062 * min(gross, 176_100.0) + 0.0145 * gross
    return gross - fed_tax - st_tax - fica


# =============================================================================
# 2. ESSENTIAL EXPENDITURES & DISPOSABLE INCOME (No Double-Counting!)
# =============================================================================
# Baseline US essential annual expenses for 1 adult (MIT Living Wage / BLS CEX
# essential categories: housing, food, healthcare, transport, utilities) ~ $36,000
BASE_ESSENTIAL_1ADULT = 36_000.0
# OECD-modified equivalence scale (avoids multiplying confounded ratios!)
HH_EQUIV = {"1": 1.00, "2": 1.48, "3+": 1.85}
# Housing cost adjustment relative to renter baseline (paid-off homeowner is CHEAPER!)
HOUSING_ADJ = {"renter": 1.00, "mortgage": 1.08, "owner": 0.72}


def disposable_income(gross: float, state: str, marital: str, hh_size: str, housing: str) -> float:
    net = post_tax_income(gross, state, marital)
    # Essential expenses have a fixed floor + modest lifestyle scaling (elasticity ~0.15)
    # above $50k so high earners spend slightly more on essentials, but never >100%
    ess = BASE_ESSENTIAL_1ADULT * STATE_RPP[state] * HH_EQUIV[hh_size] * HOUSING_ADJ[housing]
    if gross > 60_000:
        ess *= (gross / 60_000.0) ** 0.15
    return net - ess


# =============================================================================
# 3. IPF DEMOGRAPHIC BETTING PARAMETERS (Rutgers NJ Data, Properly Scaled)
# =============================================================================
def ipf(seed, row_targets, col_targets, max_iter=2000, tol=1e-10):
    M = seed.astype(float).copy()
    for _ in range(max_iter):
        M = (M.T * (row_targets / M.sum(axis=1))).T
        M = M * (col_targets / M.sum(axis=0))
        if np.allclose(M.sum(axis=1), row_targets, atol=tol) and np.allclose(M.sum(axis=0), col_targets, atol=tol):
            break
    return M


AGE_LABELS = ["21-24", "25-34", "35-44", "45-54", "55-64", "65+"]
GENDER_LABELS = ["Male", "Female"]

# Rutgers NJ Sports Wagering Report data (from Team #18608 Tables 4-6, p. 14)
age_counts = np.array([48731, 118771, 64998, 35129, 17776, 5513], dtype=float)
N_tot = age_counts.sum()
gender_counts = np.array([23214107, 3165689], dtype=float)
gender_counts_scaled = gender_counts / gender_counts.sum() * N_tot

freq_age = np.array([192.71, 148.26, 128.53, 144.59, 167.70, 195.18])
freq_gender = np.array([175.0, 74.0])
size_age = np.array([40.55, 58.55, 66.78, 60.58, 50.52, 37.08])
size_gender = np.array([52.86, 44.81])

seed = np.ones((len(AGE_LABELS), len(GENDER_LABELS)))
joint_counts = np.outer(age_counts, gender_counts_scaled) / N_tot

freq_joint = ipf(seed, freq_age * age_counts, freq_gender * gender_counts_scaled) / joint_counts
size_joint = ipf(seed, size_age * age_counts, size_gender * gender_counts_scaled) / joint_counts

# Empirical US online sports betting participation rate by (age, gender)
# Anchored to Siena College 2025 / Pew Research (overall ~22% adults; ~48% men 18-49, ~10% women)
PARTICIPATION_RATE = {
    ("21-24", "Male"): 0.42, ("21-24", "Female"): 0.11,
    ("25-34", "Male"): 0.46, ("25-34", "Female"): 0.12,
    ("35-44", "Male"): 0.36, ("35-44", "Female"): 0.09,
    ("45-54", "Male"): 0.24, ("45-54", "Female"): 0.06,
    ("55-64", "Male"): 0.15, ("55-64", "Female"): 0.04,
    ("65+",   "Male"): 0.08, ("65+",   "Female"): 0.02,
}

# =============================================================================
# 4. REALISTIC ASYMMETRIC BETTING MONTE CARLO (Vectorized)
# =============================================================================
# Bet types: (win_prob, net_win_multiplier_on_stake)
#   spread/totals (-110): win +0.9091, lose -1.0  -> EV = -4.55%
#   moneyline (~5% vig):  win +0.9050, lose -1.0  -> EV = -4.75%
#   3-leg parlay (~22.5% vig): p=0.125, win +5.20, lose -1.0 -> EV = -22.5%
BET_PARAMS = {
    "spread":    (0.500, 0.9091),
    "totals":    (0.500, 0.9091),
    "moneyline": (0.500, 0.9050),
    "parlay":    (0.125, 5.2000),
}


def simulate_bettor_population(
    age: str,
    gender: str,
    gross_income: float,
    disp_inc: float,
    parlay_share: float = 0.30,
    n_bettors: int = 20_000,
    years: int = 1,
    heterogeneity_sigma: float = 1.25,  # LogNormal sigma matching Rutgers Mean/Median ~ 5x
    loss_chasing_frac: float = 0.06,    # 6% of active bettors exhibit problem/loss-chasing escalation
    rng=None,
):
    """
    Simulates n_bettors heterogeneous active sports bettors in a demographic cell.
    Each bettor draws an individual volume/stake intensity factor (LogNormal, mean=1)
    to capture the empirical heavy tail (Rutgers Mean ~$58 vs Median ~$10).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    a_idx = AGE_LABELS.index(age)
    g_idx = GENDER_LABELS.index(gender)

    base_freq = freq_joint[a_idx, g_idx]  # bets/year
    base_size = size_joint[a_idx, g_idx]  # $/bet (2019 NJ -> ~1.22 CPI to 2025) * 1.22
    base_size *= 1.22

    # Sub-linear US income elasticity of bet size (beta = 0.45 around US median $75k)
    # Empirical gambling economics: lower-income bettors wager a higher % of income!
    inc_mult = np.clip((gross_income / 75_000.0) ** 0.45, 0.45, 2.50)
    mean_bet_size = base_size * inc_mult

    # Individual heterogeneity across bettors: LogNormal with E[X] = 1
    # Note: E[exp(N(mu, s^2))] = 1 => mu = -0.5 * s^2
    intensity = rng.lognormal(mean=-0.5 * heterogeneity_sigma**2, sigma=heterogeneity_sigma, size=n_bettors)

    # Problem/loss-chasing tail (~6% of active bettors escalate stakes/frequency ~3x)
    is_chaser = rng.random(n_bettors) < loss_chasing_frac
    intensity[is_chaser] *= rng.uniform(2.0, 4.0, size=is_chaser.sum())

    # Split intensity across frequency^0.4 and bet_size^0.6
    n_bets_arr = np.maximum(1, np.round(base_freq * years * (intensity ** 0.40))).astype(int)
    wager_arr = mean_bet_size * (intensity ** 0.60)

    # Analytical + Monte Carlo mixture: for each bettor, simulate exact binomial counts
    # of straight bets (-110, EV=-4.55%) and 3-leg parlays (p=0.125, +5.2x, EV=-22.5%)
    n_parlay = rng.binomial(n_bets_arr, parlay_share)
    n_straight = n_bets_arr - n_parlay

    wins_straight = rng.binomial(n_straight, 0.500)
    wins_parlay = rng.binomial(n_parlay, 0.125)

    profit_straight = wager_arr * (wins_straight * 0.9091 - (n_straight - wins_straight))
    profit_parlay = wager_arr * (wins_parlay * 5.2000 - (n_parlay - wins_parlay))
    total_profit = profit_straight + profit_parlay
    total_loss = -total_profit  # positive = lost money

    # Financial distress metrics:
    # 1. "Break the bank" (loss > 100% of annual disposable income, or DI <= 0 & loss > 0)
    # 2. "Severe financial strain" (loss > 25% of annual disposable income)
    if disp_inc <= 0:
        p_break = np.mean(total_loss > 0)
        p_strain = np.mean(total_loss > 0)
    else:
        p_break = np.mean(total_loss > disp_inc)
        p_strain = np.mean(total_loss > 0.25 * disp_inc)

    return {
        "mean_profit": float(np.mean(total_profit)),
        "median_profit": float(np.median(total_profit)),
        "p95_loss": float(np.percentile(total_loss, 95)),
        "p_break_cond": float(p_break),
        "p_strain_cond": float(p_strain),
    }


def main():
    rng = np.random.default_rng(2026)

    print("=== PART 1: RE-EVALUATING THE 4 PROFILES FROM TABLE 9 (BEFORE vs. AFTER) ===")
    t9_profiles = [
        ("TX Married 3+ Owner $100k M 35-44",    100_000, "TX", "married", "3+", "owner",    "35-44", "Male"),
        ("NY Single 1 Renter $50k M 25-34",       50_000, "NY", "single",  "1",  "renter",   "25-34", "Male"),
        ("OR Married 2 Mortgage $75k F 25-34",    75_000, "OR", "married", "2",  "mortgage", "25-34", "Female"),
        ("NV Single 2 Owner $200k F 55-64",      200_000, "NV", "single",  "2",  "owner",    "55-64", "Female"),
    ]
    rows = []
    for label, inc, st, ms, hh, hs, age, gen in t9_profiles:
        di = disposable_income(inc, st, ms, hh, hs)
        # 1-year and 5-year corrected simulations
        r1 = simulate_bettor_population(age, gen, inc, di, parlay_share=0.30, years=1, rng=rng)
        r5 = simulate_bettor_population(age, gen, inc, di, parlay_share=0.30, years=5, rng=rng)
        part = PARTICIPATION_RATE[(age, gen)]
        rows.append({
            "Profile": label,
            "DispInc_1yr": round(di, 0),
            "MeanLoss_1yr": round(-r1["mean_profit"], 0),
            "P_Strain25%_1yr": f"{100*r1['p_strain_cond']:.1f}%",
            "P_Break_1yr": f"{100*r1['p_break_cond']:.1f}%",
            "P_Break_5yr(vs1yrDI)": f"{100*r5['p_break_cond']:.1f}%",
            "PopRate": f"{100*part:.0f}%",
            "Pop_Break_5yr": f"{100*part*r5['p_break_cond']:.2f}%",
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== PART 2B: POSITIVE-BUFFER DEMOGRAPHIC SWEEP ($50k, $65k, $90k, $150k, Single Renter TX) ===")
    sweep = []
    for age in ["21-24", "25-34", "35-44", "45-54", "55-64", "65+"]:
        for gen in ["Male", "Female"]:
            for inc in [50_000, 65_000, 90_000, 150_000]:
                di = disposable_income(inc, "TX", "single", "1", "renter")
                r1 = simulate_bettor_population(age, gen, inc, di, parlay_share=0.35, years=1, n_bettors=15_000, rng=rng)
                r5 = simulate_bettor_population(age, gen, inc, di, parlay_share=0.35, years=5, n_bettors=15_000, rng=rng)
                part = PARTICIPATION_RATE[(age, gen)]
                sweep.append({
                    "Age": age, "Gender": gen, "Income": inc, "DispInc": round(di, 0),
                    "MeanLoss_1yr": round(-r1["mean_profit"], 0),
                    "Cond_Strain25%_1yr": 100 * r1["p_strain_cond"],
                    "Cond_Break_1yr": 100 * r1["p_break_cond"],
                    "Cond_Break_5yr": 100 * r5["p_break_cond"],
                    "PartRate%": 100 * part,
                    "Pop_Break_5yr%": 100 * part * r5["p_break_cond"],
                })
    df = pd.DataFrame(sweep)

    print("\n--- TOP 10 HIGHEST-RISK GROUPS (CONDITIONAL ON BEING AN ACTIVE BETTOR, 5-YR RUIN) ---")
    print(df.sort_values("Cond_Break_5yr", ascending=False).head(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n--- TOP 10 HIGHEST-RISK GROUPS (POPULATION-WIDE PREVALENCE = Participation x Ruin) ---")
    print(df.sort_values("Pop_Break_5yr%", ascending=False).head(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== PART 3: PARLAY SHARE EFFECT (Male 25-34, $50k, Single Renter TX) ===")
    di50 = disposable_income(50_000, "TX", "single", "1", "renter")
    p_rows = []
    for ps in [0.0, 0.20, 0.40, 0.60, 0.80]:
        r1 = simulate_bettor_population("25-34", "Male", 50_000, di50, parlay_share=ps, years=1, n_bettors=25_000, rng=rng)
        r5 = simulate_bettor_population("25-34", "Male", 50_000, di50, parlay_share=ps, years=5, n_bettors=25_000, rng=rng)
        p_rows.append({
            "ParlayShare": f"{int(ps*100)}%",
            "DispInc": round(di50, 0),
            "MeanLoss_1yr": round(-r1["mean_profit"], 0),
            "P95_Loss_1yr": round(r1["p95_loss"], 0),
            "Cond_Strain25%_1yr": f"{100*r1['p_strain_cond']:.1f}%",
            "Cond_Break_1yr": f"{100*r1['p_break_cond']:.1f}%",
            "Cond_Break_5yr": f"{100*r5['p_break_cond']:.1f}%",
        })
    print(pd.DataFrame(p_rows).to_string(index=False))


if __name__ == "__main__":
    main()
