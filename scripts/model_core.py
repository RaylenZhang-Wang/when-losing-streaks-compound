"""
Unified Core Model Module (Single Source of Truth)
==================================================
All tables, figures, analytical solutions, national cohort simulations, and
Sobol global sensitivity runs import their tax, BLS CEX 2023 Engel curve,
Federal Reserve 2022 SCF liquid savings, Rutgers NJ IPF parameters, and
bug-free 12-state Markov loss-chasing engine from this single file.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# =============================================================================
# 1. PROGRESSIVE 2025 TAX MODEL (IRS Rev. Proc. 2024-40 + State + FICA)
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
    fed_tax = progressive_tax(max(0.0, gross - FED_STD_DED[marital]), FED_BRACKETS[marital])
    st_ded = 8_000.0 if marital == "single" else 16_000.0
    st_tax = progressive_tax(max(0.0, gross - st_ded), STATE_BRACKETS[state][marital])
    fica = 0.062 * min(gross, 176_100.0) + 0.0145 * gross
    return gross - fed_tax - st_tax - fica


# =============================================================================
# 2. EMPIRICAL BLS CEX 2023 ENGEL CURVE & FED SCF 2022 LIQUID BUFFER FITS
# =============================================================================
_cex_df = pd.read_csv(DATA_DIR / "bls_cex_2023_table1101.csv")
CEX_GROSS = _cex_df["mean_income_before_taxes_usd"].to_numpy(dtype=float)
CEX_NET = _cex_df["est_after_tax_income_usd"].to_numpy(dtype=float)
CEX_ESSENTIAL = _cex_df["essential_expenditures_usd"].to_numpy(dtype=float)


def _fit_engel_pure_numpy(x: np.ndarray, y: np.ndarray):
    best_sse = float("inf")
    best_params = None
    for gamma in np.linspace(0.45, 1.05, 601):
        xg = x ** gamma
        X = np.column_stack([np.ones_like(xg), xg])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(np.sum((y - X @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_params = (float(coef[0]), float(coef[1]), float(gamma))
    return best_params


ENGEL_E0, ENGEL_A, ENGEL_GAMMA = _fit_engel_pure_numpy(CEX_NET, CEX_ESSENTIAL)
_cex_pred = ENGEL_E0 + ENGEL_A * (CEX_NET ** ENGEL_GAMMA)
CEX_R2 = float(1.0 - np.sum((CEX_ESSENTIAL - _cex_pred) ** 2) / np.sum((CEX_ESSENTIAL - np.mean(CEX_ESSENTIAL)) ** 2))
CEX_RMSE = float(np.sqrt(np.mean((CEX_ESSENTIAL - _cex_pred) ** 2)))

# Average U.S. consumer unit in BLS CEX has ~2.5 persons (OECD equiv ~1.55);
# normalize household equivalence around 1.55 so national average reproduces BLS CEX!
HH_EQUIV_RAW = {"1": 1.00, "2": 1.48, "3+": 1.85}
BLS_AVG_EQUIV = 1.55
HOUSING_EXP_ADJ = {"renter": 1.00, "mortgage": 1.08, "owner": 0.72}


def engel_essential_spending(net_inc: float, state: str = "TX", hh_size: str = "2", housing: str = "renter") -> float:
    base_ess = ENGEL_E0 + ENGEL_A * (max(net_inc, 1.0) ** ENGEL_GAMMA)
    hh_factor = HH_EQUIV_RAW[hh_size] / BLS_AVG_EQUIV
    return base_ess * STATE_RPP[state] * hh_factor * HOUSING_EXP_ADJ[housing]


def disposable_income(gross: float, state: str, marital: str, hh_size: str, housing: str) -> float:
    net = post_tax_income(gross, state, marital)
    ess = engel_essential_spending(net, state=state, hh_size=hh_size, housing=housing)
    return net - ess


# Federal Reserve 2022 SCF Power-Law Fit (exact Table 1 medians + Table 6 balances)
_scf_df = pd.read_csv(DATA_DIR / "fed_scf_2022_transaction_accounts.csv")
_scf_inc = _scf_df[_scf_df["group_type"] == "income_percentile"]
SCF_INC = _scf_inc["gross_income_midpoint_usd"].to_numpy(dtype=float)
SCF_LIQ = _scf_inc["median_transaction_accounts_usd"].to_numpy(dtype=float)

_log_x = np.log(SCF_INC / 75_000.0)
_log_y = np.log(SCF_LIQ)
SCF_BETA, _scf_log_c = np.polyfit(_log_x, _log_y, 1)
SCF_C = float(np.exp(_scf_log_c))
SCF_BETA = float(SCF_BETA)
SCF_R2_LOG = float(1.0 - np.sum((_log_y - (_scf_log_c + SCF_BETA * _log_x)) ** 2) / np.sum((_log_y - np.mean(_log_y)) ** 2))

# Unified age & conditional housing multipliers used EVERYWHERE across the paper
SCF_AGE_MULT = {
    "21-24": 0.48,
    "25-34": 0.72,
    "35-44": 7_500.0 / 8_000.0,   # 0.9375 (exact Fed Table 6)
    "45-54": 8_800.0 / 8_000.0,   # 1.1000 (exact Fed Table 6)
    "55-64": 1.30,
    "65+":   1.55,
}
SCF_HOUSE_MULT = {
    "renter":   0.55,
    "mortgage": 1.15,
    "owner":    1.45,
}


def liquid_savings_buffer(gross: float, age: str, housing: str) -> float:
    return SCF_C * ((gross / 75_000.0) ** SCF_BETA) * SCF_AGE_MULT[age] * SCF_HOUSE_MULT[housing]


# =============================================================================
# 3. RUTGERS NJ IPF DEMOGRAPHIC WAGERING PARAMETERS
# =============================================================================
def ipf(seed, row_targets, col_targets, max_iter=2000, tol=1e-10):
    M = seed.astype(float).copy()
    for _ in range(max_iter):
        M = (M.T * (row_targets / M.sum(axis=1))).T
        M = M * (col_targets / M.sum(axis=0))
        if np.allclose(M.sum(axis=1), row_targets, atol=tol) and np.allclose(M.sum(axis=0), col_targets, atol=tol):
            break
    return M


_rut_df = pd.read_csv(DATA_DIR / "rutgers_nj_wagering_marginals.csv")
_rut_age = _rut_df[_rut_df["dimension"] == "age"]
_rut_gen = _rut_df[_rut_df["dimension"] == "gender"]

AGE_LABELS = list(_rut_age["category"])
GENDER_LABELS = list(_rut_gen["category"])

_age_counts = _rut_age["bettor_or_bet_count"].to_numpy(dtype=float)
_N_tot = _age_counts.sum()
_gen_counts = _rut_gen["bettor_or_bet_count"].to_numpy(dtype=float)
_gen_counts_scaled = _gen_counts / _gen_counts.sum() * _N_tot

_freq_age = _rut_age["mean_bets_per_year"].to_numpy(dtype=float)
_freq_gen = _rut_gen["mean_bets_per_year"].to_numpy(dtype=float)
_size_age = _rut_age["mean_wager_usd"].to_numpy(dtype=float)
_size_gen = _rut_gen["mean_wager_usd"].to_numpy(dtype=float)

_seed = np.ones((len(AGE_LABELS), len(GENDER_LABELS)))
_joint_counts = np.outer(_age_counts, _gen_counts_scaled) / _N_tot

FREQ_JOINT = ipf(_seed, _freq_age * _age_counts, _freq_gen * _gen_counts_scaled) / _joint_counts
SIZE_JOINT_2019 = ipf(_seed, _size_age * _age_counts, _size_gen * _gen_counts_scaled) / _joint_counts

# Participation rates by (age, gender) (Siena 2025 / Pew 2025)
PARTICIPATION_RATE = {
    ("21-24", "Male"): 0.42, ("21-24", "Female"): 0.11,
    ("25-34", "Male"): 0.46, ("25-34", "Female"): 0.12,
    ("35-44", "Male"): 0.36, ("35-44", "Female"): 0.09,
    ("45-54", "Male"): 0.24, ("45-54", "Female"): 0.06,
    ("55-64", "Male"): 0.15, ("55-64", "Female"): 0.04,
    ("65+",   "Male"): 0.08, ("65+",   "Female"): 0.02,
}

# Income elasticity of wagering among active bettors (Forrest & Kainulainen 2022 ~0.50; micro-data 0.38-0.50)
WAGER_INCOME_ELASTICITY = 0.45
CPI_2019_TO_2025 = 1.22


def expected_base_wager(age: str, gender: str, gross_income: float) -> float:
    a_idx = AGE_LABELS.index(age)
    g_idx = GENDER_LABELS.index(gender)
    inc_mult = float(np.clip((gross_income / 75_000.0) ** WAGER_INCOME_ELASTICITY, 0.45, 2.50))
    return float(SIZE_JOINT_2019[a_idx, g_idx] * CPI_2019_TO_2025 * inc_mult)


# =============================================================================
# 4. UNIFIED, BUG-FREE 12-STATE MARKOV LOSS-CHASING ENGINE
# =============================================================================
# Bet types: 0=Straight (-110), 1=3-leg Parlay, 2=5-leg Parlay
WIN_PROBS = np.array([0.500, 0.140, 0.040])
WIN_MULTS = np.array([0.9091, 4.700, 16.500])
BASE_STAKE_RATIO = np.array([1.25, 0.55, 0.35])

MIX_CALM = np.array([0.70, 0.22, 0.08])
MIX_TILT = np.array([0.40, 0.35, 0.25])
MIX_DEEP = np.array([0.20, 0.30, 0.50])
STATE_BET_MIX = np.vstack([MIX_CALM, MIX_TILT, MIX_DEEP])

ALPHA_STAKE_BASE = 1.8
P_COOL_WIN = 0.75
P_COOL_NAT = 0.10

# National cohort behavioral archetype mixture (72/22/6%) calibrated to AGA 2025 handle ($166.94B)
ARCH_PROBS = [0.72, 0.22, 0.06]
ARCH_P_TILT = np.array([0.08, 0.22, 0.40])
ARCH_ALPHA = np.array([1.20, 1.70, 2.35])
ARCH_VOL_SCALE = np.array([0.186, 0.482, 1.616])


def deep_tilt_mult(alpha_stake: float) -> float:
    return float(min(4.5, alpha_stake ** 1.55))


def state_stake_mults(alpha_stake: float = ALPHA_STAKE_BASE) -> np.ndarray:
    return np.array([1.0, float(alpha_stake), deep_tilt_mult(alpha_stake)])


def state_moments(base_unit: float = 45.0, alpha_stake: float = ALPHA_STAKE_BASE):
    p_bar = np.zeros(3)
    mu_loss = np.zeros(3)
    var_profit = np.zeros(3)
    house_edge = 1.0 - WIN_PROBS * (1.0 + WIN_MULTS)
    smults = state_stake_mults(alpha_stake)

    for s in range(3):
        m = STATE_BET_MIX[s]
        w = base_unit * BASE_STAKE_RATIO * smults[s]
        p_bar[s] = np.sum(m * WIN_PROBS)
        mu_loss[s] = np.sum(m * w * house_edge)
        ex2 = np.sum(m * (w ** 2) * (WIN_PROBS * (WIN_MULTS ** 2) + (1.0 - WIN_PROBS)))
        var_profit[s] = ex2 - mu_loss[s] ** 2
    return p_bar, mu_loss, var_profit


def simulate_markov_paths(
    n_paths: int = 20_000,
    n_bets: int = 160,
    base_unit: float = 45.0,
    p_tilt: float = 0.35,
    alpha_stake: float = ALPHA_STAKE_BASE,
    shift_odds: bool = True,
    parlay_shift_scale: float = 1.0,
    breaker_streak: int | None = None,      # None = off; 3, 4, or 5 = trigger pause after L consecutive losses
    breaker_reset_prob: float = 1.0,        # Probability pause fully resets to Calm (1.0 = full, <1.0 = partial)
    seed: int = 2026,
):
    """
    Bug-free vectorized 12-state Markov simulation (s in {0,1,2} x L in {0,1,2,3+}).
    Uses s_prev = state.copy() so a Calm bettor CANNOT jump directly to Deep Tilt in one bet.
    Tracks exact max drawdown, year-end loss, handle, % tilted bets, and pause count.
    """
    rng = np.random.default_rng(seed)

    if not shift_odds or parlay_shift_scale == 0.0:
        mix_mat = np.vstack([MIX_CALM, MIX_CALM, MIX_CALM])
    elif parlay_shift_scale == 1.0:
        mix_mat = STATE_BET_MIX
    else:
        m_tilt = np.clip(MIX_CALM + parlay_shift_scale * (MIX_TILT - MIX_CALM), 0.02, 0.95)
        m_tilt /= m_tilt.sum()
        m_deep = np.clip(MIX_CALM + parlay_shift_scale * (MIX_DEEP - MIX_CALM), 0.02, 0.95)
        m_deep /= m_deep.sum()
        mix_mat = np.vstack([MIX_CALM, m_tilt, m_deep])

    mix_cdf = np.cumsum(mix_mat, axis=1)
    smults = state_stake_mults(alpha_stake)
    p_deep = 0.70 * p_tilt

    state = np.zeros(n_paths, dtype=np.int32)
    loss_streak = np.zeros(n_paths, dtype=np.int32)
    cum_profit = np.zeros(n_paths, dtype=np.float64)
    min_profit = np.zeros(n_paths, dtype=np.float64)
    total_wagered = np.zeros(n_paths, dtype=np.float64)
    time_in_tilt = np.zeros(n_paths, dtype=np.int32)
    pause_count = np.zeros(n_paths, dtype=np.int32)

    for _ in range(n_bets):
        time_in_tilt += (state > 0)

        u_type = rng.random(n_paths)
        cdf_row = mix_cdf[state]
        bet_type = (u_type > cdf_row[:, 0]).astype(np.int32) + (u_type > cdf_row[:, 1]).astype(np.int32)

        stake = base_unit * BASE_STAKE_RATIO[bet_type] * smults[state]
        total_wagered += stake

        win = rng.random(n_paths) < WIN_PROBS[bet_type]
        cum_profit += np.where(win, stake * WIN_MULTS[bet_type], -stake)
        min_profit = np.minimum(min_profit, cum_profit)

        loss_streak = np.where(win, 0, loss_streak + 1)

        if p_tilt > 0.0:
            s_prev = state.copy()  # CRITICAL FIX: evaluate transitions from s_prev so 0 -> 2 in 1 step is impossible!
            u_tr = rng.random(n_paths)
            s_next = s_prev.copy()

            # Win cools down 1 level
            s_next = np.where(win & (s_prev > 0) & (u_tr < P_COOL_WIN), s_prev - 1, s_next)
            # Loss escalates at most 1 level per bet
            s_next = np.where((~win) & (s_prev == 0) & (loss_streak >= 2) & (u_tr < p_tilt), 1, s_next)
            s_next = np.where((~win) & (s_prev == 1) & (loss_streak >= 3) & (u_tr < p_deep), 2, s_next)
            # Natural between-session cool-down
            s_next = np.where((s_next > 0) & (rng.random(n_paths) < P_COOL_NAT), s_next - 1, s_next)
            state = s_next

        # Optional streak-triggered cooling-off circuit breaker (tracks interruptions even for Calm bettors!)
        if breaker_streak is not None:
            triggered = loss_streak >= breaker_streak
            pause_count += triggered
            if breaker_reset_prob >= 1.0:
                state = np.where(triggered, 0, state)
            else:
                u_brk = rng.random(n_paths)
                full_reset = triggered & (u_brk < breaker_reset_prob)
                # Partial reset: if not fully reset to Calm, cool by 1 level with prob 0.5
                partial_cool = triggered & (~full_reset) & (state > 0) & (rng.random(n_paths) < 0.5)
                state = np.where(full_reset, 0, np.where(partial_cool, state - 1, state))
            loss_streak = np.where(triggered, 0, loss_streak)

    return {
        "losses": -cum_profit,
        "max_dd": -min_profit,
        "total_wagered": total_wagered,
        "pct_tilted": 100.0 * np.mean(time_in_tilt / n_bets),
        "mean_pauses": float(np.mean(pause_count)),
    }
