"""
Markov Regime-Switching Monte Carlo vs. i.i.d. Monte Carlo for Sports Betting
=============================================================================
Demonstrates how adding:
  1) Empirical bet-type <-> bet-size coupling (from Rutgers Table 12, p. 117)
  2) Realistic asymmetric payouts (straight -110, 3-leg parlay, 5-leg parlay)
  3) A 3-state Markov loss-chasing process (Calm -> Tilted -> Deep Tilt)
transforms the loss tail, skewness, and financial-ruin probability — and shows
why a "cool-off circuit breaker" works in a Markov model (impossible in i.i.d.).
"""

import numpy as np
import pandas as pd

# Bet types: (win_prob, net_win_multiplier, baseline_stake_ratio_from_Table12)
#   0: Straight (-110):     p=0.500, +0.909x (EV = -4.55%),  higher stake (1.25x)
#   1: Short Parlay (3-leg):p=0.140, +4.700x (EV = -20.2%),  smaller stake (0.55x)
#   2: Long Parlay (5-leg): p=0.040, +16.50x (EV = -30.0%),  smallest stake (0.35x)
WIN_PROBS = np.array([0.500, 0.140, 0.040])
WIN_MULTS = np.array([0.9091, 4.700, 16.500])
BASE_STAKE_RATIO = np.array([1.25, 0.55, 0.35])

# State-dependent bet-type probabilities [Straight, ShortParlay, LongParlay]
STATE_BET_MIX = np.array([
    [0.70, 0.22, 0.08],  # State 0: Calm / Baseline
    [0.40, 0.35, 0.25],  # State 1: Chasing / Tilted
    [0.20, 0.30, 0.50],  # State 2: Deep Tilt / Desperation
])

# State-dependent stake escalation multiplier (unified with alpha_2 = min(4.5, alpha_stake**1.55))
ALPHA_STAKE_BASE = 1.8
STATE_STAKE_MULT = np.array([1.0, ALPHA_STAKE_BASE, min(4.5, ALPHA_STAKE_BASE ** 1.55)])


def run_markov_sim(
    n_paths: int = 20_000,
    n_bets: int = 160,         # ~1 year for Male 25-34
    base_unit: float = 45.0,   # baseline wager unit ($)
    mode: str = "markov",      # "iid_coupled", "markov", "markov_circuit_breaker"
    p_tilt_after_2loss: float = 0.35,
    p_deep_after_loss: float = 0.25,
    p_cool_on_win: float = 0.75,
    p_cool_natural: float = 0.10,
    seed: int = 2026,
):
    rng = np.random.default_rng(seed)

    state = np.zeros(n_paths, dtype=np.int32)
    loss_streak = np.zeros(n_paths, dtype=np.int32)
    cum_profit = np.zeros(n_paths, dtype=np.float64)
    min_profit = np.zeros(n_paths, dtype=np.float64)  # worst drawdown during the year
    total_wagered = np.zeros(n_paths, dtype=np.float64)
    time_in_tilt = np.zeros(n_paths, dtype=np.int32)

    # Precompute cumulative probs for vectorized sampling
    mix_cdf = np.cumsum(STATE_BET_MIX, axis=1)

    for _ in range(n_bets):
        if mode == "iid_coupled":
            active_state = np.zeros(n_paths, dtype=np.int32)
        else:
            active_state = state

        time_in_tilt += (active_state > 0)

        # 1) Sample bet type conditioned on current Markov state
        u_type = rng.random(n_paths)
        cdf_row = mix_cdf[active_state]
        bet_type = (u_type > cdf_row[:, 0]).astype(np.int32) + (u_type > cdf_row[:, 1]).astype(np.int32)

        # 2) Compute bet size coupled to BOTH bet type AND Markov state
        stake = base_unit * BASE_STAKE_RATIO[bet_type] * STATE_STAKE_MULT[active_state]
        total_wagered += stake

        # 3) Resolve bet outcome with realistic asymmetric payout
        win = rng.random(n_paths) < WIN_PROBS[bet_type]
        delta = np.where(win, stake * WIN_MULTS[bet_type], -stake)
        cum_profit += delta
        min_profit = np.minimum(min_profit, cum_profit)

        if mode == "iid_coupled":
            continue

        # 4) Update loss streak & Markov state transitions
        loss_streak = np.where(win, 0, loss_streak + 1)
        u_tr = rng.random(n_paths)

        # Transitions on WIN: cool down toward Calm
        cool_win = win & (state > 0) & (u_tr < p_cool_on_win)
        state = np.where(cool_win, np.maximum(0, state - 1), state)

        # Transitions on LOSS: escalate into Chasing / Deep Tilt
        esc_01 = (~win) & (state == 0) & (loss_streak >= 2) & (u_tr < p_tilt_after_2loss)
        esc_12 = (~win) & (state == 1) & (loss_streak >= 3) & (u_tr < p_deep_after_loss)
        state = np.where(esc_01, 1, state)
        state = np.where(esc_12, 2, state)

        # Natural cool-down between sessions
        u_nat = rng.random(n_paths)
        nat_cool = (state > 0) & (u_nat < p_cool_natural)
        state = np.where(nat_cool, state - 1, state)

        # Optional Policy Intervention: Mandatory 24h Cool-Off Circuit Breaker
        # Triggers after 3 consecutive losses -> resets behavioral state to Calm!
        if mode == "markov_circuit_breaker":
            breaker = loss_streak >= 3
            state = np.where(breaker, 0, state)
            loss_streak = np.where(breaker, 0, loss_streak)

    losses = -cum_profit
    max_drawdown = -min_profit
    return {
        "Mean_Loss": np.mean(losses),
        "Median_Loss": np.median(losses),
        "SD_Profit": np.std(cum_profit),
        "P95_Loss": np.percentile(losses, 95),
        "P99_Loss": np.percentile(losses, 99),
        "Mean_MaxDrawdown": np.mean(max_drawdown),
        "Pct_Bets_Tilted": 100.0 * np.mean(time_in_tilt / n_bets),
        "P(Loss > $1,122 LiqSav)": 100.0 * np.mean(losses > 1_122.0),
        "P(MaxDD > $1,122 LiqSav)": 100.0 * np.mean(max_drawdown > 1_122.0),
        "P(Loss > $5,000)": 100.0 * np.mean(losses > 5_000.0),
        "P(Loss > $8,975 DI)": 100.0 * np.mean(losses > 8_975.0),
    }


def main():
    # Benchmark bettor: Male 25-34, $50k, NY Single Renter (Engel DI=$8,975, LiqSav=$1,122)
    configs = [
        ("1. Coupled i.i.d. MC (No Memory)",             "iid_coupled"),
        ("2. Markov Loss-Chasing (Mild: p01=0.20)",      "markov_mild"),
        ("3. Markov Loss-Chasing (Strong: p01=0.35)",    "markov_strong"),
        ("4. Markov Strong + 3-Loss Cool-Off Breaker",   "markov_circuit_breaker"),
    ]

    rows = []
    for label, cfg in configs:
        if cfg == "markov_mild":
            res = run_markov_sim(mode="markov", p_tilt_after_2loss=0.20, p_deep_after_loss=0.15)
        elif cfg == "markov_strong":
            res = run_markov_sim(mode="markov", p_tilt_after_2loss=0.35, p_deep_after_loss=0.25)
        elif cfg == "markov_circuit_breaker":
            res = run_markov_sim(mode="markov_circuit_breaker", p_tilt_after_2loss=0.35, p_deep_after_loss=0.25)
        else:
            res = run_markov_sim(mode="iid_coupled")
        row = {"Model": label}
        row.update(res)
        rows.append(row)

    df = pd.DataFrame(rows)
    print("=== i.i.d. MONTE CARLO vs. MARKOV LOSS-CHASING (1 Year, 160 Bets, Male 25-34 $50k NY) ===")
    cols1 = ["Model", "Pct_Bets_Tilted", "Mean_Loss", "SD_Profit", "P95_Loss", "P99_Loss"]
    print(df[cols1].to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
    print("\n=== FINANCIAL DISTRESS TAIL PROBABILITIES (%) ===")
    cols2 = ["Model", "P(Loss > $1,122 LiqSav)", "P(MaxDD > $1,122 LiqSav)", "P(Loss > $5,000)", "P(Loss > $8,975 DI)"]
    print(df[cols2].to_string(index=False, float_format=lambda x: f"{x:.2f}%"))


if __name__ == "__main__":
    main()
