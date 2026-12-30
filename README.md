# When Losing Streaks Compound

**A Markov Model of Loss-Chasing and Household Financial Risk in U.S. Online Sports Betting**  
Raylen Zhang-Wang · Independent research · December 2026

[Explore the model](scripts/model_core.py) · [Check the data sources](data/DATA_SOURCES.md)

How much does a losing streak cost if it changes the way someone bets? This project models two responses to losses. A bettor can increase the next stake or switch to a longer parlay. A 12-state Markov chain tracks how those choices evolve over a losing streak.

## What changes when bettors chase losses?

For a simulated bettor with a $1,512 savings buffer, the model estimates how often the largest drop from a previous balance peak exceeds that buffer over 160 bets.

| Scenario | Probability of exceeding savings | 99th percentile drawdown |
| --- | ---: | ---: |
| Independent bets | 9.4% | $2,111 |
| Shift toward parlays only | 11.0% | $2,153 |
| Increase stakes only | 32.1% | $3,622 |
| Both responses | 46.3% | $4,488 |
| Both responses with a full reset after three losses | 14.4% | $2,353 |
| Both responses with a 50% chance of reset after four losses | 26.8% | $2,968 |

These are simulated outcomes for one benchmark profile. The effect of a pause depends on an assumed probability that the bettor returns to the calm state. The model does not establish how real bettors would respond.

![Probability of exceeding savings across model settings and drawdown distributions by scenario](figures/markov_phase_diagram.png)

## Reproduce the analysis

From the project folder, use Python 3.12 and the following commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Then run the last two commands.

The runner rebuilds two CSV files from the included Federal Reserve and BLS workbooks, prints results to the terminal and overwrites both figures. The source reports linked in the [data notes](data/DATA_SOURCES.md) are optional reading. No API keys are needed.

| Script in [scripts/](scripts/) | Output |
| --- | --- |
| [extract_raw_data.py](scripts/extract_raw_data.py) | Income, expenditure and liquid savings tables |
| [test_engel_liquidity.py](scripts/test_engel_liquidity.py) | Table 1 and demographic comparisons |
| [markov_analytical_theory.py](scripts/markov_analytical_theory.py) | Table 2, analytical checks and pause scenarios |
| [markov_phase_diagram.py](scripts/markov_phase_diagram.py) | Figure 1 and the benchmark results above |
| [empirical_calibration.py](scripts/empirical_calibration.py) | Figure 2, national estimates and sensitivity analysis |

Figure 1 uses 25,000 paths per benchmark scenario with seed 777. The separate pause analysis uses 20,000 high-chasing paths with seed 2026, so the estimates differ slightly. The remaining scripts preserve earlier simulations. They are outside the main run.

## Calibration and sensitivity

![Household spending, savings estimates and sensitivity to model assumptions](figures/empirical_calibration_fig.png)

The [MIT license](LICENSE) covers the code. Source data remain subject to their providers’ terms.
