"""
One-command reproduction script for:
  "When Losing Streaks Compound: A Markov Model of Loss-Chasing and
   Household Financial Risk in U.S. Online Sports Betting"

Runs all core simulations, prints Tables 1-3 and Sobol sensitivity indices,
and regenerates Figure 1 (figures/markov_phase_diagram.png) and
Figure 2 (figures/empirical_calibration_fig.png).
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
STEPS = [
    ("Step 0: Extract Raw Excel Workbooks (Fed SCF 2022 & BLS CEX 2023) -> data/*.csv", "extract_raw_data.py"),
    ("Table 1 & Demographic Sweep (Engel Curve + SCF Liquid Buffer)", "test_engel_liquidity.py"),
    ("Table 2 & Exact 12-State Analytical vs. 20,000-Path Monte Carlo", "markov_analytical_theory.py"),
    ("Figure 1 (2D Phase Diagram & Tail-Risk Survival Decomposition)", "markov_phase_diagram.py"),
    ("Figure 2, Table 3 & Sobol Global Sensitivity (BLS/SCF/AGA 2025)", "empirical_calibration.py"),
]


def main():
    print("=" * 72)
    print("Reproducing all tables and figures...")
    print("=" * 72)
    for title, script_name in STEPS:
        print(f"\n>>> Running: {title} ({script_name})")
        res = subprocess.run([sys.executable, str(SCRIPTS_DIR / script_name)], cwd=str(SCRIPTS_DIR))
        if res.returncode != 0:
            print(f"[ERROR] {script_name} exited with code {res.returncode}")
            sys.exit(res.returncode)
    print("\n" + "=" * 72)
    print("All tables printed and figures regenerated in ../figures/!")
    print("=" * 72)


if __name__ == "__main__":
    main()
