"""
Reproducible Raw-to-Processed Data Extraction Script
====================================================
Reads the official Federal Reserve 2022 Survey of Consumer Finances (SCF)
Excel workbook (`data/raw/fed_scf_2022_historical_tables.xlsx`, sheet
`Table 6 22 %s & medians`) and writes the clean processed CSV
(`data/fed_scf_2022_transaction_accounts.csv`).

In the Federal Reserve workbook:
  - Top block (Rows 6-73):    Percentage of families holding each financial asset
  - Bottom block (Rows 80-145): Median value of holdings (in THOUSANDS of 2022 USD)
  - Column A (col 1): Family characteristic label
  - Column B (col 2): Transaction accounts (checking, savings, money market,
                      call accounts, and prepaid debit cards)
"""

from pathlib import Path
import openpyxl
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_SCF_XLSX = BASE_DIR / "data" / "raw" / "fed_scf_2022_historical_tables.xlsx"
OUT_SCF_CSV = BASE_DIR / "data" / "fed_scf_2022_transaction_accounts.csv"
SHEET_NAME = "Table 6 22 %s & medians"
INC_SHEET_NAME = "Table 1 01-22"

RAW_CEX_XLSX = BASE_DIR / "data" / "raw" / "cu-income-quintiles-before-taxes-2023.xlsx"
OUT_CEX_CSV = BASE_DIR / "data" / "bls_cex_2023_table1101.csv"
CEX_SHEET = "Table 1101"

# (group_type, pct_row, median_row, expected_label_substring, table1_income_row)
SCF_ROW_SPEC = [
    ("income_percentile", 10, 84,  "Less than 20", 11),
    ("income_percentile", 11, 85,  "20",           12),
    ("income_percentile", 12, 86,  "40",           13),
    ("income_percentile", 13, 87,  "60",           14),
    ("income_percentile", 14, 88,  "80",           15),
    ("income_percentile", 15, 89,  "90",           16),
    ("age_group",         19, 93,  "Less than 35", None),
    ("age_group",         20, 94,  "35",           None),
    ("age_group",         21, 95,  "45",           None),
    ("age_group",         22, 96,  "55",           None),
    ("age_group",         23, 97,  "65",           None),
    ("age_group",         24, 98,  "75",           None),
    ("housing_status",    64, 138, "Owner",        None),
    ("housing_status",    65, 139, "Renter",       None),
    ("all_families",       6, 80,  "All families", 7),
]


def extract_fed_scf_2022():
    if not RAW_SCF_XLSX.exists():
        raise FileNotFoundError(
            f"Raw SCF workbook not found at {RAW_SCF_XLSX}. "
            "Download from https://www.federalreserve.gov/econres/files/scf2022_tables_internal_nominal_historical.xlsx"
        )

    wb = openpyxl.load_workbook(RAW_SCF_XLSX, read_only=True, data_only=True)
    ws = wb[SHEET_NAME]
    rows_cache = {i: row for i, row in enumerate(ws.iter_rows(values_only=True), start=1)}

    # Pull exact 2022 median before-tax family income (in thousands) from Table 1 01-22
    ws_inc = wb[INC_SHEET_NAME]
    inc_rows_cache = {i: row for i, row in enumerate(ws_inc.iter_rows(values_only=True), start=1)}

    records = []
    for gtype, pct_r, med_r, expected_sub, t1_row in SCF_ROW_SPEC:
        lbl_med = str(rows_cache[med_r][0]).strip()
        assert expected_sub in lbl_med, f"Row {med_r} label mismatch: got '{lbl_med}', expected '{expected_sub}'"

        pct_holding = float(rows_cache[pct_r][1])
        med_usd = int(round(float(rows_cache[med_r][1]) * 1000.0))

        inc_usd = ""
        if t1_row is not None:
            vals = [c for c in inc_rows_cache[t1_row][1:] if c is not None]
            inc_usd = int(round(float(vals[-4]) * 1000.0))

        records.append({
            "group_type": gtype,
            "group_label": lbl_med.replace("\u2013", "-"),
            "gross_income_midpoint_usd": inc_usd,
            "pct_holding": pct_holding,
            "median_transaction_accounts_usd": med_usd,
            "source_sheet": SHEET_NAME,
            "source_row": med_r,
        })

    df = pd.DataFrame(records)
    df.to_csv(OUT_SCF_CSV, index=False)
    print(f"Extracted {len(df)} verified rows from '{RAW_SCF_XLSX.name}' [{SHEET_NAME}] -> {OUT_SCF_CSV.name}")
    print(df[["group_type", "group_label", "pct_holding", "median_transaction_accounts_usd", "source_row"]].to_string(index=False))


def extract_bls_cex_2023():
    if not RAW_CEX_XLSX.exists():
        raise FileNotFoundError(
            f"Raw BLS CEX workbook not found at {RAW_CEX_XLSX}. "
            "Download from https://www.bls.gov/cex/tables/calendar-year/mean-item-share-average-standard-error/cu-income-quintiles-before-taxes-2023.xlsx"
        )

    wb = openpyxl.load_workbook(RAW_CEX_XLSX, read_only=True, data_only=True)
    ws = wb[CEX_SHEET]
    rows = {i: row for i, row in enumerate(ws.iter_rows(values_only=True), start=1)}

    # Exact Mean rows in BLS Table 1101 (columns 3..7 = Lowest 20% .. Highest 20%)
    # R10: Income before taxes | R14: Income after taxes | R56: Total avg annual expenditures
    # R66: Food at home | R198: Housing | R400: Transportation | R466: Healthcare
    assert "Income before taxes" in str(rows[9][0])
    assert "Income after taxes" in str(rows[13][0])
    assert "Food at home" in str(rows[65][0])
    assert "Housing" in str(rows[197][0])
    assert "Transportation" in str(rows[399][0])
    assert "Healthcare" in str(rows[465][0])

    quintiles = ["Lowest 20 percent", "Second 20 percent", "Third 20 percent", "Fourth 20 percent", "Highest 20 percent"]
    records = []
    for idx, qname in enumerate(quintiles):
        col = 2 + idx  # 0-based index: 0=Item, 1=All CUs, 2=Lowest 20%, ..., 6=Highest 20%
        inc_pre = float(rows[10][col])
        inc_post = float(rows[14][col])
        tot_exp = float(rows[56][col])
        food_home = float(rows[66][col])
        housing = float(rows[198][col])
        transport = float(rows[400][col])
        health = float(rows[466][col])
        ess = food_home + housing + transport + health
        records.append({
            "quintile": qname,
            "mean_income_before_taxes_usd": int(round(inc_pre)),
            "est_after_tax_income_usd": int(round(inc_post)),
            "total_expenditures_usd": int(round(tot_exp)),
            "food_at_home_usd": int(round(food_home)),
            "housing_usd": int(round(housing)),
            "transportation_usd": int(round(transport)),
            "healthcare_usd": int(round(health)),
            "essential_expenditures_usd": int(round(ess)),
            "source_sheet": CEX_SHEET,
        })

    df = pd.DataFrame(records)
    df.to_csv(OUT_CEX_CSV, index=False)
    print(f"\nExtracted {len(df)} verified quintiles from '{RAW_CEX_XLSX.name}' [{CEX_SHEET}] -> {OUT_CEX_CSV.name}")
    print(df[["quintile", "mean_income_before_taxes_usd", "est_after_tax_income_usd", "essential_expenditures_usd"]].to_string(index=False))


if __name__ == "__main__":
    extract_fed_scf_2022()
    extract_bls_cex_2023()
