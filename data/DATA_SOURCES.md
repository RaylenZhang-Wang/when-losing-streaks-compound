# Data Sources and Provenance

The two workbooks in `raw/` supply the household tables. The remaining CSV files contain published summary statistics.

| File | Primary Source | Official Download URL | Notes |
| :--- | :--- | :--- | :--- |
| `raw/fed_scf_2022_historical_tables.xlsx` | Federal Reserve Board — 2022 Survey of Consumer Finances (SCF) | https://www.federalreserve.gov/econres/files/scf2022_tables_internal_nominal_historical.xlsx | Official Fed workbook (included in `data/raw/`). |
| `fed_scf_2022_transaction_accounts.csv` | Extracted directly from `Table 6 22 %s & medians` in the Fed SCF 2022 workbook above | Same as above | Exact median transaction account balances (checking + savings + money market + call accounts) by income percentile, age, and housing status. |
| `raw/cu-income-quintiles-before-taxes-2023.xlsx` | U.S. Bureau of Labor Statistics — Consumer Expenditure Surveys (CEX) 2023, Table 1101 (*Quintiles of Income Before Taxes*) | https://www.bls.gov/cex/tables/calendar-year/mean-item-share-average-standard-error/cu-income-quintiles-before-taxes-2023.xlsx | Official BLS workbook (included in `data/raw/`). |
| `bls_cex_2023_table1101.csv` | Extracted directly from `Table 1101` in the BLS CEX 2023 workbook above via `scripts/extract_raw_data.py` | Same as above | Exact quintile means for income before/after taxes, food at home, housing, transportation, and healthcare. |
| `aga_2024_2025_sports_betting.csv` | American Gaming Association (AGA) Commercial Gaming Revenue Tracker (2024 & 2025) | https://www.americangaming.org/research/commercial-gaming-revenue-tracker/ | U.S. legal commercial sports betting handle, GGR, and hold %. |
| `raw/rutgers_nj_sports_wagering_2018_2019.pdf` & `raw/rutgers_nj_sports_wagering_2021.pdf` | Rutgers Center for Gambling Studies — Internet Sports Wagering in New Jersey (2018–2019 & 2021 Full Reports) | https://socialwork.rutgers.edu/centers/center-gambling-studies | Rutgers reports (linked separately); marginal counts, bet frequencies, and Table 12 bet-type wager sizes extracted into `rutgers_nj_wagering_marginals.csv`. |
| `raw/siena_2025_online_sports_betting_survey.pdf` | Siena College Research Institute — American Sports Fan Survey (2025 Release 3) | https://sri.siena.edu/wp-content/uploads/2025/08/ASFS2025-Release-3-Online-Sports-Betting_UpdatedMethodology.pdf | Siena survey (linked separately); U.S. online sports betting participation rates by age and gender. |
