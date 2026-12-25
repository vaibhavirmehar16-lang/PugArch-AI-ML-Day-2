# Day 2: NumPy & Pandas Data-Quality Report

## Overview
This project audits a sample relational dataset (`orders.csv` and `customers.csv`) using **NumPy** and **Pandas**, flags data-quality defects, generates a Markdown quality summary, and exports a cleaned dataset ready for downstream analysis.

## Concepts Practiced
- Loading tabular data into Pandas DataFrames and inspecting Series/dtypes
- Auditing missing values, exact duplicates, and ID duplicates
- Coercing and validating numeric and date columns
- Filtering invalid business records (`amount <= 0`)
- Performing `left` joins (`pd.merge`) to catch orphan foreign keys
- Computing vectorized numeric summary statistics with NumPy
- Aggregating revenue metrics with `groupby` and exporting reports/CSVs

## Project Structure
- `data/` — Raw sample datasets (`orders.csv`, `customers.csv`)
- `src/data_quality_report.py` — Main auditing and cleaning script
- `outputs/data_quality_summary.md` — Generated data-quality report
- `outputs/cleaned_orders.csv` — Cleaned and joined dataset

## How to Run
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/data_quality_report.py