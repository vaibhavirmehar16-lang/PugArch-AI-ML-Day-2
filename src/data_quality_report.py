from pathlib import Path
import numpy as np
import pandas as pd


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSV files into Pandas DataFrames."""
    orders_df = pd.read_csv(data_dir / "orders.csv")
    customers_df = pd.read_csv(data_dir / "customers.csv")
    return orders_df, customers_df


def audit_missing_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize data types, missing counts, and missing percentages per column."""
    missing_count = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null_count": df.notna().sum(),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_values": df.nunique(dropna=True),
        }
    )
    return summary


def compute_numpy_numeric_stats(series: pd.Series) -> dict[str, float]:
    """Compute core numerical summary statistics using NumPy."""
    clean_arr = series.dropna().to_numpy(dtype=float)
    if clean_arr.size == 0:
        return {}

    return {
        "count": int(clean_arr.size),
        "min": float(np.min(clean_arr)),
        "mean": float(np.round(np.mean(clean_arr), 2)),
        "median": float(np.round(np.median(clean_arr), 2)),
        "std": float(np.round(np.std(clean_arr), 2)),
        "p95": float(np.round(np.percentile(clean_arr, 95), 2)),
        "max": float(np.max(clean_arr)),
    }


def generate_quality_report(data_dir: Path, output_dir: Path) -> None:
    """Run full data-quality audit, clean valid records, and export outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    orders_raw, customers_df = load_data(data_dir)

    # 1. Shape, types, and missing-value audit
    raw_rows, raw_cols = orders_raw.shape
    schema_audit = audit_missing_and_types(orders_raw)

    # 2. Duplicate audit
    exact_dup_count = int(orders_raw.duplicated().sum())
    dup_order_id_count = int(orders_raw["order_id"].duplicated().sum())

    # 3. Type coercion checks (catching strings hidden in numeric/date columns)
    df = orders_raw.copy()
    df["amount_num"] = pd.to_numeric(df["amount"], errors="coerce")
    df["order_date_parsed"] = pd.to_datetime(df["order_date"], errors="coerce")

    non_numeric_amount_count = int(
        (df["amount"].notna() & df["amount_num"].isna()).sum()
    )
    invalid_date_count = int(
        (df["order_date"].notna() & df["order_date_parsed"].isna()).sum()
    )

    # 4. Filtering for business-rule violations (negative/zero amounts)
    negative_amount_rows = df[df["amount_num"] <= 0]
    negative_amount_count = len(negative_amount_rows)

    # 5. Join (Left Merge) to check referential integrity against customers.csv
    joined_raw = df.merge(
        customers_df, on="customer_id", how="left", indicator=True
    )
    orphan_orders = joined_raw[joined_raw["_merge"] == "left_only"]
    orphan_count = len(orphan_orders)

    # 6. Build cleaned dataset (deduplicate + filter valid records)
    cleaned_df = (
        joined_raw.drop_duplicates(subset=["order_id"], keep="first")
        .loc[
            lambda d: (d["amount_num"] > 0)
            & (d["quantity"] > 0)
            & (d["order_date_parsed"].notna())
            & (d["category"].notna())
            & (d["_merge"] == "both")
        ]
        .copy()
    )

    # Replace raw columns with clean typed values and drop helper columns
    cleaned_df["amount"] = cleaned_df["amount_num"]
    cleaned_df["order_date"] = cleaned_df["order_date_parsed"].dt.strftime("%Y-%m-%d")
    cleaned_df = cleaned_df.drop(columns=["amount_num", "order_date_parsed", "_merge"])

    # 7. NumPy summary statistics on cleaned numeric amounts
    amount_stats = compute_numpy_numeric_stats(cleaned_df["amount"])

    # 8. Grouping summary by city and category
    city_summary = (
        cleaned_df.groupby("city", as_index=False)
        .agg(
            order_count=("order_id", "count"),
            total_revenue=("amount", "sum"),
            avg_order_value=("amount", "mean"),
        )
        .round(2)
    )

    category_summary = (
        cleaned_df.groupby("category", as_index=False)
        .agg(
            order_count=("order_id", "count"),
            total_revenue=("amount", "sum"),
        )
        .round(2)
    )

    # 9. Export cleaned dataset
    cleaned_csv_path = output_dir / "cleaned_orders.csv"
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    # 10. Export Markdown Data-Quality Report
    report_lines = [
        "# Data-Quality Report: Orders & Customers Dataset",
        "",
        "## 1. Dataset Overview",
        f"- **Raw Orders Rows:** {raw_rows}",
        f"- **Raw Orders Columns:** {raw_cols}",
        f"- **Customers Reference Rows:** {len(customers_df)}",
        f"- **Clean Valid Rows Exported:** {len(cleaned_df)} "
        f"({round((len(cleaned_df) / raw_rows) * 100, 1)}% retained)",
        "",
        "## 2. Schema, Types & Missing Values (Raw Orders)",
        "```text",
        schema_audit.to_string(),
        "```",
        "",
        "## 3. Data-Quality Issues Detected",
        f"- **Exact Duplicate Rows:** {exact_dup_count}",
        f"- **Duplicate `order_id` Entries:** {dup_order_id_count}",
        f"- **Non-Numeric Values in `amount`:** {non_numeric_amount_count}",
        f"- **Invalid Dates in `order_date`:** {invalid_date_count}",
        f"- **Non-Positive (`<= 0`) Values in `amount`:** {negative_amount_count}",
        f"- **Orphan Orders (Missing `customer_id` in `customers.csv`):** {orphan_count}",
        "",
        "## 4. NumPy Numeric Summary (Cleaned `amount`)",
    ]

    for metric, value in amount_stats.items():
        report_lines.append(f"- **{metric.upper()}:** {value}")

    report_lines.extend(
        [
            "",
            "## 5. Grouped Summary by City (Cleaned Data)",
            "```text",
            city_summary.to_string(index=False),
            "```",
            "",
            "## 6. Grouped Summary by Category (Cleaned Data)",
            "```text",
            category_summary.to_string(index=False),
            "```",
            "",
            "## 7. Recommended Next Steps Before ML Modeling",
            "- Investigate why `CUST999` is missing from `customers.csv` before dropping it in production.",
            "- Decide whether missing `category` rows should be imputed as `'Unknown'` rather than dropped.",
            "- Always deduplicate **before** train/validation/test splitting to prevent data leakage.",
        ]
    )

    report_path = output_dir / "data_quality_summary.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Report generated successfully: {report_path}")
    print(f"Cleaned dataset exported:      {cleaned_csv_path}")
    print(f"Rows retained: {len(cleaned_df)} / {raw_rows}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    generate_quality_report(
        data_dir=base_dir / "data",
        output_dir=base_dir / "outputs",
    )