# Data-Quality Report: Orders & Customers Dataset

## 1. Dataset Overview
- **Raw Orders Rows:** 11
- **Raw Orders Columns:** 6
- **Customers Reference Rows:** 5
- **Clean Valid Rows Exported:** 4 (36.4% retained)

## 2. Schema, Types & Missing Values (Raw Orders)
```text
             dtype  non_null_count  missing_count  missing_pct  unique_values
order_id       str              11              0         0.00             10
customer_id    str              11              0         0.00              6
order_date     str              11              0         0.00             10
category       str              10              1         9.09              4
amount         str              10              1         9.09              9
quantity     int64              11              0         0.00              5
```

## 3. Data-Quality Issues Detected
- **Exact Duplicate Rows:** 1
- **Duplicate `order_id` Entries:** 1
- **Non-Numeric Values in `amount`:** 1
- **Invalid Dates in `order_date`:** 1
- **Non-Positive (`<= 0`) Values in `amount`:** 1
- **Orphan Orders (Missing `customer_id` in `customers.csv`):** 1

## 4. NumPy Numeric Summary (Cleaned `amount`)
- **COUNT:** 4
- **MIN:** 3200.0
- **MEAN:** 10775.0
- **MEDIAN:** 8950.0
- **STD:** 7335.66
- **P95:** 20575.0
- **MAX:** 22000.0

## 5. Grouped Summary by City (Cleaned Data)
```text
     city  order_count  total_revenue  avg_order_value
Bengaluru            1         3200.0           3200.0
   Mumbai            1        22000.0          22000.0
     Pune            2        17900.0           8950.0
```

## 6. Grouped Summary by Category (Cleaned Data)
```text
       category  order_count  total_revenue
    Electronics            2        34500.0
Office Supplies            2         8600.0
```

## 7. Recommended Next Steps Before ML Modeling
- Investigate why `CUST999` is missing from `customers.csv` before dropping it in production.
- Decide whether missing `category` rows should be imputed as `'Unknown'` rather than dropped.
- Always deduplicate **before** train/validation/test splitting to prevent data leakage.