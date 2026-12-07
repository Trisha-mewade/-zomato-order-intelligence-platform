
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")

print("Training dataset loaded.")
print("Training rows:", len(train))


# --------------------------------------------------
# 2. SKEWNESS BEFORE AND AFTER LOG TRANSFORMATION
# --------------------------------------------------

delivery_skew_before = train["delivery_time_min"].skew()
value_skew_before = train["order_value_inr"].skew()

delivery_log = np.log1p(train["delivery_time_min"])
value_log = np.log1p(train["order_value_inr"])

delivery_skew_after = delivery_log.skew()
value_skew_after = value_log.skew()

skewness_table = pd.DataFrame({
    "Feature": ["delivery_time_min", "order_value_inr"],
    "Skewness Before": [
        delivery_skew_before,
        value_skew_before
    ],
    "Skewness After log1p": [
        delivery_skew_after,
        value_skew_after
    ]
})

print("\nSkewness comparison:")
print(skewness_table.round(4).to_string(index=False))


# --------------------------------------------------
# 3. TOP THREE FEATURES CORRELATED WITH DELIVERY TIME
# --------------------------------------------------

# Select numeric columns only
numeric_data = train.select_dtypes(include="number")

# Remove target and identifier columns
excluded_columns = [
    "delivery_time_min",
    "order_id",
    "customer_id",
    "restaurant_id"
]

features = numeric_data.drop(
    columns=excluded_columns,
    errors="ignore"
)

# Calculate correlation with delivery time
correlations = features.corrwith(
    train["delivery_time_min"]
).dropna()

# Rank by absolute correlation strength
top_three = (
    correlations
    .reindex(correlations.abs().sort_values(ascending=False).index)
    .head(3)
)

correlation_table = pd.DataFrame({
    "Feature": top_three.index,
    "Correlation with Delivery Time": top_three.values
})

print("\nTop three correlated features:")
print(correlation_table.round(4).to_string(index=False))


# --------------------------------------------------
# 4. DATA QUALITY ASSESSMENT
# --------------------------------------------------

# Load original raw data for quality checks
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Accuracy: identify impossible values
raw_items = pd.to_numeric(raw["items"], errors="coerce")
raw_distance = pd.to_numeric(raw["distance_km"], errors="coerce")

invalid_rows = (
    (raw_items == 0)
    | (raw_distance < 0)
)

accuracy_count = int(invalid_rows.sum())

# Completeness: identify missing values and text NA
missing_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

missing_cells = int(
    raw[missing_columns].isna().sum().sum()
)

text_na_mask = (
    raw["weather"].astype(str).str.strip() == "NA"
)

text_na_count = int(text_na_mask.sum())

incomplete_rows = (
    raw[missing_columns].isna().any(axis=1)
    | text_na_mask
)

completeness_count = int(incomplete_rows.sum())

# Consistency: identify exact duplicate rows
duplicate_count = int(raw.duplicated().sum())

bangalore_count = int(
    raw["city"].astype(str).str.strip().str.casefold()
    .eq("bangalore").sum()
)

# Timeliness: check timestamps against the required window
date_first = pd.to_datetime(
    raw["order_ts"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

year_first = pd.to_datetime(
    raw["order_ts"],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

parsed_dates = year_first.fillna(date_first)

valid_window = parsed_dates.between(
    pd.Timestamp("2026-01-01 00:00"),
    pd.Timestamp("2026-04-30 23:59")
)

outside_window_count = int((~valid_window).sum())

quality_table = pd.DataFrame([
    {
        "Dimension": "Accuracy",
        "Defect": "Zero items or negative delivery distance",
        "Affected Rows": accuracy_count,
        "Cleaning Step": "Step 4: Removed impossible rows"
    },
    {
        "Dimension": "Completeness",
        "Defect": (
            f"{missing_cells} missing cells and "
            f"{text_na_count} text NA weather entries"
        ),
        "Affected Rows": completeness_count,
        "Cleaning Step": (
            "Step 2: Converted text NA to missing; "
            "imputation performed later"
        )
    },
    {
        "Dimension": "Consistency",
        "Defect": (
            f"{duplicate_count} duplicate rows and "
            f"{bangalore_count} Bangalore city labels"
        ),
        "Affected Rows": (
            f"{duplicate_count} duplicate rows removed; "
            f"{bangalore_count} city labels standardised"
        ),
        "Cleaning Step": (
            "Step 1: Removed duplicates; "
            "Step 2: Standardised city names"
        )
    },
    {
        "Dimension": "Timeliness",
        "Defect": (
            "Timestamps outside the required date window "
            "or unparseable"
        ),
        "Affected Rows": outside_window_count,
        "Cleaning Step": (
            "Step 3: Parsed timestamps and validated date range"
        )
    }
])

print("\nData quality assessment:")
print(quality_table.to_string(index=False))


# --------------------------------------------------
# 5. SAVE EDA REPORT
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)

report_lines = [
    "# Part A – Exploratory Data Analysis",
    "",
    "**Data source:** `data/train_imputed.csv`",
    "",
    "**Scope:** All statistical analysis uses training data only.",
    "",
    "## 1. Skewness before and after log transformation",
    "",
    skewness_table.round(4).to_markdown(index=False),
    "",
    "A positive skew indicates a longer right tail. "
    "Log transformation can reduce right skewness.",
    "",
    "## 2. Top three features correlated with delivery time",
    "",
    correlation_table.round(4).to_markdown(index=False),
    "",
    "Correlation ranges from -1 to +1. "
    "The sign indicates direction; absolute value indicates strength. "
    "Correlation does not establish causation.",
    "",
    "## 3. Data quality assessment",
    "",
    quality_table.to_markdown(index=False),
    "",
    "Timeliness was checked against the required date window "
    "of 1 January 2026 to 30 April 2026.",
    ""
]

Path("reports/partA_eda.md").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\nEDA report saved to reports/partA_eda.md")
print("EDA completed successfully.")
