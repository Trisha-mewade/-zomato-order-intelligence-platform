
import pandas as pd
from pathlib import Path


REPORT_PATH = Path("reports/partA_data_audit.md")

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

EXPECTED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}


def log_checkpoint(df, step_name, report_lines):
    """Record row count and missing cells in the four specified columns."""

    row_count = len(df)

    missing_count = int(
        df[MISSING_COLUMNS].isna().sum().sum()
    )

    report_lines.append(
        f"| {step_name} | {row_count} | {missing_count} | - |"
    )

    print(
        f"{step_name}: "
        f"Rows = {row_count}, "
        f"Missing cells = {missing_count}"
    )


def clean_orders(df):
    """Apply the four required cleaning steps to the orders dataset."""

    df = df.copy()

    report_lines = [
        "# Part A: Data Cleaning Audit",
        "",
        "| Cleaning stage | Rows | Missing cells | Outliers flagged |",
        "|---|---:|---:|---:|"
    ]

    # Initial checkpoint
    log_checkpoint(df, "Raw data", report_lines)

    # STEP 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    log_checkpoint(
        df,
        "After step 1: Duplicate removal",
        report_lines
    )

    # STEP 2: Standardise strings
    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        df[column] = df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    df["city"] = df["city"].str.title()

    df["city"] = df["city"].replace({
        "Bangalore": "Bengaluru"
    })

    df["weather"] = df["weather"].replace({
        "NA": pd.NA
    })

    log_checkpoint(
        df,
        "After step 2: Text standardisation",
        report_lines
    )

    # STEP 3: Correct data types

    # Convert INR text values into numeric values
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype("string")
        .str.replace(r"^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )

    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"],
        errors="coerce"
    ).astype(float)

    # Parse year-first timestamps
    timestamps = df["order_ts"].astype("string")

    year_first = pd.to_datetime(
        timestamps,
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    # Parse day-first timestamps separately
    day_first = pd.to_datetime(
        timestamps,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = year_first.fillna(day_first)

    log_checkpoint(
        df,
        "After step 3: Type correction",
        report_lines
    )

    # STEP 4: Remove impossible values
    df = df[
        (df["items"] != 0)
        & (
            df["distance_km"].isna()
            | (df["distance_km"] >= 0)
        )
    ].copy()

    log_checkpoint(
        df,
        "After step 4: Impossible-value removal",
        report_lines
    )

    # ASSERTION CHECKS

    assert not df.duplicated().any(), (
        "Duplicate rows found."
    )

    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        "City values do not match the five expected cities."
    )

    assert (df["items"] >= 1).all(), (
        "Orders with fewer than one item found."
    )

    assert (df["distance_km"].dropna() > 0).all(), (
        "Non-positive delivery distances found."
    )

    assert df["order_ts"].notna().all(), (
        "Some timestamps could not be parsed."
    )

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    ).all(), "Timestamp outside the required date range."

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric."

    # Save audit log
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8"
    )

    print("\nAll cleaning assertions passed.")
    print(f"Cleaned row count: {len(df)}")

    return df


def flag_outliers(train, test):
    """Flag extreme order values using training-set IQR fences only."""

    train = train.copy()
    test = test.copy()

    # Calculate quartiles using training data only
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    # Calculate IQR and outlier boundaries
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    # Apply the same boundaries to both datasets
    for df in [train, test]:
        df["is_value_outlier"] = (
            (df["order_value_inr"] < lower_fence)
            | (df["order_value_inr"] > upper_fence)
        ).astype(int)

    train_outliers = int(train["is_value_outlier"].sum())
    test_outliers = int(test["is_value_outlier"].sum())

    print("\nOutlier detection completed.")
    print("Training outliers:", train_outliers)
    print("Testing outliers:", test_outliers)

    # Append outlier results to the existing audit report
    with REPORT_PATH.open("a", encoding="utf-8") as report:
        report.write(
            f"| Outlier detection - Training | {len(train)} | "
            f"{int(train[MISSING_COLUMNS].isna().sum().sum())} | "
            f"{train_outliers} |\n"
        )

        report.write(
            f"| Outlier detection - Testing | {len(test)} | "
            f"{int(test[MISSING_COLUMNS].isna().sum().sum())} | "
            f"{test_outliers} |\n"
        )

    return train, test


def impute_train_test(train, test):
    """Fill missing values using training-set statistics only."""

    train = train.copy()
    test = test.copy()

    # Identify numeric columns
    numeric_columns = train.select_dtypes(
        include="number"
    ).columns

    # Calculate medians using training data only
    medians = train[numeric_columns].median()

    # Calculate weather mode using training data only
    weather_mode = train["weather"].mode().iloc[0]

    # Apply training statistics to both datasets
    for df in [train, test]:
        df[numeric_columns] = df[numeric_columns].fillna(medians)

        df["weather"] = df["weather"].fillna(weather_mode)

    # Verify that no missing values remain
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    print("\nImputation completed.")
    print("Training missing values:", train.isna().sum().sum())
    print("Testing missing values:", test.isna().sum().sum())

    # Append imputation results to the existing audit report
    with REPORT_PATH.open("a", encoding="utf-8") as report:
        report.write(
            f"| Imputation - Training | {len(train)} | "
            f"{int(train[MISSING_COLUMNS].isna().sum().sum())} | - |\n"
        )

        report.write(
            f"| Imputation - Testing | {len(test)} | "
            f"{int(test[MISSING_COLUMNS].isna().sum().sum())} | - |\n"
        )
        
    return train, test


