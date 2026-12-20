
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]

PSI_EPSILON = 0.0001
DRIFT_THRESHOLD = 0.20


def calculate_psi(reference, comparison):
    """Calculate PSI using bins based on reference-data quantiles."""

    reference = pd.to_numeric(
        pd.Series(reference), errors="coerce"
    ).dropna()

    comparison = pd.to_numeric(
        pd.Series(comparison), errors="coerce"
    ).dropna()

    if reference.empty or comparison.empty:
        raise ValueError("Cannot calculate PSI for an empty distribution.")

    quantiles = np.linspace(0, 1, 11)
    edges = np.unique(reference.quantile(quantiles).to_numpy())

    # A constant reference feature has only one possible bin.
    if len(edges) == 1:
        return 0.0, 1

    # Extend the first and last bins to include all comparison values.
    bin_edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))

    reference_bins = pd.cut(
        reference,
        bins=bin_edges,
        include_lowest=True,
    )

    comparison_bins = pd.cut(
        comparison,
        bins=bin_edges,
        include_lowest=True,
    )

    bin_count = len(bin_edges) - 1

    reference_proportions = (
        reference_bins.value_counts(sort=False).to_numpy()
        / len(reference)
    )

    comparison_proportions = (
        comparison_bins.value_counts(sort=False).to_numpy()
        / len(comparison)
    )

    # Small values prevent division by zero and log(0).
    reference_proportions = np.where(
        reference_proportions == 0,
        PSI_EPSILON,
        reference_proportions,
    )

    comparison_proportions = np.where(
        comparison_proportions == 0,
        PSI_EPSILON,
        comparison_proportions,
    )

    psi = np.sum(
        (comparison_proportions - reference_proportions)
        * np.log(comparison_proportions / reference_proportions)
    )

    return float(psi), bin_count


def calculate_weather_psi(reference, comparison):
    """Calculate categorical PSI for the four weather categories."""

    reference = (
        reference.fillna("missing")
        .astype(str)
        .str.lower()
    )

    comparison = (
        comparison.fillna("missing")
        .astype(str)
        .str.lower()
    )

    reference_counts = (
        reference.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
    )

    comparison_counts = (
        comparison.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
    )

    reference_proportions = (
        reference_counts.to_numpy() / len(reference)
    )

    comparison_proportions = (
        comparison_counts.to_numpy() / len(comparison)
    )

    reference_proportions = np.where(
        reference_proportions == 0,
        PSI_EPSILON,
        reference_proportions,
    )

    comparison_proportions = np.where(
        comparison_proportions == 0,
        PSI_EPSILON,
        comparison_proportions,
    )

    psi = np.sum(
        (comparison_proportions - reference_proportions)
        * np.log(comparison_proportions / reference_proportions)
    )

    return float(psi)


def drift_label(psi):
    if psi < 0.10:
        return "No meaningful drift"
    elif psi <= DRIFT_THRESHOLD:
        return "Monitor"
    return "Significant drift"


def compare_numeric_features(reference, comparison, comparison_name):
    results = []

    for feature in NUMERIC_FEATURES:
        reference_values = pd.to_numeric(
            reference[feature], errors="coerce"
        ).dropna()

        comparison_values = pd.to_numeric(
            comparison[feature], errors="coerce"
        ).dropna()

        if reference_values.empty or comparison_values.empty:
            raise ValueError(
                f"Empty values found for numeric feature: {feature}"
            )

        ks_result = ks_2samp(
            reference_values,
            comparison_values,
        )

        psi, bin_count = calculate_psi(
            reference_values,
            comparison_values,
        )

        results.append({
            "Feature": feature,
            "Comparison": comparison_name,
            "Reference rows": len(reference_values),
            "Comparison rows": len(comparison_values),
            "KS statistic": round(float(ks_result.statistic), 4),
            "KS p-value": round(float(ks_result.pvalue), 6),
            "PSI": round(psi, 4),
            "Bins": bin_count,
            "Drift status": drift_label(psi),
        })

    return results


def compare_weather(reference, comparison, comparison_name):
    psi = calculate_weather_psi(
        reference["weather"],
        comparison["weather"],
    )

    reference_weather = (
        reference["weather"].fillna("missing").astype(str).str.lower()
    )

    comparison_weather = (
        comparison["weather"].fillna("missing").astype(str).str.lower()
    )

    return {
        "Feature": "weather",
        "Comparison": comparison_name,
        "Reference rows": len(reference_weather),
        "Comparison rows": len(comparison_weather),
        "KS statistic": "N/A",
        "KS p-value": "N/A",
        "PSI": round(psi, 4),
        "Bins": len(WEATHER_CATEGORIES),
        "Drift status": drift_label(psi),
    }


def create_shifted_test_data(test):
    """Create a shifted copy without changing the original test file."""

    shifted = test.copy()

    # Introduce a clear numerical shift.
    shifted["distance_km"] = shifted["distance_km"] + 4

    # Increase heavy_rain to exactly 25% of the test rows.
    target_heavy_rain = round(len(shifted) * 0.25)

    weather = shifted["weather"].astype("object").copy()

    current_heavy_rain = (
        weather.fillna("missing").astype(str).str.lower()
        == "heavy_rain"
    ).sum()

    if current_heavy_rain > target_heavy_rain:
        raise ValueError(
            "Existing heavy_rain count exceeds the 25% target."
        )

    rows_to_change = target_heavy_rain - current_heavy_rain

    eligible_indices = shifted.index[
        ~(
            weather.fillna("missing").astype(str).str.lower()
            == "heavy_rain"
        )
    ].to_numpy()

    rng = np.random.default_rng(42)

    selected_indices = rng.choice(
        eligible_indices,
        size=rows_to_change,
        replace=False,
    )

    weather.loc[selected_indices] = "heavy_rain"
    shifted["weather"] = weather

    actual_heavy_rain = (
        shifted["weather"].fillna("missing").astype(str).str.lower()
        == "heavy_rain"
    ).sum()

    assert actual_heavy_rain == target_heavy_rain

    return shifted, target_heavy_rain


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    required_columns = NUMERIC_FEATURES + ["weather"]

    for column in required_columns:
        if column not in train.columns or column not in test.columns:
            raise ValueError(f"Required column is missing: {column}")

    shifted_test, target_heavy_rain = create_shifted_test_data(test)

    # Compare original test data with the training reference.
    normal_results = compare_numeric_features(
        train,
        test,
        "Train vs Test",
    )

    normal_results.append(
        compare_weather(train, test, "Train vs Test")
    )

    # Compare deliberately shifted test data with the same reference.
    shifted_results = compare_numeric_features(
        train,
        shifted_test,
        "Train vs Shifted Test",
    )

    shifted_results.append(
        compare_weather(train, shifted_test, "Train vs Shifted Test")
    )

    normal_table = pd.DataFrame(normal_results)
    shifted_table = pd.DataFrame(shifted_results)

    print("\nPART E - TASK 5: DRIFT DETECTION")
    print("=" * 75)

    print("\nDATASET DETAILS")
    print(f"Training rows: {len(train)}")
    print(f"Testing rows: {len(test)}")
    print(f"Shifted test rows: {len(shifted_test)}")
    print(
        "Target heavy_rain rows in shifted test:",
        target_heavy_rain,
    )
    print(
        "Actual heavy_rain percentage:",
        round(
            (target_heavy_rain / len(shifted_test)) * 100,
            2,
        ),
        "%",
    )

    print("\nTABLE 1: ORIGINAL TRAIN VS TEST")
    print(normal_table.to_string(index=False))

    print("\nTABLE 2: ORIGINAL TRAIN VS SHIFTED TEST")
    print(shifted_table.to_string(index=False))

    normal_significant = normal_table[
        normal_table["PSI"] > DRIFT_THRESHOLD
    ]

    shifted_distance = shifted_table[
        shifted_table["Feature"] == "distance_km"
    ].iloc[0]

    print("\nVERIFICATION")
    if normal_significant.empty:
        print("PASS: No original feature has PSI above 0.20.")
    else:
        print(
            "CHECK: Original features above PSI 0.20:",
            normal_significant["Feature"].tolist(),
        )

    if shifted_distance["PSI"] > DRIFT_THRESHOLD:
        print(
            "PASS: Shifted distance_km has PSI above 0.20."
        )
    else:
        print(
            "FAIL: Shifted distance_km did not exceed PSI 0.20."
        )

    print("\nDRIFT INTERPRETATION")
    print("PSI below 0.10: No meaningful drift.")
    print("PSI from 0.10 to 0.20: Monitor.")
    print("PSI above 0.20: Significant drift.")

    assert normal_significant.empty, (
        "Unexpected significant drift in the original comparison."
    )

    assert shifted_distance["PSI"] > DRIFT_THRESHOLD, (
        "The shifted distance feature did not trigger the drift threshold."
    )

    print("\nALL DRIFT DETECTION CHECKS PASSED.")


if __name__ == "__main__":
    main()
