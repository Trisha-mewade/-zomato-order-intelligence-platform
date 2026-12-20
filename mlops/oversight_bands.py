
from pathlib import Path
import json

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
TEST_PATH = ROOT / "data" / "test.csv"


def main():
    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    selected_threshold = float(threshold_data["threshold"])

    if selected_threshold != 0.11:
        raise ValueError(
            f"Expected selected threshold 0.11, found {selected_threshold}"
        )

    test_data = pd.read_csv(TEST_PATH)

    probabilities = model.predict_proba(test_data)[:, 1]

    results = pd.DataFrame({
        "probability": probabilities,
        "cancelled": test_data["cancelled"].astype(int)
    })

    results["risk_band"] = pd.cut(
        results["probability"],
        bins=[-float("inf"), 0.11, 0.50, float("inf")],
        labels=["Low", "Medium", "High"],
        right=False
    )

    total_orders = len(results)

    print("PART E - TASK 6: HUMAN OVERSIGHT BAND ANALYSIS")
    print(f"Test orders: {total_orders}")
    print("Risk boundaries: Low < 0.11; Medium 0.11 to < 0.50; High >= 0.50")

    print("\nRISK BAND RESULTS")

    for band in ["Low", "Medium", "High"]:
        group = results[results["risk_band"] == band]

        count = len(group)
        cancellations = int(group["cancelled"].sum())
        non_cancellations = count - cancellations
        per_1000 = count / total_orders * 1000

        print(f"\n{band} risk")
        print(f"Orders: {count}")
        print(f"Expected orders per 1,000: {per_1000:.2f}")
        print(f"Actual cancellations: {cancellations}")
        print(f"Actual non-cancellations: {non_cancellations}")

    print("\nTOTAL CHECK")
    print(f"Orders across all bands: {results['risk_band'].notna().sum()}")
    print("Analysis completed. No model was retrained or modified.")


if __name__ == "__main__":
    main()
