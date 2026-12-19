
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports"

CUSTOMER_FILE = DATA_DIR / "customers.csv"
REPORT_FILE = REPORT_DIR / "partC_customer_intelligence.md"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

RANDOM_STATE = 42
N_INIT = 10
K_VALUES = range(2, 8)


# ==================================================
# 2. DUNN INDEX
# ==================================================

def calculate_dunn_index(data, labels):
    """
    Calculate the Dunn index using its definition:

    Minimum distance between points in different clusters
    divided by the maximum within-cluster diameter.
    """

    clusters = np.unique(labels)

    maximum_diameter = 0.0
    minimum_separation = np.inf

    for cluster_id in clusters:
        cluster_points = data[labels == cluster_id]

        if len(cluster_points) > 1:
            diameter = float(pdist(cluster_points).max())
        else:
            diameter = 0.0

        maximum_diameter = max(
            maximum_diameter,
            diameter
        )

    for i, cluster_a in enumerate(clusters):
        points_a = data[labels == cluster_a]

        for cluster_b in clusters[i + 1:]:
            points_b = data[labels == cluster_b]

            separation = float(
                cdist(points_a, points_b).min()
            )

            minimum_separation = min(
                minimum_separation,
                separation
            )

    if maximum_diameter == 0:
        return np.nan

    return minimum_separation / maximum_diameter


# ==================================================
# 3. MARKDOWN TABLE FORMATTER
# ==================================================

def dataframe_to_markdown(dataframe, decimals=4):
    """Convert a DataFrame into a Markdown table."""

    display_df = dataframe.copy()

    for column in display_df.select_dtypes(
        include=["number"]
    ).columns:
        display_df[column] = display_df[column].map(
            lambda value: (
                f"{value:.{decimals}f}"
                if pd.notna(value)
                else "N/A"
            )
        )

    headers = [str(column) for column in display_df.columns]

    rows = [
        [str(value) for value in row]
        for row in display_df.itertuples(
            index=False,
            name=None
        )
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# ==================================================
# 4. BUSINESS NAMES AND ACTIONS
# ==================================================

BUSINESS_DETAILS = {
    "monthly_orders": (
        "Frequent Customers",
        "Introduce loyalty rewards or subscription benefits "
        "to encourage repeat orders."
    ),
    "avg_order_value_inr": (
        "High-Value Customers",
        "Promote premium restaurant options and curated "
        "meal bundles."
    ),
    "promo_share": (
        "Promotion-Using Customers",
        "Use targeted coupons and limited-time offers "
        "to encourage orders."
    ),
    "late_night_share": (
        "Late-Night Customers",
        "Promote late-night offers and plan restaurant "
        "and rider availability during late hours."
    ),
}


def describe_segments(profile_means, overall_means, customer_features):
    """
    Give each segment a descriptive name based on the
    feature where its mean is furthest above the overall
    customer mean, measured in standardised units.

    If no feature is above the overall mean, use a
    balanced-profile description.
    """

    overall_std = customer_features.std(ddof=0).replace(
        0,
        np.nan
    )

    details = {}

    for cluster_id, means in profile_means.iterrows():

        relative_scores = (
            (means - overall_means) / overall_std
        ).replace([np.inf, -np.inf], np.nan).fillna(0)

        strongest_feature = relative_scores.idxmax()

        if relative_scores[strongest_feature] <= 0:
            details[cluster_id] = (
                "Balanced-Profile Customers",
                "Use general engagement campaigns and monitor "
                "future ordering behaviour before targeting "
                "a specialised offer."
            )
        else:
            details[cluster_id] = BUSINESS_DETAILS[
                strongest_feature
            ]

    return details


# ==================================================
# 5. LOAD AND VALIDATE CUSTOMER DATA
# ==================================================

if not CUSTOMER_FILE.exists():
    raise FileNotFoundError(
        f"Could not find customer data: {CUSTOMER_FILE}"
    )

customers = pd.read_csv(CUSTOMER_FILE)

missing_columns = [
    column for column in FEATURES
    if column not in customers.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

customer_features = customers[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

if customer_features.isna().any().any():
    missing_counts = customer_features.isna().sum()

    raise ValueError(
        "Missing or non-numeric values were found in "
        "the clustering features:\n"
        f"{missing_counts[missing_counts > 0].to_string()}\n"
        "Resolve these values before running Task 1."
    )

if not np.isfinite(customer_features.to_numpy()).all():
    raise ValueError(
        "Infinite values were found in customer features."
    )

if len(customer_features) < 7:
    raise ValueError(
        "At least seven customer records are needed "
        "to test K values from 2 to 7."
    )

constant_columns = customer_features.columns[
    customer_features.nunique() <= 1
].tolist()

if constant_columns:
    print(
        "Warning: Constant behavioural features found:",
        constant_columns
    )


# ==================================================
# 6. STANDARDISE THE FOUR FEATURES
# ==================================================

scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    customer_features
)

overall_means = customer_features.mean()


# ==================================================
# 7. RUN K-MEANS FOR K=2 TO K=7
# ==================================================

cluster_results = []
models = {}

print("\nK-MEANS CLUSTERING RESULTS")
print("-" * 55)

for k in K_VALUES:

    model = KMeans(
        n_clusters=k,
        n_init=N_INIT,
        random_state=RANDOM_STATE
    )

    labels = model.fit_predict(scaled_features)

    actual_clusters = np.unique(labels).size

    if actual_clusters != k:
        raise ValueError(
            f"K-Means produced {actual_clusters} clusters for K={k}. "
            "Check the customer data for duplicate or low-variation records."
        )

    dunn_value = calculate_dunn_index(
        scaled_features,
        labels
    )

    models[k] = model

    cluster_results.append({
        "K": k,
        "WCSS": model.inertia_,
        "Dunn Index": dunn_value,
    })

metrics_table = pd.DataFrame(cluster_results)

print(
    metrics_table.to_string(
        index=False,
        formatters={
            "WCSS": "{:.4f}".format,
            "Dunn Index": "{:.6f}".format,
        }
    )
)


# ==================================================
# 8. SELECT K USING THE ACTUAL RESULTS
# ==================================================

print("\nReview the WCSS elbow and Dunn index together.")
print("Do not select K using only one of these metrics.")

while True:
    try:
        selected_k = int(
            input("\nEnter the selected K (2 to 7): ").strip()
        )

        if selected_k not in K_VALUES:
            print("Enter a K value between 2 and 7.")
            continue

        break

    except ValueError:
        print("Enter a valid whole number.")

while True:
    selection_reason = input(
        "\nEnter the justification using both WCSS and Dunn: "
    ).strip()

    if len(selection_reason) >= 20:
        break

    print(
        "Please provide a meaningful justification "
        "that discusses both metrics."
    )


# ==================================================
# 9. FIT THE FINAL SELECTED K-MEANS MODEL
# ==================================================

selected_model = models[selected_k]

final_labels = selected_model.labels_

customers_with_clusters = customers.copy()

customers_with_clusters["segment"] = final_labels


# ==================================================
# 10. GENERATE SEGMENT PROFILES
# ==================================================

profile_means = (
    customer_features
    .assign(segment=final_labels)
    .groupby("segment")[FEATURES]
    .mean()
    .sort_index()
)

profile_sizes = (
    customers_with_clusters
    .groupby("segment")
    .size()
    .rename("Customer count")
    .sort_index()
)

segment_details = describe_segments(
    profile_means,
    overall_means,
    customer_features
)

profile_rows = []

for cluster_id in profile_means.index:

    business_name, action = segment_details[cluster_id]

    profile_rows.append({
        "Segment": int(cluster_id),
        "Business name": business_name,
        "Customer count": int(profile_sizes.loc[cluster_id]),
        "Monthly orders": profile_means.loc[
            cluster_id, "monthly_orders"
        ],
        "Average order value (INR)": profile_means.loc[
            cluster_id, "avg_order_value_inr"
        ],
        "Promo share": profile_means.loc[
            cluster_id, "promo_share"
        ],
        "Late-night share": profile_means.loc[
            cluster_id, "late_night_share"
        ],
        "Recommended action": action,
    })

profile_table = pd.DataFrame(profile_rows)


# ==================================================
# 11. FIT PCA ON ALL FOUR STANDARDISED FEATURES
# ==================================================

pca = PCA(n_components=4)

pca.fit(scaled_features)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(
    explained_variance
)

components_for_95 = int(
    np.searchsorted(
        cumulative_variance,
        0.95
    ) + 1
)

if not np.isclose(
    explained_variance.sum(),
    1.0,
    atol=1e-6
):
    raise AssertionError(
        "PCA explained-variance ratios do not sum to 1."
    )

pca_variance_table = pd.DataFrame({
    "Component": ["PC1", "PC2", "PC3", "PC4"],
    "Explained variance ratio": explained_variance,
    "Cumulative explained variance": cumulative_variance,
})


# ==================================================
# 12. TRANSFORM SELECTED CLUSTER CENTROIDS
# ==================================================

centroids_2d = pca.transform(
    selected_model.cluster_centers_
)[:, :2]

centroid_table = pd.DataFrame({
    "Segment": range(selected_k),
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1],
})


# ==================================================
# 13. CREATE THE FINAL TASK 1 REPORT
# ==================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

report_sections = [
    "# Part C – Customer Intelligence",
    "",
    "## Task 1 – Customer Segmentation and PCA",
    "",
    "### Standardisation and K-Means",
    "",
    "The four behavioural features were standardised using "
    "StandardScaler before applying K-Means clustering.",
    "",
    f"K-Means was evaluated for K=2 to K=7 using "
    f"{N_INIT} initialisations and random seed {RANDOM_STATE}.",
    "",
    "The WCSS represents the within-cluster sum of squares. "
    "The Dunn index is calculated as the minimum distance "
    "between points in different clusters divided by the "
    "maximum distance between two points in the same cluster.",
    "",
    dataframe_to_markdown(metrics_table),
    "",
    "### Selected number of clusters",
    "",
    f"The selected number of clusters is **K={selected_k}**.",
    "",
    selection_reason,
    "",
    "### Segment profiles",
    "",
    "The following table reports the size and means of all "
    "four original, unscaled behavioural features for each "
    "segment. Business names and actions are based on the "
    "relative feature profiles.",
    "",
    dataframe_to_markdown(profile_table),
    "",
    "### PCA explained variance",
    "",
    "PCA was fitted on all four standardised behavioural features.",
    "",
    dataframe_to_markdown(pca_variance_table),
    "",
    f"The number of principal components needed to retain "
    f"at least 95% of the variance is **{components_for_95}**.",
    "",
    "### Two-dimensional PCA coordinates of cluster centroids",
    "",
    "The selected K-Means centroids were transformed using "
    "the fitted PCA model. The table reports their PC1 and "
    "PC2 coordinates.",
    "",
    dataframe_to_markdown(centroid_table),
    "",
    "### PCA limitation",
    "",
    "PCA is a linear method, so it may not preserve complex "
    "non-linear relationships in customer behaviour. "
    "Representing the data in two dimensions also loses "
    "information from the remaining components.",
    "",
    "### Reproducibility",
    "",
    f"- Number of customer records: {len(customers)}",
    f"- Features: {', '.join(FEATURES)}",
    "- Scaling: StandardScaler",
    f"- K-Means initialisations: {N_INIT}",
    f"- Random seed: {RANDOM_STATE}",
    f"- Selected K: {selected_k}",
    "- PCA input: all four standardised features",
]

REPORT_FILE.write_text(
    "\n".join(report_sections) + "\n",
    encoding="utf-8"
)


# ==================================================
# 14. DISPLAY FINAL RESULTS
# ==================================================

print("\nSELECTED K:", selected_k)

print("\nSEGMENT PROFILES")
print(profile_table.to_string(index=False))

print("\nPCA EXPLAINED VARIANCE")
print(
    pca_variance_table.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print(
    "\nComponents required for 95% variance:",
    components_for_95
)

print("\nPCA CENTROID COORDINATES")
print(
    centroid_table.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print(f"\nTask 1 report saved to: {REPORT_FILE}")
print("\nPart C Task 1 completed.")
