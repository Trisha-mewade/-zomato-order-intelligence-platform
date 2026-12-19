
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error


# 1. LOAD INTERACTION DATA
interactions = pd.read_csv("data/interactions.csv")

# Support the common customer_id naming as well as user_id.
if "user_id" not in interactions.columns and "customer_id" in interactions.columns:
    interactions = interactions.rename(columns={"customer_id": "user_id"})

required_columns = ["user_id", "restaurant_id", "rating"]
missing_columns = [
    col for col in required_columns
    if col not in interactions.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}. "
        f"Available columns: {list(interactions.columns)}"
    )

interactions = interactions[required_columns].copy()

if interactions.isna().any().any():
    raise ValueError("Interaction data contains missing values.")

interactions["rating"] = pd.to_numeric(
    interactions["rating"], errors="raise"
)

# Convert IDs to numeric values for correct matching and tie-breaking.
for col in ["user_id", "restaurant_id"]:
    interactions[col] = pd.to_numeric(
        interactions[col], errors="raise"
    )

if interactions.duplicated(["user_id", "restaurant_id"]).any():
    raise ValueError(
        "Duplicate user-restaurant ratings found. "
        "Check interactions.csv before continuing."
    )

print("Interaction records:", len(interactions))
print("Unique users:", interactions["user_id"].nunique())
print("Unique restaurants:", interactions["restaurant_id"].nunique())


# 2. CALCULATE INTERACTION MATRIX SPARSITY
full_matrix = interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

total_possible_ratings = full_matrix.shape[0] * full_matrix.shape[1]
actual_ratings = int(full_matrix.notna().sum().sum())

sparsity = (
    1 - actual_ratings / total_possible_ratings
) * 100

print("\nINTERACTION MATRIX")
print("Matrix dimensions:", full_matrix.shape)
print("Actual ratings:", actual_ratings)
print("Possible ratings:", total_possible_ratings)
print(f"Matrix sparsity: {sparsity:.4f}%")


# 3. SPLIT RATINGS INTO TRAINING AND TEST SETS
train_data, test_data = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

print("\nTRAIN-TEST SPLIT")
print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))


# 4. BUILD TRAINING MATRIX AND CALCULATE USER MEANS
train_matrix = train_data.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

global_train_mean = train_data["rating"].mean()

user_means = train_matrix.mean(axis=1)

# Mean-centre each user's ratings.
centered_matrix = train_matrix.sub(
    user_means, axis=0
).fillna(0)


# 5. CALCULATE ITEM-ITEM COSINE SIMILARITY
similarity_values = cosine_similarity(
    centered_matrix.T
)

similarity_matrix = pd.DataFrame(
    similarity_values,
    index=centered_matrix.columns,
    columns=centered_matrix.columns
)


# 6. DEFINE ITEM-BASED RATING PREDICTION
def predict_rating(
    user_id,
    target_restaurant,
    ratings_matrix,
    centered_ratings,
    similarities,
    means,
    global_mean
):
    # Cold-start user: use global training mean.
    if user_id not in ratings_matrix.index:
        return global_mean

    user_mean = means.loc[user_id]

    # Restaurant not present in the fitted similarity matrix.
    if target_restaurant not in similarities.index:
        return user_mean

    # Find restaurants rated by this user in the training data.
    rated_restaurants = ratings_matrix.loc[user_id].dropna().index

    # Get similarities between the target and rated restaurants.
    neighbour_similarities = similarities.loc[
        target_restaurant, rated_restaurants
    ]

    # Keep only positive similarities.
    neighbour_similarities = neighbour_similarities[
        neighbour_similarities > 0
    ]

    if neighbour_similarities.empty:
        return user_mean

    # Sort by similarity descending, then restaurant ID ascending.
    neighbours = pd.DataFrame({
        "restaurant_id": neighbour_similarities.index,
        "similarity": neighbour_similarities.values
    })

    neighbours = neighbours.sort_values(
        ["similarity", "restaurant_id"],
        ascending=[False, True]
    ).head(10)

    selected_restaurants = neighbours["restaurant_id"].tolist()
    selected_similarities = neighbours["similarity"].to_numpy()

    # Get the user's mean-centred ratings for selected neighbours.
    selected_ratings = centered_ratings.loc[
        user_id, selected_restaurants
    ].to_numpy()

    weighted_deviation = np.sum(
        selected_similarities * selected_ratings
    ) / np.sum(np.abs(selected_similarities))

    return user_mean + weighted_deviation


# 7. EVALUATE GLOBAL-MEAN AND ITEM-BASED PREDICTORS
global_predictions = np.full(
    len(test_data), global_train_mean
)

item_predictions = []

for _, row in test_data.iterrows():
    prediction = predict_rating(
        row["user_id"],
        row["restaurant_id"],
        train_matrix,
        centered_matrix,
        similarity_matrix,
        user_means,
        global_train_mean
    )

    item_predictions.append(prediction)

global_rmse = np.sqrt(
    mean_squared_error(
        test_data["rating"], global_predictions
    )
)

item_rmse = np.sqrt(
    mean_squared_error(
        test_data["rating"], item_predictions
    )
)

print("\nRECOMMENDER EVALUATION")
print("=" * 65)
print(f"Global Mean RMSE: {global_rmse:.4f}")
print(f"Item-Based RMSE:  {item_rmse:.4f}")

if item_rmse < global_rmse:
    print("Result: Item-based collaborative filtering performs better.")
else:
    print("WARNING: Item-based RMSE is not lower than global-mean RMSE.")


# 8. REFIT THE RECOMMENDER USING ALL RATINGS
final_matrix = full_matrix.copy()

final_global_mean = interactions["rating"].mean()
final_user_means = final_matrix.mean(axis=1)

final_centered_matrix = final_matrix.sub(
    final_user_means, axis=0
).fillna(0)

final_similarity_values = cosine_similarity(
    final_centered_matrix.T
)

final_similarity_matrix = pd.DataFrame(
    final_similarity_values,
    index=final_centered_matrix.columns,
    columns=final_centered_matrix.columns
)


# 9. GENERATE TOP-5 RECOMMENDATIONS FOR USERS 1, 2 AND 3
users_to_recommend = [1, 2, 3]
all_restaurants = interactions["restaurant_id"].unique()

recommendation_results = []

for user_id in users_to_recommend:

    # Exclude every restaurant rated by this user in the full dataset.
    already_rated = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    candidate_restaurants = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    predictions = []

    for restaurant_id in candidate_restaurants:
        predicted_rating = predict_rating(
            user_id,
            restaurant_id,
            final_matrix,
            final_centered_matrix,
            final_similarity_matrix,
            final_user_means,
            final_global_mean
        )

        predictions.append({
            "User ID": user_id,
            "Restaurant ID": restaurant_id,
            "Predicted Rating": predicted_rating
        })

    user_recommendations = pd.DataFrame(predictions)

    # Rank using predicted ratings rounded to 6 decimal places.
    user_recommendations["Rounded Rating"] = (
        user_recommendations["Predicted Rating"].round(6)
    )

    user_recommendations = user_recommendations.sort_values(
        ["Rounded Rating", "Restaurant ID"],
        ascending=[False, True]
    ).head(5)

    user_recommendations = user_recommendations.drop(
        columns=["Rounded Rating"]
    )

    if len(user_recommendations) < 5:
        raise ValueError(
            f"Fewer than five unrated restaurants available for user {user_id}."
        )

    recommendation_results.append(user_recommendations)


# 10. DISPLAY AND SAVE RESULTS
recommendations_df = pd.concat(
    recommendation_results, ignore_index=True
)

metrics_df = pd.DataFrame({
    "Metric": [
        "Matrix Sparsity (%)",
        "Global Mean RMSE",
        "Item-Based RMSE"
    ],
    "Value": [
        sparsity,
        global_rmse,
        item_rmse
    ]
})

print("\nTOP-5 RESTAURANT RECOMMENDATIONS")
print("=" * 65)

for user_id in users_to_recommend:
    print(f"\nUser {user_id}")

    user_results = recommendations_df[
        recommendations_df["User ID"] == user_id
    ]

    print(user_results.to_string(
        index=False,
        formatters={
            "Predicted Rating": "{:.6f}".format
        }
    ))

Path("reports").mkdir(parents=True, exist_ok=True)

metrics_df.to_csv(
    "reports/partC_recommender_metrics.csv",
    index=False
)

recommendations_df.to_csv(
    "reports/partC_recommendations.csv",
    index=False
)

print("\nResults saved:")
print("reports/partC_recommender_metrics.csv")
print("reports/partC_recommendations.csv")
