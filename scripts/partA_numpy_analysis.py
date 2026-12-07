
import pandas as pd
import numpy as np

# Load imputed training data
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Merge restaurant and customer information
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left"
)

customers = customers.drop(columns=["city"])

merged = merged.merge(
    customers,
    on="customer_id",
    how="left"
)

# Extract columns as NumPy arrays
delivery = merged["delivery_time_min"].to_numpy()
cities = merged["city"].to_numpy()
weather = merged["weather"].to_numpy()

city_order = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
weather_order = ["clear", "rain", "heavy_rain"]

# NumPy calculation 1: Percentage of orders above 60 minutes
numpy_late_percentages = []

for city in city_order:
    city_mask = cities == city
    late_mask = (delivery > 60) & city_mask

    percentage = (
        np.sum(late_mask) / np.sum(city_mask)
    ) * 100

    numpy_late_percentages.append(percentage)

numpy_late_percentages = np.array(numpy_late_percentages)

# NumPy calculation 2: 5 x 3 mean delivery time matrix
numpy_mean_matrix = np.zeros((5, 3))

for i, city in enumerate(city_order):
    for j, condition in enumerate(weather_order):
        mask = (cities == city) & (weather == condition)
        numpy_mean_matrix[i, j] = np.mean(delivery[mask])

# Pandas results for comparison
pandas_late = (
    merged.assign(late=merged["delivery_time_min"] > 60)
    .groupby("city")["late"]
    .mean()
    .reindex(city_order)
    .to_numpy() * 100
)

pandas_matrix = (
    merged.pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean"
    )
    .reindex(index=city_order, columns=weather_order)
    .to_numpy()
)

# Calculate maximum absolute differences
late_difference = np.max(
    np.abs(numpy_late_percentages - pandas_late)
)

matrix_difference = np.max(
    np.abs(numpy_mean_matrix - pandas_matrix)
)

max_difference = max(late_difference, matrix_difference)

# Verify NumPy and pandas results match
assert np.allclose(
    numpy_late_percentages, pandas_late, atol=1e-6
)

assert np.allclose(
    numpy_mean_matrix, pandas_matrix, atol=1e-6
)

# Display results
print("NumPy late delivery percentages:")
print(dict(zip(city_order, numpy_late_percentages.round(2))))

print("\nNumPy mean delivery time matrix:")
print(pd.DataFrame(
    numpy_mean_matrix,
    index=city_order,
    columns=weather_order
).round(2))

print("\nMaximum absolute difference:", max_difference)
print("All NumPy and pandas assertions passed.")
