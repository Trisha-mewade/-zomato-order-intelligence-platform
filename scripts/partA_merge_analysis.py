
import pandas as pd
from pathlib import Path

# Load imputed training data and reference datasets
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Merge restaurant information
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

# Merge customer information
# Drop customers.city to avoid duplicate city columns
customers = customers.drop(columns=["city"])

merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

# Verify that every order found a matching restaurant and customer
assert (merged["_merge_restaurant"] == "both").all()
assert (merged["_merge_customer"] == "both").all()

# Confirm that merging did not change the number of orders
assert len(merged) == len(train)

# Analysis 1: Delivery time and cancellation rate by city and weather
city_weather_summary = (
    merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

# Convert cancellation rate to percentage
city_weather_summary["cancellation_rate"] *= 100

# Analysis 2: Percentage of orders with delivery time above 60 minutes
city_late_orders = (
    merged.assign(
        late_order=merged["delivery_time_min"] > 60
    )
    .groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        late_orders=("late_order", "sum")
    )
    .reset_index()
)

city_late_orders["percentage_above_60_min"] = (
    city_late_orders["late_orders"]
    / city_late_orders["total_orders"]
    * 100
)

# Save analysis tables
Path("reports").mkdir(exist_ok=True)

city_weather_summary.to_csv(
    "reports/city_weather_summary.csv", index=False
)

city_late_orders.to_csv(
    "reports/city_late_orders.csv", index=False
)

# Print results
print("Merge completed successfully.")
print("Training rows before merge:", len(train))
print("Rows after merge:", len(merged))

print("\nDelivery time and cancellation by city and weather:")
print(city_weather_summary.round(2).to_string(index=False))

print("\nPercentage of orders above 60 minutes by city:")
print(city_late_orders.round(2).to_string(index=False))

print("\nAll merge assertions passed.")
