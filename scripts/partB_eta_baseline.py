
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# Load training and testing datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Calculate mean delivery time using training data
mean_delivery_time = train["delivery_time_min"].mean()

# Predict the same mean for every test order
y_pred = np.full(len(test), mean_delivery_time)

# Actual delivery times
y_test = test["delivery_time_min"]

# Calculate baseline RMSE
baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Required 30% improvement
target_rmse = baseline_rmse * 0.70

print("ETA REGRESSION - BASELINE")
print("-------------------------")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print(f"Mean delivery time: {mean_delivery_time:.4f}")
print(f"Baseline RMSE: {baseline_rmse:.4f} minutes")
print(f"Required RMSE: {target_rmse:.4f} minutes")
