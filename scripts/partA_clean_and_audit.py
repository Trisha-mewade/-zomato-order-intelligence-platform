
from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Import our cleaning function
from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test
)

# STEP 1: Load the original dataset
df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Original dataset loaded.")
print("Original rows:", len(df))

# STEP 2: Clean the dataset
cleaned_df = clean_orders(df)

# STEP 3: Split into training and testing datasets
train_df, test_df = train_test_split(
    cleaned_df,
    test_size=0.20,
    random_state=42,
    stratify=cleaned_df["cancelled"]
)

# Flag outliers
train_df, test_df = flag_outliers(train_df, test_df)

# Save datasets with missing values
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

# Impute missing values
train_imputed, test_imputed = impute_train_test(
    train_df, test_df
)

# Save imputed datasets
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("\nTrain-test split completed.")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("\nAll preprocessing completed.")

# STEP 4: Display the result
print("\nCleaning completed successfully.")
print("Cleaned rows:", len(cleaned_df))
print("Remaining columns:", len(cleaned_df.columns))
