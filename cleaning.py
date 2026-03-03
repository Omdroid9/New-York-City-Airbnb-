import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------
# Paths / Setup
# -------------------------
RAW_PATH = Path("AB_NYC_2019.csv")                 # place raw CSV in same folder as this script
OUT_DIR = Path("data/cleaned")
CLEAN_PATH = OUT_DIR / "airbnb_cleaned.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(RAW_PATH)

# -------------------------
# BEFORE CLEANING SUMMARY
# -------------------------
before_rows, before_cols = df.shape
before_missing_total = int(df.isna().sum().sum())
before_missing_by_col = df.isna().sum()
before_dupe_rows = int(df.duplicated().sum())
before_dupe_ids = int(df.duplicated(subset=["id"]).sum())

print("Before Cleaning")
print("Rows:", before_rows)
print("Columns:", before_cols)
print("Total Missing Values:", before_missing_total)
print("Duplicate Rows:", before_dupe_rows)
print("Duplicate IDs:", before_dupe_ids)
print("\nMissing by Column (Before):")
print(before_missing_by_col)

# -------------------------
# 1) Remove duplicates (prefer unique listing ID)
# -------------------------
df = df.drop_duplicates(subset=["id"]).copy()

# -------------------------
# 2) Handle Missing Values
# -------------------------
df["name"] = df["name"].fillna("Unknown")
df["host_name"] = df["host_name"].fillna("Unknown")
df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

# -------------------------
# 3) Convert Data Types
# -------------------------
df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")

numeric_cols = ["price", "minimum_nights", "availability_365", "latitude", "longitude"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows where critical numeric fields became NaN after coercion
df = df.dropna(subset=["price", "minimum_nights", "availability_365", "latitude", "longitude"]).copy()

# -------------------------
# 4) Standardize Categorical Columns
# -------------------------
df["neighbourhood_group"] = df["neighbourhood_group"].astype(str).str.strip().str.title()
df["room_type"] = df["room_type"].astype(str).str.strip().str.title()
df["neighbourhood"] = df["neighbourhood"].astype(str).str.strip()

# -------------------------
# 5) Validity Constraints
# -------------------------
# Price and nights should be positive; availability should be within [0, 365]
df = df[(df["price"] > 0) & (df["availability_365"].between(0, 365))]
df = df[(df["minimum_nights"] > 0) & (df["minimum_nights"] < 365)]

# Keep only plausible NYC coordinate bounds (slightly padded)
df = df[df["latitude"].between(40.45, 40.95) & df["longitude"].between(-74.30, -73.65)]

# -------------------------
# 6) Outlier Handling (IQR on price)
# -------------------------
Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Print bounds to report in your PDF (helps Step 2 + Audit)
print(f"\nPrice IQR bounds: lower={lower:.2f}, upper={upper:.2f}")

before_outlier_filter_rows = df.shape[0]
df = df[df["price"].between(lower, upper)].copy()
after_outlier_filter_rows = df.shape[0]

print("Rows removed by price outlier filter:", before_outlier_filter_rows - after_outlier_filter_rows)

# -------------------------
# AFTER CLEANING SUMMARY
# -------------------------
after_rows, after_cols = df.shape
after_missing_total = int(df.isna().sum().sum())
after_missing_by_col = df.isna().sum()
after_dupe_rows = int(df.duplicated().sum())
after_dupe_ids = int(df.duplicated(subset=["id"]).sum())

print("\nAfter Cleaning")
print("Rows:", after_rows)
print("Columns:", after_cols)
print("Total Missing Values:", after_missing_total)
print("Duplicate Rows:", after_dupe_rows)
print("Duplicate IDs:", after_dupe_ids)

print("\nMissing by Column After Cleaning:")
print(after_missing_by_col)

# -------------------------
# Save Cleaned Dataset
# -------------------------
df.to_csv(CLEAN_PATH, index=False)
print("\nSaved cleaned dataset to:", CLEAN_PATH)