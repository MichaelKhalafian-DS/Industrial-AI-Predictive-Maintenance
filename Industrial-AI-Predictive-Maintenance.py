import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df = pd.read_csv("data/raw/MetroPT3(AirCompressor).csv")

# Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# Column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# Data types
print("\n--- DATASET INFORMATION ---")
df.info()

# Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# Descriptive statistics
print("\n--- DESCRIPTIVE STATISTICS ---")
print(df.describe().T)

# First five records
print("\n--- FIRST FIVE ROWS ---")
print(df.head())