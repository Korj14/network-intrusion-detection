import pandas as pd
import numpy as np

# 1. Load the subset
input_file = 'subset_2000.csv'
df = pd.read_csv(input_file)

print(f"Original Shape: {df.shape}")

# --- CRITICAL STEP: Make a Copy ---
# We create a deep copy to preserve the original dataframe 'df'
df_cleaned = df.copy()

# --- STEP 1: Remove Duplicates ---
# We look at all columns to identify full row duplicates
# Note: We are now modifying 'df_cleaned', NOT 'df'
rows_before = df_cleaned.shape[0]
df_cleaned = df_cleaned.drop_duplicates()
rows_after = df_cleaned.shape[0]
print(f"Dropped {rows_before - rows_after} duplicate rows.")

# --- STEP 2: Remove Missing Values ---
# This strictly removes rows with NaN/None.
# It preserves 0s and 1s as valid data.
rows_before = df_cleaned.shape[0]
df_cleaned = df_cleaned.dropna()
rows_after = df_cleaned.shape[0]
print(f"Dropped {rows_before - rows_after} rows with missing values.")

# --- STEP 3: Standardise Formats ---

# A. Standardise Column Names (Remove spaces)
df_cleaned.columns = df_cleaned.columns.str.replace(' ', '_')

# B. Optimise Numeric Types (Float -> Int)
# We iterate through float columns in the copy
for col in df_cleaned.select_dtypes(include=['float64']).columns:
    # Check if all values are whole numbers (e.g. 1.0, 0.0)
    if np.all(np.mod(df_cleaned[col], 1) == 0):
        df_cleaned[col] = df_cleaned[col].astype('int64')

# C. Clean Label Text (Strip whitespace)
label_col = df_cleaned.columns[-1]
if df_cleaned[label_col].dtype == 'object':
    df_cleaned[label_col] = df_cleaned[label_col].str.strip()

# --- Verification ---
print("\n--- Comparison ---")
print(f"Original Dataframe Shape: {df.shape}")
print(f"Cleaned Dataframe Shape:  {df_cleaned.shape}")

print("\n--- Final Data Types (Cleaned Copy) ---")
print(df_cleaned.dtypes)

# Save only the cleaned copy
output_file = 'subset_2000_cleaned.csv'
df_cleaned.to_csv(output_file, index=False)
print(f"\nCleaned copy saved to '{output_file}'")
print(f"Original file '{input_file}' was not modified.")