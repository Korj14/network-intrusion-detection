import pandas as pd

# 1. Load the original dataset
# Replace 'your_dataset.csv' with your actual filename
input_file = 'Merged01.csv'
output_file = 'subset_2000.csv'

df = pd.read_csv(input_file)

# 2. Take only the first 2000 rows
# .head(n) returns the first n rows
df_subset = df.head(2000)

# 3. Save to a new CSV file
# index=False prevents pandas from adding a separate index column
df_subset.to_csv(output_file, index=False)
print(f"Successfully saved the first 2000 rows to {output_file}")

# 4. Load the new CSV into a dataframe
df_eda = pd.read_csv(output_file)

# 5. Perform EDA
print("\n--- 1. Shape of Data ---")
print(f"Rows: {df_eda.shape[0]}, Columns: {df_eda.shape[1]}")

print("\n--- 2. Data Types ---")
print(df_eda.dtypes)

print("\n--- 3. Statistical Summary ---")
# This gives count, mean, std, min, max, and quartiles for numeric columns
print(df_eda.describe())

# Check class distribution since you mentioned the last column is a label
print("\n--- 4. Label Distribution (Last Column) ---")
last_column = df_eda.columns[-1]
print(df_eda[last_column].value_counts())
