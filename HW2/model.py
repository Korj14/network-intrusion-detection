import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the cleaned dataset
# Ensure you use the 'cleaned' version from the previous step
df = pd.read_csv('subset_2000_cleaned.csv')

# 2. Separate Features (X) and Target (y)
X = df.iloc[:, :-1]  # All columns except the last one
y = df.iloc[:, -1]  # Only the last column (the Label)

# 3. Data Preprocessing

# A. Encode the Labels (Strings -> Numbers)
# Models need numbers, not strings like "DDOS-ICMP_FLOOD"
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Print the mapping so we know which number corresponds to which attack
print("--- Label Mapping (First 5) ---")
for i, label in enumerate(le.classes_[:5]):
    print(f"{i}: {label}")
print("...\n")

# B. Split the Data
# 80% for Training, 20% for Testing
# We use stratify=None because some classes might have only 1 sample,
# preventing stratified splitting.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# C. Scale the Features
# Network data has varying scales (e.g., Duration vs Flag Counts).
# Scaling is crucial for Logistic Regression.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Define the Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# 5. Train and Evaluate
results = []

print(f"{'Model':<20} | {'Accuracy':<10}")
print("-" * 35)

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    results.append({'Model': name, 'Accuracy': acc})

    print(f"{name:<20} | {acc:.4f}")

# 6. Detailed Report for the Best Model (likely Random Forest)
best_model_name = max(results, key=lambda x: x['Accuracy'])['Model']
print(f"\n--- Detailed Report for Best Model: {best_model_name} ---")

# Retrieve the best model object
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_scaled)

# Print Classification Report (Precision, Recall, F1-Score)
# We use target_names to show the actual attack names instead of numbers
# Note: We filter unique labels present in y_test to avoid errors if some classes are missing in the test set
unique_labels = np.unique(np.concatenate((y_test, y_pred_best)))
print(classification_report(y_test, y_pred_best, labels=unique_labels, target_names=le.inverse_transform(unique_labels),
                            zero_division=0))