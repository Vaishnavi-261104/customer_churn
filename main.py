
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df = pd.read_csv("Dataset/customer_data.csv")

print("Dataset Loaded Successfully")
print(df.head())

# Remove customer ID
df = df.drop("customer_id", axis=1)

# Convert categorical columns into numbers

df["country"] = df["country"].map({
    "France": 0,
    "Germany": 1,
    "Spain": 2
})

df["gender"] = df["gender"].map({
    "Female": 0,
    "Male": 1
})

# Feature selection and target variable
x = df.drop("churn", axis=1)
y = df["churn"]

print("\nInput Features:")
print(x.head())

print("\nTarget Variable:")
print(y.head())

# Train-Test Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Model Training
classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

classifier.fit(x_train, y_train)

# Predicting Test Set Results
y_pred = classifier.predict(x_test)

# Evaluate Model
score = accuracy_score(y_test, y_pred)

print("\nAccuracy:", score * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Trained Model
joblib.dump(classifier, "churn_model.pkl")

print("\nModel saved successfully!")
