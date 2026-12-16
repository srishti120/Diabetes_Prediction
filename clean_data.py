
import pandas as pd

# Load dataset
df = pd.read_csv("data/diabetes.csv")

# Remove exact duplicate rows
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

# Check missing/invalid zero values
columns_to_check = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nZero values before replacement:")
print((df[columns_to_check] == 0).sum())

# Replace invalid zero values with NaN
df[columns_to_check] = df[columns_to_check].replace(0, float("nan"))

print("\nMissing values after replacement:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/diabetes_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
