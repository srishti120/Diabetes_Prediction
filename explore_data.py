import pandas as pd
import numpy as np

df=pd.read_csv("data/diabetes.csv")
# Display first 5 records
print("FIRST FIVE RECORDS:")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())


# Check zero values in each column
print("\nZERO VALUES IN EACH COLUMN:")
print((df == 0).sum())

print("\nTOTAL DATASET RECORDS:")
print(df.shape)

print("\nOUTCOME DISTRIBUTION:")
print(df["Outcome"].value_counts())

print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Investigate duplicate records

print("\nTOTAL RECORDS:", len(df))

print("UNIQUE RECORDS:", len(df.drop_duplicates()))

print("DUPLICATE RECORDS:", df.duplicated().sum())

print("\nUNIQUE VALUES PER COLUMN:")
print(df.nunique())

print("\nSAMPLE DUPLICATE RECORDS:")
print(df[df.duplicated(keep=False)].head(10))

# Check outcome distribution after removing duplicates
clean_df = df.drop_duplicates()

print("\nOUTCOME DISTRIBUTION AFTER DEDUPLICATION:")
print(clean_df["Outcome"].value_counts())