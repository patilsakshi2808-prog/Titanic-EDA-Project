
"""
Exploratory Data Analysis (EDA) on Titanic Dataset
Run: python main.py
"""

import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

print("\n1. First 5 Rows:")
print(df.head())

print("\n2. Dataset Information:")
df.info()

print("\n3. Statistical Summary:")
print(df.describe(include="all"))

print("\n4. Missing Values Before Cleaning:")
print(df.isnull().sum())

print("\n5. Duplicate Rows:")
print(df.duplicated().sum())

# Handle Missing Values
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])
df["deck"] = df["deck"].fillna("Unknown")

# Remove Duplicates
df = df.drop_duplicates()

print("\n6. Missing Values After Cleaning:")
print(df.isnull().sum())

print("\n7. Survival Count:")
print(df["survived"].value_counts())

print("\n8. Survival Rate by Gender:")
print(df.groupby("sex")["survived"].mean().round(3))

print("\n9. Survival Rate by Passenger Class:")
print(df.groupby("class")["survived"].mean().round(3))

print("\n10. Average Age by Passenger Class:")
print(df.groupby("class")["age"].mean().round(2))

# Save Cleaned Dataset
df.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned Dataset Saved Successfully!")

# Graph 1: Survival Count
df["survived"].value_counts().sort_index().plot(kind="bar")
plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("survival_count.png")
plt.close()

# Graph 2: Survival by Gender
df.groupby("sex")["survived"].mean().plot(kind="bar")
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.close()

# Graph 3: Survival by Passenger Class
df.groupby("class")["survived"].mean().plot(kind="bar")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.close()

print("\nPROJECT CONCLUSION")
print("1. Female passengers had a higher survival rate than males.")
print("2. First class passengers had the highest survival rate.")
print("3. Passenger class and gender were important factors.")
print("\nTitanic EDA Project Completed Successfully!")
