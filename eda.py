import pandas as pd

# CSV file load
df = pd.read_csv("train_and_test2.csv")

# First 5 rows
print(df.head())

# Shape
print(df.shape)

# Columns
print(df.columns)

# Info
print(df.info())

# Statistics
print(df.describe())

# Missing values
print(df.isnull().sum())

# Duplicate values
print("Duplicate Rows:", df.duplicated().sum())

# Correlation
print(df.corr(numeric_only=True))

# Survival count
print(df["2urvived"].value_counts())

# Graph libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Survival count plot
sns.countplot(x="2urvived", data=df)
plt.show()

# Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.show()

# Fare distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=20, kde=True)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()