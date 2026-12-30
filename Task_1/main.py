import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/Telco-Customer-Churn.csv")
print("Dataset loaded successfull")

train_data, test_data = train_test_split(
    data,
    test_size=0.2,
    random_state=42,
    stratify=data["Churn"]
)

df = train_data.copy()
print("Training data shape:", df.shape)
print("Test data shape:", test_data.shape)

print("FIRST FIVE ROWS")
print(df.head())
print("\nDATASET SHAPE")
print(df.shape)
print("\nDATA TYPES")
print(df.dtypes)
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE ROWS")
print(df.duplicated().sum())
print("\nCHURN CLASS BALANCE")
print(df["Churn"].value_counts())
print("\nCHURN PERCENTAGES")
print(df["Churn"].value_counts(normalize=True) * 100)

df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
print("Missing values after cleaning:")
print(df.isnull().sum())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn", hue="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.show()


plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure", hue="Churn")
plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.show()


plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn")
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="InternetService", hue="Churn")
plt.title("Internet Service vs Customer Churn")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")
plt.show()


