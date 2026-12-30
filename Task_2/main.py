import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.metrics import f1_score

df = pd.read_csv("Telco-Customer-Churn.csv")
df.head()
df = df.drop("customerID", axis=1)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df.head()

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["New", "Medium", "Old", "Very Old"],
    include_lowest=True
)
df["SpendPerTenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)
df["ServiceCount"] = (
    (df["PhoneService"] == "Yes").astype(int) +
    (df["MultipleLines"] == "Yes").astype(int) +
    (df["OnlineSecurity"] == "Yes").astype(int) +
    (df["OnlineBackup"] == "Yes").astype(int) +
    (df["DeviceProtection"] == "Yes").astype(int) +
    (df["TechSupport"] == "Yes").astype(int) +
    (df["StreamingTV"] == "Yes").astype(int) +
    (df["StreamingMovies"] == "Yes").astype(int)
)

df["AverageMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
df["IsSenior"] = df["SeniorCitizen"].apply(lambda x: 1 if x == 1 else 0)
df.head()

X = df.drop("Churn", axis=1)
y = df["Churn"]

numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns

numerical_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(handle_unknown="ignore")
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_columns),
        ("cat", categorical_transformer, categorical_columns)
    ]
)

logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
logistic_scores = cross_validate(
    logistic_model,
    X,
    y,
    cv=cv,
    scoring=["roc_auc", "f1"]
)

random_forest_scores = cross_validate(
    random_forest_model,
    X,
    y,
    cv=cv,
    scoring=["roc_auc", "f1"]
)

results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],

    "CV ROC-AUC": [
        logistic_scores["test_roc_auc"].mean(),
        random_forest_scores["test_roc_auc"].mean()
    ],

    "CV F1": [
        logistic_scores["test_f1"].mean(),
        random_forest_scores["test_f1"].mean()
    ]
})
results = results.round(2)
print(results)