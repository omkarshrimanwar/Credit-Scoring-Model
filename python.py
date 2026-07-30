import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# ==========================
# Load dataset or create one
# ==========================
try:
    df = pd.read_csv("credit_data.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("credit_data.csv not found. Creating sample dataset...")

    np.random.seed(42)
    rows = 500

    df = pd.DataFrame({
        "Income": np.random.randint(30000, 120000, rows),
        "Debt": np.random.randint(5000, 60000, rows),
        "Savings": np.random.randint(1000, 50000, rows),
        "LoanAmount": np.random.randint(10000, 80000, rows),
        "Gender": np.random.choice(["Male", "Female"], rows),
        "MaritalStatus": np.random.choice(["Single", "Married"], rows),
        "Target": np.random.randint(0, 2, rows)
    })

# ==========================
# Data Cleaning
# ==========================
df.fillna(df.median(numeric_only=True), inplace=True)

encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = encoder.fit_transform(df[col])

# ==========================
# Feature Engineering
# ==========================
df["DebtIncomeRatio"] = df["Debt"] / df["Income"]
df["SavingPercent"] = df["Savings"] / df["Income"]
df["FinancialBurden"] = df["Debt"] + df["LoanAmount"]

# ==========================
# Split Data
# ==========================
X = df.drop("Target", axis=1)
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Logistic Regression
# ==========================
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

# ==========================
# Random Forest
# ==========================
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred_rf))
print("\nClassification Report:\n")
print(classification_report(y_test, pred_rf))

# ==========================
# Confusion Matrix
# ==========================
cm = confusion_matrix(y_test, pred_rf)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# ==========================
# ROC AUC Score
# ==========================
prob = rf.predict_proba(X_test)[:, 1]
print("ROC AUC Score:", roc_auc_score(y_test, prob))

# ==========================
# Feature Importance
# ==========================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:\n")
print(importance.head(10))

plt.figure(figsize=(8,6))
importance.head(10).plot(
    x="Feature",
    y="Importance",
    kind="barh",
    legend=False
)

plt.title("Top 10 Feature Importance")
plt.tight_layout()
plt.show()