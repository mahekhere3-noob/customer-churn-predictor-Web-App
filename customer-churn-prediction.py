import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("customer_churn.csv")

df = df.drop("customerID", axis=1)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Churn rate by contract type
churn_by_contract = df.groupby("Contract")["Churn"].mean().sort_values()

plt.figure(figsize=(6, 4))
churn_by_contract.plot(kind="bar", color="#c0392b")
plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.xlabel("Contract")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("churn_by_contract.png")

df = pd.get_dummies(df, drop_first=True)

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=3000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, prediction))
print(classification_report(y_test, prediction))
print(confusion_matrix(y_test, prediction))

customer = X_test.iloc[[0]]

result = model.predict(customer)

print("Prediction:", "Churn" if result[0] == 1 else "No Churn")
