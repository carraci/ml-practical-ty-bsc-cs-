
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\heart.csv")

print("HEART DISEASE DATASET")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

df = df.replace(["?", "unknown"], np.nan)

target = "target"

if target not in df.columns:
    raise ValueError("Target column not found. Check dataset columns.")

df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

df[target] = (df[target] > 0).astype(int)

X = df.drop(target, axis=1)
y = df[target]

numeric_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(exclude=np.number).columns

for col in numeric_cols:
    X[col] = X[col].fillna(X[col].median())

for col in categorical_cols:
    X[col] = X[col].fillna(X[col].mode()[0])

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

gini_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

entropy_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    random_state=42
)

gini_model.fit(X_train, y_train)
entropy_model.fit(X_train, y_train)

gini_pred = gini_model.predict(X_test)
entropy_pred = entropy_model.predict(X_test)

gini_accuracy = accuracy_score(y_test, gini_pred)
entropy_accuracy = accuracy_score(y_test, entropy_pred)

print("\nGINI DECISION TREE RESULTS")
print("Accuracy:", gini_accuracy * 100, "%")
print(classification_report(y_test, gini_pred, zero_division=0))

print("\nENTROPY DECISION TREE RESULTS")
print("Accuracy:", entropy_accuracy * 100, "%")
print(classification_report(y_test, entropy_pred, zero_division=0))

comparison = pd.DataFrame({
    "Criterion": ["Gini", "Entropy"],
    "Accuracy": [gini_accuracy * 100, entropy_accuracy * 100]
})

print("\nGINI VS ENTROPY COMPARISON")
print(comparison)

plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, gini_pred),
    annot=True, fmt="d", cmap="Blues",
    xticklabels=["No Disease", "Heart Disease"],
    yticklabels=["No Disease", "Heart Disease"]
)
plt.title("Gini Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, entropy_pred),
    annot=True, fmt="d", cmap="Greens",
    xticklabels=["No Disease", "Heart Disease"],
    yticklabels=["No Disease", "Heart Disease"]
)
plt.title("Entropy Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(7, 5))
plt.bar(comparison["Criterion"], comparison["Accuracy"])
plt.title("Gini vs Entropy Accuracy Comparison")
plt.xlabel("Decision Tree Criterion")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.show()

plt.figure(figsize=(18, 9))
plot_tree(
    gini_model,
    feature_names=X.columns,
    class_names=["No Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree Using Gini")
plt.show()

plt.figure(figsize=(18, 9))
plot_tree(
    entropy_model,
    feature_names=X.columns,
    class_names=["No Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree Using Entropy")
plt.show()

print("\nPREDICTION COMPLETED SUCCESSFULLY")
