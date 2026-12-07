
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\Iris.csv")

df = df.drop(columns=['Id'], errors='ignore')
df = df.dropna()

X = df.drop(columns=['Species'])
y = LabelEncoder().fit_transform(df['Species'])

X = X.select_dtypes(include='number')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

k_values = range(1, 31)

train_accuracy = []
test_accuracy = []

for k in k_values:

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_accuracy.append(accuracy_score(y_train, train_pred))
    test_accuracy.append(accuracy_score(y_test, test_pred))

print("BIAS-VARIANCE TRADEOFF USING KNN")
print("--------------------------------")

print("\nK = 1 (High Variance)")
print("Training Accuracy:", round(train_accuracy[0], 4))
print("Testing Accuracy:", round(test_accuracy[0], 4))

print("\nK = 30 (High Bias)")
print("Training Accuracy:", round(train_accuracy[29], 4))
print("Testing Accuracy:", round(test_accuracy[29], 4))

best_k = np.argmax(test_accuracy) + 1

print("\nOPTIMAL K VALUE")
print("Best K:", best_k)
print("Training Accuracy:", round(train_accuracy[best_k-1], 4))
print("Testing Accuracy:", round(test_accuracy[best_k-1], 4))

plt.figure(figsize=(9, 5))

plt.plot(k_values, train_accuracy, marker='o', label='Training Accuracy')
plt.plot(k_values, test_accuracy, marker='s', label='Testing Accuracy')

plt.axvline(1, linestyle='--', label='High Variance K=1')
plt.axvline(30, linestyle='--', label='High Bias K=30')

plt.xlabel('K Neighbors')
plt.ylabel('Accuracy')
plt.title('Bias-Variance Tradeoff - Iris Dataset')
plt.xticks(range(1, 31))
plt.legend()
plt.grid()
plt.show()
