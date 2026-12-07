
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\Titanic-Dataset.csv")

df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')

X = df.drop('Survived', axis=1)
y = df['Survived']

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object', 'category']).columns

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), numeric_features),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

depths = range(1, 21)
train_scores = []
test_scores = []
cv_scores = []

for depth in depths:
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])

    model.fit(X_train, y_train)

    train_scores.append(accuracy_score(y_train, model.predict(X_train)))
    test_scores.append(accuracy_score(y_test, model.predict(X_test)))

    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    cv_scores.append(scores.mean())

optimal_depth = list(depths)[np.argmax(cv_scores)]

print("OVERFITTING AND UNDERFITTING")
print("----------------------------")

print("\nUnderfitting (Depth 1)")
print("Training Accuracy:", round(train_scores[0], 4))
print("Testing Accuracy:", round(test_scores[0], 4))

print("\nOverfitting Demonstration (Depth 10)")
print("Training Accuracy:", round(train_scores[9], 4))
print("Testing Accuracy:", round(test_scores[9], 4))

print("\nOptimal Depth")
print("Best Depth:", optimal_depth)
print("Cross Validation Accuracy:", round(max(cv_scores), 4))
print("Training Accuracy:", round(train_scores[optimal_depth - 1], 4))
print("Testing Accuracy:", round(test_scores[optimal_depth - 1], 4))

plt.figure(figsize=(9, 5))
plt.plot(depths, train_scores, marker='o', label='Training Accuracy')
plt.plot(depths, test_scores, marker='s', label='Testing Accuracy')
plt.axvline(optimal_depth, linestyle='--', label='Optimal Depth')

plt.xlabel('Maximum Tree Depth')
plt.ylabel('Accuracy')
plt.title('Overfitting and Underfitting - Titanic Dataset')
plt.xticks(range(1, 21))
plt.legend()
plt.grid()
plt.show()
