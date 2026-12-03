
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\heart.csv")

print("HEART DISEASE DATASET")
print("Total Records:", df.shape[0])
print("Total Features:", df.shape[1] - 1)
print("\nDataset:")
print(df.head())

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

metrics = ['euclidean', 'manhattan', 'minkowski']
results = {}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for i, metric in enumerate(metrics):

    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric=metric,
        p=2
    )

    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100

    results[metric] = accuracy

    cm = confusion_matrix(y_test, y_pred)

    print("\nDistance Metric:", metric)
    print("Accuracy:", round(accuracy, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['No Disease', 'Disease'],
        yticklabels=['No Disease', 'Disease'],
        ax=axes[i // 2, i % 2]
    )

    axes[i // 2, i % 2].set_title(metric.capitalize() + " Confusion Matrix")
    axes[i // 2, i % 2].set_xlabel("Predicted")
    axes[i // 2, i % 2].set_ylabel("Actual")

axes[1, 1].bar(results.keys(), results.values())

axes[1, 1].set_title("KNN Accuracy Comparison")
axes[1, 1].set_xlabel("Distance Metrics")
axes[1, 1].set_ylabel("Accuracy (%)")
axes[1, 1].set_ylim(0, 105)

for i, value in enumerate(results.values()):
    axes[1, 1].text(i, value + 1, f"{value:.2f}%", ha='center')

plt.tight_layout()
plt.show()

print("\nFINAL ACCURACY COMPARISON")

for metric, accuracy in results.items():
    print(metric, ":", round(accuracy, 2), "%")

print("\nBest Distance Metric:", max(results, key=results.get))
