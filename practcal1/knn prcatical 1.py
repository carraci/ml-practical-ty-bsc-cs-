
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\Iris.csv")

X = df[['SepalLengthCm', 'SepalWidthCm',
        'PetalLengthCm', 'PetalWidthCm']].values

y = df['Species'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def knn_predict(X_train, y_train, test_sample, k):
    distances = []

    for i in range(len(X_train)):
        d = euclidean_distance(X_train[i], test_sample)
        distances.append((d, y_train[i]))

    distances.sort(key=lambda x: x[0])

    neighbors = distances[:k]

































































    

    species = [item[1] for item in neighbors]

    prediction = Counter(species).most_common(1)[0][0]

    return prediction, distances

print("KNN BOTANICAL SPECIES IDENTIFICATION")
print("------------------------------------")

print("Dataset Loaded Successfully")
print("Total Samples:", len(df))
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("\nMANUAL EUCLIDEAN DISTANCE CALCULATION")
print("------------------------------------")

for i in range(5):
    print("\nTest Sample:", i + 1)
    print("Actual Species:", y_test[i])

    prediction, distances = knn_predict(
        X_train, y_train, X_test[i], 5
    )

    for j in range(5):
        print("Neighbor", j + 1,
              "| Distance:", round(distances[j][0], 4),
              "| Species:", distances[j][1])

k_values = [3, 5, 7]
accuracies = []
all_predictions = {}

print("\nKNN CLASSIFICATION RESULTS")
print("---------------------------")

for k in k_values:

    predictions = []

    for sample in X_test:
        prediction, distances = knn_predict(
            X_train, y_train, sample, k
        )
        predictions.append(prediction)

    all_predictions[k] = predictions

    accuracy = accuracy_score(y_test, predictions)
    accuracies.append(accuracy * 100)

    print("\nK =", k)
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nFirst 5 Predictions:")

    for i in range(5):
        print("Sample", i + 1,
              "| Actual:", y_test[i],
              "| Predicted:", predictions[i])

best_index = np.argmax(accuracies)
best_k = k_values[best_index]
best_predictions = all_predictions[best_k]

print("\nBest K Value:", best_k)
print("Best Accuracy:", round(accuracies[best_index], 2), "%")

plt.figure(figsize=(8, 5))
plt.bar(k_values, accuracies, width=1.2)
plt.xlabel("K Values")
plt.ylabel("Accuracy (%)")
plt.title("KNN Accuracy Comparison")
plt.xticks(k_values)
plt.ylim(0, 105)
plt.grid(axis='y')
plt.show()

plt.figure(figsize=(10, 5))
sample_numbers = np.arange(1, len(y_test) + 1)

actual_codes = pd.Categorical(
    y_test, categories=np.unique(y)
).codes

predicted_codes = pd.Categorical(
    best_predictions, categories=np.unique(y)
).codes

plt.plot(sample_numbers, actual_codes, 'o-', label="Actual Species")
plt.plot(sample_numbers, predicted_codes, 'x--', label="Predicted Species")
plt.xlabel("Test Sample Number")
plt.ylabel("Species")
plt.title("Actual vs Predicted Iris Species")
plt.yticks(range(len(np.unique(y))), np.unique(y))
plt.legend()
plt.grid()
plt.show()

cm = confusion_matrix(y_test, best_predictions, labels=np.unique(y))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.unique(y)
)

display.plot(cmap="Blues", values_format="d")
plt.title("KNN Confusion Matrix")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

for species in np.unique(y):
    subset = df[df['Species'] == species]

    plt.scatter(
        subset['PetalLengthCm'],
        subset['PetalWidthCm'],
        label=species
    )

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.title("Iris Species Classification")
plt.legend()
plt.grid()
plt.show()

print("\nPROGRAM EXECUTED SUCCESSFULLY")
