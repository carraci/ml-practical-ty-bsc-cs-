
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv(r"C:\Users\Adarsh\OneDrive\Music\module 1\train.csv")

print("HANDWRITTEN DIGIT DATASET")
print("Total Records:", df.shape[0])
print("Total Columns:", df.shape[1])

y = df['label']
X = df.drop('label', axis=1)

X = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric='euclidean'
)

knn.fit(X_train, y_train)

predictions = knn.predict(X_test[:3])

print("\nPREDICTION RESULTS")

for i in range(3):
    print("Test Image", i + 1)
    print("Actual Digit:", y_test.iloc[i])
    print("Predicted Digit:", predictions[i])
    print()

distances, indices = knn.kneighbors(X_test.iloc[:3])

fig, axes = plt.subplots(3, 6, figsize=(13, 7))

for i in range(3):

    test_image = X_test.iloc[i].values.reshape(28, 28)

    axes[i, 0].imshow(test_image, cmap='gray')
    axes[i, 0].set_title(
        "Test Image\nActual: " + str(y_test.iloc[i]) +
        "\nPredicted: " + str(predictions[i])
    )
    axes[i, 0].axis('off')

    for j in range(5):

        neighbor_index = indices[i][j]

        neighbor_image = X_train.iloc[neighbor_index].values.reshape(28, 28)

        axes[i, j + 1].imshow(neighbor_image, cmap='gray')
        axes[i, j + 1].set_title(
            "Neighbor " + str(j + 1) +
            "\nDigit: " + str(y_train.iloc[neighbor_index])
        )
        axes[i, j + 1].axis('off')

plt.suptitle("KNN Handwritten Digit Recognition - 5 Nearest Neighbors")
plt.tight_layout()
plt.show()

print("NEAREST NEIGHBOR DISTANCES")

for i in range(3):
    print("\nTest Image", i + 1)
    print(distances[i])

print("\nKNN MODEL TRAINED SUCCESSFULLY")
