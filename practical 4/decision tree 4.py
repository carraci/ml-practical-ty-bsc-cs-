
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv(
    r"C:\Users\Adarsh\OneDrive\Music\module 1\winequality-red.csv",
    sep=None,
    engine='python'
)

df.columns = df.columns.str.strip()

print("WINE QUALITY DATASET")
print("Total Records:", df.shape[0])
print("Columns:", df.columns.tolist())
print(df.head())

X = df.drop('quality', axis=1)
y = df['quality']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nDECISION TREE RESULTS")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

tree = model.tree_

left = tree.children_left[0]
right = tree.children_right[0]

root_gain = tree.impurity[0] - (
    tree.weighted_n_node_samples[left] / tree.weighted_n_node_samples[0] * tree.impurity[left]
    + tree.weighted_n_node_samples[right] / tree.weighted_n_node_samples[0] * tree.impurity[right]
)

print("\nROOT INFORMATION GAIN")
print("Root Feature:", X.columns[tree.feature[0]])
print("Information Gain:", round(root_gain, 4))

plt.figure(figsize=(22, 12))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=[str(c) for c in model.classes_],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Using Entropy")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300)
plt.show()

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted Quality")
plt.ylabel("Actual Quality")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nBoth graphs generated successfully.")
