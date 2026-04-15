import numpy as np
from collections import Counter
from id3 import build_tree, predict


# Bootstrap sampling
def bootstrap(X, y):
    n = len(X)
    indices = np.random.choice(n, n, replace=True)
    return X[indices], y[indices]


# Train Random Forest
def train_rf(X, y, n_trees=5):
    trees = []

    for _ in range(n_trees):
        X_sample, y_sample = bootstrap(X, y)
        tree = build_tree(X_sample, y_sample)
        trees.append(tree)

    return trees


# Prediction (majority voting)
def predict_rf(trees, x):
    preds = []

    for tree in trees:
        pred = predict(tree, x)
        preds.append(pred)

    return Counter(preds).most_common(1)[0][0]