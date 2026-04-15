import numpy as np

# Entropy function
def entropy(y):
    values, counts = np.unique(y, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


# Information Gain
def info_gain(X_col, y):
    total_entropy = entropy(y)
    values, counts = np.unique(X_col, return_counts=True)

    weighted_entropy = 0
    for v, c in zip(values, counts):
        subset_y = y[X_col == v]
        weighted_entropy += (c / len(X_col)) * entropy(subset_y)

    return total_entropy - weighted_entropy


# Build tree
def build_tree(X, y):
    # अगर सारे labels same हैं
    if len(np.unique(y)) == 1:
        return y[0]

    # अगर data खत्म हो गया
    if X.shape[1] == 0:
        return np.bincount(y).argmax()

    # best feature select
    gains = [info_gain(X[:, i], y) for i in range(X.shape[1])]
    best_feature = np.argmax(gains)

    tree = {best_feature: {}}

    values = np.unique(X[:, best_feature])

    for v in values:
        sub_X = X[X[:, best_feature] == v]
        sub_y = y[X[:, best_feature] == v]

        # feature remove
        sub_X = np.delete(sub_X, best_feature, axis=1)

        subtree = build_tree(sub_X, sub_y)
        tree[best_feature][v] = subtree

    return tree


# Prediction
def predict(tree, x):
    if not isinstance(tree, dict):
        return tree

    feature = list(tree.keys())[0]
    value = x[feature]

    if value in tree[feature]:
        subtree = tree[feature][value]
        return predict(subtree, x)
    else:
        return 0