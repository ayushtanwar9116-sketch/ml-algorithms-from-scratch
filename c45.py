import numpy as np

# Entropy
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


# Split Info
def split_info(X_col):
    values, counts = np.unique(X_col, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


# Gain Ratio
def gain_ratio(X_col, y):
    ig = info_gain(X_col, y)
    si = split_info(X_col)

    if si == 0:
        return 0

    return ig / si


# Build tree
def build_tree_c45(X, y):
    if len(np.unique(y)) == 1:
        return y[0]

    if X.shape[1] == 0:
        return np.bincount(y).argmax()

    ratios = [gain_ratio(X[:, i], y) for i in range(X.shape[1])]
    best_feature = np.argmax(ratios)

    tree = {best_feature: {}}

    values = np.unique(X[:, best_feature])

    for v in values:
        sub_X = X[X[:, best_feature] == v]
        sub_y = y[X[:, best_feature] == v]

        sub_X = np.delete(sub_X, best_feature, axis=1)

        subtree = build_tree_c45(sub_X, sub_y)
        tree[best_feature][v] = subtree

    return tree


# Prediction
def predict_c45(tree, x):
    if not isinstance(tree, dict):
        return tree

    feature = list(tree.keys())[0]
    value = x[feature]

    if value in tree[feature]:
        return predict_c45(tree[feature][value], x)
    else:
        return 0