import numpy as np

def train_nb(X, y):
    model = {}
    classes = np.unique(y)

    for c in classes:
        X_c = X[y == c]

        model[c] = {
            "prior": len(X_c) / len(X),
            "mean": X_c.mean(axis=0),
            "var": X_c.var(axis=0) + 1e-6
        }

    return model


def gaussian_prob(x, mean, var):
    return (1 / np.sqrt(2 * np.pi * var)) * np.exp(-(x - mean) ** 2 / (2 * var))


def predict_nb(model, x):
    probs = {}

    for c, params in model.items():
        prior = np.log(params["prior"])
        likelihood = np.sum(np.log(gaussian_prob(x, params["mean"], params["var"])))

        probs[c] = prior + likelihood

    return max(probs, key=probs.get)