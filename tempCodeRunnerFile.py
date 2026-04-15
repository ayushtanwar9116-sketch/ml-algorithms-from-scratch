from random_forest import train_rf, predict_rf
from c45 import build_tree_c45, predict_c45
from naive_bayes import train_nb, predict_nb
from id3 import build_tree, predict
import pandas as pd

# Load dataset
df = pd.read_csv("dataset.csv")

print("Original Data:")
print(df.head())


# Drop useless columns
df = df.drop(["Name", "Ticket", "Cabin", "PassengerId"], axis=1)


# Fill missing values
df.fillna(df.mode().iloc[0], inplace=True)


# Convert categorical to numeric
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])


# Split data
X = df.drop("Survived", axis=1)
y = df["Survived"]


print("\nPreprocessing Done ✅")
print(X.head())
# Convert to numpy
X_np = X.values
y_np = y.values

# Train ID3
tree = build_tree(X_np, y_np)

print("\nDecision Tree Built ✅")
print(tree)
print("\nPredictions:")

for i in range(5):
    pred = predict(tree, X_np[i])
    actual = y_np[i]
    print("Predicted:", pred, "Actual:", actual)
    correct = 0

for i in range(len(X_np)):
    pred = predict(tree, X_np[i])
    if pred == y_np[i]:
        correct += 1

accuracy = correct / len(y_np)

print("\nAccuracy:", accuracy * 100, "%")
# ===== Naive Bayes =====

nb_model = train_nb(X_np, y_np)

print("\nNaive Bayes Trained ✅")

print("\nNB Predictions:")
for i in range(5):
    pred = predict_nb(nb_model, X_np[i])
    actual = y_np[i]
    print("Predicted:", pred, "Actual:", actual)

# Accuracy
correct = 0
for i in range(len(X_np)):
    pred = predict_nb(nb_model, X_np[i])
    if pred == y_np[i]:
        correct += 1

accuracy = correct / len(y_np)

print("\nNaive Bayes Accuracy:", accuracy * 100, "%")
# ===== C4.5 (Gain Ratio) =====

c45_tree = build_tree_c45(X_np, y_np)

print("\nC4.5 Tree Built ✅")

# Predictions
print("\nC4.5 Predictions:")
for i in range(5):
    pred = predict_c45(c45_tree, X_np[i])
    actual = y_np[i]
    print("Predicted:", pred, "Actual:", actual)

# Accuracy
correct = 0
for i in range(len(X_np)):
    pred = predict_c45(c45_tree, X_np[i])
    if pred == y_np[i]:
        correct += 1

accuracy = correct / len(y_np)

print("\nC4.5 Accuracy:", accuracy * 100, "%")
# ===== Random Forest =====

rf_trees = train_rf(X_np, y_np, n_trees=5)

print("\nRandom Forest Trained ✅")

# Predictions
print("\nRF Predictions:")
for i in range(5):
    pred = predict_rf(rf_trees, X_np[i])
    actual = y_np[i]
    print("Predicted:", pred, "Actual:", actual)

# Accuracy
correct = 0
for i in range(len(X_np)):
    pred = predict_rf(rf_trees, X_np[i])
    if pred == y_np[i]:
        correct += 1

accuracy = correct / len(y_np)

print("\nRandom Forest Accuracy:", accuracy * 100, "%")