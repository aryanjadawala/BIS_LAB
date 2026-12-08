import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

# Predefined input
data = load_iris()
X, y = data.data, data.target

n_features = X.shape[1]
n_wolves = 10
iterations = 20

print("INPUT:")
print("Dataset: Iris Dataset")
print("Number of samples:", len(X))
print("Number of features:", n_features)
print("Features:", list(data.feature_names))
print("Number of classes:", len(data.target_names))
print("Classifier: SVM")
print("Number of wolves:", n_wolves)
print("Number of iterations:", iterations)
print("C range: 0.1 to 10")
print("Gamma range: 0.01 to 1")
print("Training percentage: 80%")
print("Testing percentage: 20%")

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(
    n_splits=3, shuffle=True, random_state=42
)

# Decode wolf position
def decode(wolf):
    features = wolf[:n_features] >= 0.5

    if not features.any():
        features[np.argmax(wolf[:n_features])] = True

    C = 0.1 + 9.9 * wolf[n_features]
    gamma = 0.01 + 0.99 * wolf[n_features + 1]

    return features, C, gamma

# Fitness function
def fitness(wolf):
    features, C, gamma = decode(wolf)

    model = make_pipeline(
        StandardScaler(), SVC(C=C, gamma=gamma)
    )

    accuracy = cross_val_score(
        model, X_train[:, features], y_train, cv=cv
    ).mean()

    return 0.99 * (1 - accuracy) + 0.01 * features.mean()

# Initialize wolf population
wolves = rng.random((n_wolves, n_features + 2))

best_wolf = None
best_score = float('inf')

# Grey Wolf Optimization
for t in range(iterations):

    scores = np.array([fitness(w) for w in wolves])
    order = np.argsort(scores)

    alpha, beta, delta = wolves[order[:3]].copy()

    if scores[order[0]] < best_score:
        best_score = scores[order[0]]
        best_wolf = alpha.copy()

    a = 2 * (1 - t / iterations)

    new_wolves = []

    for wolf in wolves:

        positions = []

        for leader in [alpha, beta, delta]:

            r1, r2 = rng.random((2, n_features + 2))

            A = 2 * a * r1 - a
            B = 2 * r2

            D = abs(B * leader - wolf)

            positions.append(leader - A * D)

        new_position = np.mean(positions, axis=0)

        new_wolves.append(
            np.clip(new_position, 0, 1)
        )

    wolves = np.array(new_wolves)
    wolves[0] = best_wolf.copy()

# Decode the best solution
features, C, gamma = decode(best_wolf)

# Train final optimized model
model = make_pipeline(
    StandardScaler(), SVC(C=C, gamma=gamma)
)

model.fit(X_train[:, features], y_train)

accuracy = model.score(X_test[:, features], y_test)

# Display results
print("\nOUTPUT:")
print("Selected features:")

for i in range(n_features):
    if features[i]:
        print(data.feature_names[i])

print("Feature selection mask:", features.astype(int))
print("Number of selected features:", sum(features))
print("Optimized C:", round(C, 4))
print("Optimized Gamma:", round(gamma, 4))
print("Best fitness value:", round(best_score, 4))
print("Model accuracy:", round(accuracy * 100, 2), "%")