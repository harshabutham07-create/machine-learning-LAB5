import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score


# ---------------- Sorting ----------------

def heapify(a, n, i):
    largest = i
    left = 2 * i + 1
    right = 2 * i + 2

    if left < n and a[left] > a[largest]:
        largest = left
    if right < n and a[right] > a[largest]:
        largest = right

    if largest != i:
        a[i], a[largest] = a[largest], a[i]
        heapify(a, n, largest)


def heap_sort(a):
    a = list(a)
    n = len(a)

    for i in range(n // 2 - 1, -1, -1):
        heapify(a, n, i)

    for i in range(n - 1, 0, -1):
        a[0], a[i] = a[i], a[0]
        heapify(a, i, 0)

    return a


def bubble_sort(a):
    a = list(a)

    for i in range(len(a)):
        for j in range(len(a) - i - 1):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]

    return a


def insertion_sort(a):
    a = list(a)

    for i in range(1, len(a)):
        key = a[i]
        j = i - 1

        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            j -= 1

        a[j + 1] = key

    return a


def sort_values(a, method="heap"):
    if method == "bubble":
        return bubble_sort(a)
    if method == "insertion":
        return insertion_sort(a)
    return heap_sort(a)


# ---------------- Data preparation ----------------

def fill_missing(df):
    df = df.copy()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna("MISSING")
        else:
            df[col] = df[col].fillna(df[col].median())

    return df


def prepare_data(df, target):
    df = df.dropna(axis=1, how="all")
    df = df.dropna(subset=[target])

    # These columns are not useful as numerical features
    remove = ["Customer", "Date"]
    for col in df.columns:
        if str(col).startswith("Unnamed"):
            remove.append(col)

    df = df.drop(columns=[c for c in remove if c in df.columns])
    df = fill_missing(df)

    # Convert text columns into numbers
    for col in df.columns:
        if df[col].dtype == "object" and col != target:
            df[col] = pd.factorize(df[col])[0]

    X = df.drop(columns=[target])
    X = X.select_dtypes(include=np.number)

    y = df[target].values

    return X.values.astype(float), y


# ---------------- KNN ----------------

def distance(x1, x2, p=2):
    return np.sum(np.abs(x1 - x2) ** p) ** (1 / p)


def get_neighbors(X_train, y_train, point, k):
    data = []

    for i in range(len(X_train)):
        d = distance(X_train[i], point)
        data.append((d, y_train[i]))

    data = heap_sort(data)
    return data[:k]


class MyKNN:
    def __init__(self, k=3, weighted=False):
        self.k = k
        self.weighted = weighted

    def fit(self, X, y):
        self.X = X
        self.y = y
        self.k = min(self.k, len(X))

    def predict(self, X):
        result = []

        for point in X:
            neighbors = get_neighbors(self.X, self.y, point, self.k)

            if self.weighted:
                numerator = 0
                denominator = 0

                for d, y in neighbors:
                    w = 1 / (d + 1e-10)
                    numerator += w * y
                    denominator += w

                result.append(numerator / denominator)
            else:
                result.append(np.mean([y for d, y in neighbors]))

        return np.array(result)

    def score(self, X, y):
        return r2_score(y, self.predict(X))


# ---------------- Main program ----------------

file_name = "Lab3 Session Data.xlsx"
sheet_name = "IRCTC Stock Price"
target = "Price"

try:
    df = pd.read_excel(file_name, sheet_name=sheet_name)
except Exception as e:
    print("Error:", e)
    raise SystemExit

df.columns = df.columns.str.strip()

print("First 5 rows:")
print(df.head())

X, y = prepare_data(df, target)

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2 if len(X) > 10 else 0.25, random_state=42
)

k = min(2, len(X_train))

# Scikit-learn KNN
model = KNeighborsRegressor(n_neighbors=k)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nScikit-Learn KNN")
print("k =", k)
print("R2 Score =", model.score(X_test, y_test))
print("Predictions =", pred)

# Custom KNN
custom = MyKNN(k)
custom.fit(X_train, y_train)
custom_pred = custom.predict(X_test)

print("\nCustom KNN")
print("R2 Score =", custom.score(X_test, y_test))
print("Predictions =", custom_pred)

# Weighted KNN
weighted = MyKNN(k, weighted=True)
weighted.fit(X_train, y_train)
weighted_pred = weighted.predict(X_test)

print("\nWeighted KNN")
print("R2 Score =", weighted.score(X_test, y_test))
print("Predictions =", weighted_pred)

# Compare different k values
max_k = min(8, len(X_train))

custom_scores = []
sklearn_scores = []
weighted_scores = []

for k in range(1, max_k + 1):

    c = MyKNN(k)
    c.fit(X_train, y_train)
    custom_scores.append(c.score(X_test, y_test))

    s = KNeighborsRegressor(n_neighbors=k)
    s.fit(X_train, y_train)
    sklearn_scores.append(s.score(X_test, y_test))

    w = MyKNN(k, weighted=True)
    w.fit(X_train, y_train)
    weighted_scores.append(w.score(X_test, y_test))


print("\nComparison")
for i in range(max_k):
    print(
        "k =", i + 1,
        "Custom =", round(custom_scores[i], 4),
        "Sklearn =", round(sklearn_scores[i], 4),
        "Weighted =", round(weighted_scores[i], 4)
    )

# Plot
k_values = list(range(1, max_k + 1))

plt.plot(k_values, custom_scores, marker="o", label="Custom KNN")
plt.plot(k_values, sklearn_scores, marker="s", label="Sklearn KNN")
plt.plot(k_values, weighted_scores, marker="^", label="Weighted KNN")

plt.xlabel("k")
plt.ylabel("R2 Score")
plt.title("KNN Comparison")
plt.legend()
plt.grid()
plt.show()
