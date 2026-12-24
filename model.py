"""Train the student performance model and save it to model.pkl.

The training data is SYNTHETIC (generated below). To use real data, replace
make_data() with code that returns X (n x 5, in FEATURES order) and y (labels).

Run:  python model.py
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).with_name("model.pkl")
FEATURES = ["attendance", "internal_marks", "assignment_completion",
            "study_hours", "previous_marks"]


def make_data(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    # Most students: features correlated through a hidden "engagement" level.
    m = int(n * 0.75)
    base = rng.normal(64, 18, m)
    typical = np.column_stack([
        base + rng.normal(10, 10, m),
        base + rng.normal(0, 10, m),
        base + rng.normal(8, 14, m),
        base / 16 + rng.normal(0, 1.2, m),
        base + rng.normal(0, 10, m),
    ])
    # The rest: uniform, so unusual combinations are covered too.
    uniform = rng.uniform(0, 1, (n - m, 5)) * [100, 100, 100, 12, 100]
    X = np.clip(np.vstack([typical, uniform]), 0, [100, 100, 100, 16, 100])

    att, internal, assign, hours, prev = X.T
    score = (0.25 * att + 0.25 * internal + 0.15 * assign
             + 0.15 * np.minimum(hours / 6, 1) * 100 + 0.20 * prev)
    score += rng.normal(0, 3, n)
    y = np.where(score < 50, "Fail",
                 np.where(score < 68, "Needs Improvement", "Pass"))
    return X, y


def train():
    X, y = make_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=10, max_iter=2000))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    print(f"Test accuracy (on synthetic data): {accuracy:.3f}")
    print(classification_report(y_test, pred))

    # Typical (median) values of passing students, used to explain predictions.
    typical_pass = dict(zip(FEATURES, np.median(X_train[y_train == "Pass"], axis=0)))
    bundle = {
        "model": model,
        "typical_pass": {k: round(float(v), 1) for k, v in typical_pass.items()},
        "accuracy": float(accuracy),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved {MODEL_PATH.name}")
    return bundle


if __name__ == "__main__":
    train()