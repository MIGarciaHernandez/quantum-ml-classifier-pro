import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms import VQC


RANDOM_STATE = 42
OUTPUT_JSON = Path("comparison_results.json")
OUTPUT_FIG = Path("feature_space.png")


def load_and_prepare_data():
    """Load and preprocess a binary classification dataset."""
    dataset = load_breast_cancer()
    X = dataset.data
    y = dataset.target
    target_names = dataset.target_names.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    minmax = MinMaxScaler(feature_range=(-1, 1))
    X_final = minmax.fit_transform(X_pca)

    X_train, X_test, y_train, y_test = train_test_split(
        X_final,
        y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    return X_train, X_test, y_train, y_test, target_names


def train_classical_model(X_train, y_train, X_test, y_test):
    """Train a classical SVM baseline."""
    model = SVC(kernel="rbf", gamma="scale", C=1.0, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "model": "Classical SVM",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "report": classification_report(y_test, predictions, output_dict=True),
    }


def train_quantum_model(X_train, y_train, X_test, y_test):
    """Train a variational quantum classifier."""
    num_features = X_train.shape[1]

    feature_map = ZZFeatureMap(feature_dimension=num_features, reps=2)
    ansatz = RealAmplitudes(num_qubits=num_features, reps=2)
    optimizer = COBYLA(maxiter=80)
    sampler = StatevectorSampler()

    model = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "model": "Quantum VQC",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "report": classification_report(y_test, predictions, output_dict=True),
    }


def save_plot(X_train, y_train, X_test, y_test):
    """Save a 2D view of the PCA-reduced feature space."""
    plt.figure(figsize=(8, 6))
    plt.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        alpha=0.7,
        marker="o",
        label="Train",
    )
    plt.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=y_test,
        alpha=0.9,
        marker="x",
        label="Test",
    )
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.title("Binary classification dataset in 2D feature space")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=200)
    plt.close()


def save_results(classical_results, quantum_results, n_train, n_test):
    payload = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "classical": classical_results,
        "quantum": quantum_results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def print_summary(title, results):
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Accuracy: {results['accuracy']:.4f}")
    report = results["report"]
    for label in ["0", "1", "macro avg", "weighted avg"]:
        if label in report:
            metrics = report[label]
            print(
                f"{label:12s} "
                f"precision={metrics['precision']:.3f} "
                f"recall={metrics['recall']:.3f} "
                f"f1={metrics['f1-score']:.3f}"
            )


def main():
    X_train, X_test, y_train, y_test, target_names = load_and_prepare_data()

    print("Dataset loaded successfully.")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Classes: {target_names}")

    classical_results = train_classical_model(X_train, y_train, X_test, y_test)
    quantum_results = train_quantum_model(X_train, y_train, X_test, y_test)

    print_summary("Classical baseline (SVM)", classical_results)
    print_summary("Quantum model (VQC)", quantum_results)

    save_plot(X_train, y_train, X_test, y_test)
    save_results(classical_results, quantum_results, len(X_train), len(X_test))

    print(f"\nSaved results to: {OUTPUT_JSON.resolve()}")
    print(f"Saved feature plot to: {OUTPUT_FIG.resolve()}")


if __name__ == "__main__":
    main()
