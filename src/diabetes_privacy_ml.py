"""
Privacy-Preserving Machine Learning for Diabetes Prediction
using Gaussian Noise Injection.

Reproduces the experiments reported in:
    Shorony, S. A., Islam, M. J., Rohan, M. S. H., & Rahman, S. (2026).
    Privacy-Preserving Machine Learning for Diabetes Prediction Using
    Gaussian Noise Injection. American International University - Bangladesh.

Models evaluated:
    - Logistic Regression
    - Decision Tree
    - Random Forest

Noise regime:
    Additive Gaussian noise N(0, sigma^2) injected into input features
    at multiple sigma levels (0.00, 0.05, 0.10, 0.15, 0.20) to emulate
    a differential-privacy-inspired perturbation.

Usage:
    python src/diabetes_privacy_ml.py --data data/Diabetes_type.csv \
        --target "Type-2 Diabetic" --outdir figures/
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20]


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset(path: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Available columns: {list(df.columns)}"
        )
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def prepare_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Split:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    train_df = X_train.copy()
    train_df["__target__"] = y_train.values
    train_df = train_df.dropna()

    test_df = X_test.copy()
    test_df["__target__"] = y_test.values
    test_df = test_df.dropna()

    return Split(
        X_train=train_df.drop(columns=["__target__"]),
        X_test=test_df.drop(columns=["__target__"]),
        y_train=train_df["__target__"],
        y_test=test_df["__target__"],
    )


def add_gaussian_noise(X: pd.DataFrame, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    if sigma <= 0:
        return X.copy()
    noise = rng.normal(loc=0.0, scale=sigma, size=X.shape)
    return X + noise


def build_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }


def evaluate(model, X_test, y_test) -> dict[str, float]:
    y_pred = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
    }


def run_noise_sweep(split: Split, noise_levels=NOISE_LEVELS) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for sigma in noise_levels:
        X_train_noisy = add_gaussian_noise(split.X_train, sigma, rng)
        X_test_noisy = add_gaussian_noise(split.X_test, sigma, rng)
        for name, model in build_models().items():
            model.fit(X_train_noisy, split.y_train)
            metrics = evaluate(model, X_test_noisy, split.y_test)
            rows.append({"Model": name, "Sigma": sigma, **metrics})
    return pd.DataFrame(rows)


def plot_sensitivity(results: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = ["Accuracy", "Precision", "Recall"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, metric in zip(axes, metrics):
        for model_name, grp in results.groupby("Model"):
            ax.plot(grp["Sigma"], grp[metric], marker="o", label=model_name)
        ax.set_title(f"{metric} vs. Noise Level")
        ax.set_xlabel("Gaussian Noise (sigma)")
        ax.set_ylabel(metric)
        ax.set_ylim(0.7, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Privacy-Utility Trade-Off under Gaussian Noise", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "noise_sensitivity.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(split: Split, outdir: Path, sigma: float = 0.1) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    X_train_noisy = add_gaussian_noise(split.X_train, sigma, rng)

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    rf.fit(X_train_noisy, split.y_train)

    order = np.argsort(rf.feature_importances_)
    features = split.X_train.columns[order]
    importances = rf.feature_importances_[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(features, importances, color="#4C72B0")
    ax.set_xlabel("Importance")
    ax.set_title(f"Random Forest Feature Importance (sigma={sigma})")
    fig.tight_layout()
    fig.savefig(outdir / "feature_importance.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="data/Diabetes_type.csv",
        help="Path to CSV dataset (default: data/Diabetes_type.csv)",
    )
    parser.add_argument(
        "--target", default="Type-2 Diabetic",
        help="Name of the target column (default: 'Type-2 Diabetic')",
    )
    parser.add_argument(
        "--outdir", default="figures",
        help="Directory to save plots (default: figures/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.data):
        raise SystemExit(
            f"Dataset not found at '{args.data}'. "
            "See data/README.md for instructions on obtaining the PIMA dataset."
        )

    X, y = load_dataset(args.data, args.target)
    split = prepare_split(X, y)

    results = run_noise_sweep(split)
    print("\n=== Privacy-Utility Sweep ===")
    print(results.to_string(index=False, float_format=lambda v: f"{v:0.3f}"))

    outdir = Path(args.outdir)
    plot_sensitivity(results, outdir)
    plot_feature_importance(split, outdir)
    results.to_csv(outdir / "results.csv", index=False)
    print(f"\nSaved results and plots to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
