"""M4 - Baseline models and cross-validation evaluation. Owner: Malo.

Run from the repository root: python -m src.baseline
All performance estimates use training-set validation folds, never the test set.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline

from src.cleaning import TARGET, clean, load_raw, validate
from src.preprocessing import build_cv, build_preprocessor, split_data

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "report" / "m4"


def build_models():
    """Return a constant reference and a balanced L2 logistic regression."""
    return {
        "Always no default": DummyClassifier(strategy="constant", constant=0),
        "Balanced logistic L2": Pipeline([
            ("preprocessor", build_preprocessor()),
            # L2 is the default regularization with the lbfgs solver.
            ("classifier", LogisticRegression(
                solver="lbfgs", C=1.0, class_weight="balanced", max_iter=3000,
            )),
        ]),
    }


def validate_inputs(X_train, y_train):
    """Reject misaligned rows, target leakage and invalid binary labels."""
    if not X_train.index.equals(y_train.index):
        raise ValueError("Features and labels must have identical ordered indices")
    if not X_train.index.is_unique or not X_train.columns.is_unique:
        raise ValueError("Row indices and feature names must be unique")
    if TARGET in X_train.columns or "ID" in X_train.columns:
        raise ValueError("Target or identifier column found in features")
    if y_train.isna().any() or set(y_train.unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1 without missing values")
    if y_train.value_counts().min() < 5:
        raise ValueError("At least five observations per class are needed")


def compute_metrics(y_true, probabilities, predictions):
    """Threshold-based metrics and probability-ranking metrics."""
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "pr_auc_trapezoid": auc(recall, precision),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
    }


def evaluate_baselines(X_train, y_train, output_dir=OUTPUT_DIR):
    """Compare models on identical five folds and save OOF diagnostics."""
    validate_inputs(X_train, y_train)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Noah's build_cv returns a splitter, not an iterable of splits.
    folds = list(build_cv().split(X_train, y_train))
    rows = []
    matrices = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for name, estimator in build_models().items():
        oof_prob = np.full(len(y_train), np.nan)
        oof_pred = np.full(len(y_train), -1, dtype=int)
        for fold, (tr, va) in enumerate(folds, start=1):
            if np.intersect1d(tr, va).size or not np.isnan(oof_prob[va]).all():
                raise ValueError("Overlapping training or validation indices")
            model = clone(estimator)
            # Pipeline fits its preprocessor only on the current training fold.
            model.fit(X_train.iloc[tr], y_train.iloc[tr])
            positive_col = list(model.classes_).index(1)
            prob = model.predict_proba(X_train.iloc[va])[:, positive_col]
            pred = (prob >= 0.5).astype(int)
            oof_prob[va], oof_pred[va] = prob, pred
            rows.append({"model": name, "fold": fold, **compute_metrics(
                y_train.iloc[va], prob, pred,
            )})

        if np.isnan(oof_prob).any() or (oof_pred < 0).any():
            raise ValueError("Missing out-of-fold predictions")
        # Every training observation is counted once, on its held-out fold.
        matrix = confusion_matrix(y_train, oof_pred, labels=[0, 1])
        matrices[name] = matrix
        slug = "dummy" if isinstance(estimator, DummyClassifier) else "logistic"
        pd.DataFrame(matrix, index=["actual_0", "actual_1"],
                     columns=["predicted_0", "predicted_1"]).to_csv(
            output_dir / f"confusion_{slug}.csv"
        )
        fpr, tpr, _ = roc_curve(y_train, oof_prob)
        precision, recall, _ = precision_recall_curve(y_train, oof_prob)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)

    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axes[1].axhline(y_train.mean(), ls="--", color="gray", label="Prevalence")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="OOF ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="OOF precision-recall")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "cv_curves.png", dpi=150)
    plt.close(fig)

    fold_scores = pd.DataFrame(rows)
    summary = fold_scores.drop(columns="fold").groupby("model", sort=False).agg(["mean", "std"])
    fold_scores.to_csv(output_dir / "cv_folds.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv")
    # AP and trapezoidal PR-AUC are not interchangeable. AP is preferred
    # for interpreting the constant baseline: its AP equals prevalence.
    return fold_scores, summary, matrices


def main():
    df_clean = clean(load_raw())
    validate(df_clean)
    X_train, _, y_train, _ = split_data(df_clean)
    _, summary, matrices = evaluate_baselines(X_train, y_train)
    print("\nCross-validation means (training set only):")
    print(summary.xs("mean", axis=1, level=1).round(4).to_string())
    print("\nCross-validation standard deviations:")
    print(summary.xs("std", axis=1, level=1).round(4).to_string())
    for name, matrix in matrices.items():
        print(f"\n{name}:\n{matrix}")
    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
