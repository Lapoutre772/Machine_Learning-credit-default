"""Bloc C - Final test-set evaluation, bootstrap CIs, efficiency metrics, and figures.

Interface used by the other modules:
    evaluate_models(models, X_test, y_test) -> DataFrame of test metrics + CIs + efficiency
    generate_all_figures(models, X_test, y_test, results_df) -> saves 4 PNGs in report/figures/
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

REPORT_DIR = Path(__file__).resolve().parent.parent / "report"
FIGURES_DIR = REPORT_DIR / "figures"


DEFAULT_INTERPRETABILITY = {
    "Logistic Regression (Baseline)": "High (linear coefficients)",
    "Logistic Regression (Tuned)": "High (linear coefficients)",
    "Decision Tree (Tuned)": "High (decision rules)",
    "Bagging (Trees)": "Low (ensemble of trees)",
    "Voting (Soft)": "Low (hybrid ensemble)",
    "Stacking": "Low (meta-ensemble)",
    "MLP (Neural Net)": "Low (black-box weights)",
}


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 0,
) -> tuple[float, float]:
    """Compute a percentile bootstrap confidence interval on the test set."""
    rng = np.random.default_rng(random_state)
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    n = len(y_true_arr)

    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true_arr[idx])) < 2:
            continue
        scores.append(metric_fn(y_true_arr[idx], y_score_arr[idx]))

    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(scores, [100 * alpha, 100 * (1.0 - alpha)])
    return float(low), float(high)


def measure_inference_time_ms(model, X_test: pd.DataFrame, n_runs: int = 5) -> float:
    """Measure average inference time (ms) of predict_proba on the full test set."""
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict_proba(X_test)
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.mean(times))


def measure_model_size_kb(model) -> float:
    """Estimate serialized model size in kilobytes using pickle."""
    return len(pickle.dumps(model)) / 1024.0


def evaluate_models(
    models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_bootstrap: int = 1000,
    interpretability: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Evaluate all fitted models once on the untouched test set."""
    interp_map = {**DEFAULT_INTERPRETABILITY, **(interpretability or {})}
    rows = []
    predictions: dict[str, dict[str, np.ndarray]] = {}

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        predictions[name] = {"y_proba": y_proba, "y_pred": y_pred}

        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        roc_low, roc_high = bootstrap_ci(y_test, y_proba, roc_auc_score, n_bootstrap=n_bootstrap)
        pr_low, pr_high = bootstrap_ci(y_test, y_proba, average_precision_score, n_bootstrap=n_bootstrap)

        rows.append(
            {
                "Model": name,
                "ROC-AUC": roc_auc,
                "ROC-AUC CI95 Low": roc_low,
                "ROC-AUC CI95 High": roc_high,
                "PR-AUC": pr_auc,
                "PR-AUC CI95 Low": pr_low,
                "PR-AUC CI95 High": pr_high,
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1": f1_score(y_test, y_pred, zero_division=0),
                "Inference (ms)": measure_inference_time_ms(model, X_test),
                "Size (KB)": measure_model_size_kb(model),
                "Interpretability": interp_map.get(name, "Medium"),
            }
        )

    results_df = pd.DataFrame(rows).set_index("Model")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORT_DIR / "test_evaluation_results.csv")
    return results_df, predictions


def plot_roc_curves(predictions: dict, y_test: pd.Series, out_path: Path) -> None:
    """Save overlaid ROC curves for all evaluated models."""
    plt.figure(figsize=(7, 5))
    for name, preds in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, preds["y_proba"])
        auc = roc_auc_score(y_test, preds["y_proba"])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random (AUC = 0.500)")
    plt.title("Test Set ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pr_curves(predictions: dict, y_test: pd.Series, out_path: Path) -> None:
    """Save overlaid Precision-Recall curves for all evaluated models."""
    plt.figure(figsize=(7, 5))
    baseline_rate = float(np.mean(y_test))
    for name, preds in predictions.items():
        precision, recall, _ = precision_recall_curve(y_test, preds["y_proba"])
        ap = average_precision_score(y_test, preds["y_proba"])
        plt.plot(recall, precision, label=f"{name} (AP = {ap:.3f})")

    plt.axhline(baseline_rate, linestyle="--", color="gray", label=f"No-skill ({baseline_rate:.3f})")
    plt.title("Test Set Precision-Recall Curves")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_metrics_bar(results_df: pd.DataFrame, out_path: Path) -> None:
    """Save a grouped bar chart comparing key classification metrics."""
    metrics = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
    ax = results_df[metrics].plot(kind="bar", figsize=(10, 5))
    ax.set_title("Model Comparison on Test Set")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrices(predictions: dict, y_test: pd.Series, out_path: Path) -> None:
    """Save confusion matrices for all models side by side."""
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 4))
    axes = np.atleast_1d(axes)

    for ax, (name, preds) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, preds["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(name)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def generate_all_figures(
    predictions: dict,
    y_test: pd.Series,
    results_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Generate and save all four required evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_roc_curves(predictions, y_test, figures_dir / "test_roc_curves.png")
    plot_pr_curves(predictions, y_test, figures_dir / "test_pr_curves.png")
    plot_metrics_bar(results_df, figures_dir / "test_metrics_bar.png")
    plot_confusion_matrices(predictions, y_test, figures_dir / "test_confusion_matrices.png")


if __name__ == "__main__":
    # Quick standalone test using a baseline Logistic Regression (before blocks A, B, D arrive).
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.cleaning import clean, load_raw, validate
    from src.preprocessing import build_preprocessor, split_data

    df_clean = clean(load_raw())
    validate(df_clean)
    X_train, X_test, y_train, y_test = split_data(df_clean)

    baseline = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    baseline.fit(X_train, y_train)

    models = {"Logistic Regression (Baseline)": baseline}
    results_df, preds = evaluate_models(models, X_test, y_test, n_bootstrap=500)
    generate_all_figures(preds, y_test, results_df)

    print(results_df.round(3).to_string())
    print(f"\nSaved table   -> {REPORT_DIR / 'test_evaluation_results.csv'}")
    print(f"Saved figures -> {FIGURES_DIR}")