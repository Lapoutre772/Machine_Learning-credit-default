"""Block D - Neural network (Malo).

Run from the repository root: python -m src.neural_network
Public interface: fit_mlp_models(X_train, y_train) -> dict[str, Pipeline]
The held-out test set is not evaluated here.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.baseline import validate_inputs
from src.preprocessing import build_cv, build_preprocessor, split_data

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "report" / "mlp"
MODEL_NAME = "MLP Neural Net"


def build_mlp_pipeline():
    """Return a fresh pipeline with a fixed, compact neural network."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=0,
        )),
    ])


def fit_mlp_models(X_train, y_train, output_dir=OUTPUT_DIR, n_jobs=1):
    """Evaluate on shared training CV folds, then fit a pipeline for block C.

    The MLP's internal early stopping monitors validation accuracy (not AUC).
    Outer CV ROC-AUC and AP are calculated independently on held-out folds.
    No class or sample weighting and no probability calibration are used.
    """
    validate_inputs(X_train, y_train)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    estimator = build_mlp_pipeline()
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    results = cross_validate(
        estimator, X_train, y_train, cv=build_cv(), scoring=scoring,
        n_jobs=n_jobs, error_score="raise", return_estimator=True,
    )
    folds = pd.DataFrame({metric: results[f"test_{metric}"] for metric in scoring})
    folds.insert(0, "fold", range(1, len(folds) + 1))
    folds["n_iter"] = [p.named_steps["classifier"].n_iter_ for p in results["estimator"]]
    folds.to_csv(output_dir / "mlp_cv_folds.csv", index=False)
    summary = {"model": MODEL_NAME}
    for metric in scoring:
        summary[f"{metric}_mean"] = folds[metric].mean()
        summary[f"{metric}_std"] = folds[metric].std(ddof=0)
    table = pd.DataFrame([summary])
    table.to_csv(output_dir / "mlp_cv_summary.csv", index=False)
    print("\nTraining-only CV results (mean and population SD):")
    for metric in scoring:
        print(f"{metric:20s} {summary[metric + '_mean']:.6f} +/- {summary[metric + '_std']:.6f}")
    print("\nIterations per fold:", folds["n_iter"].tolist())
    # Fresh fit on training data only; test scoring is delegated to block C.
    estimator.fit(X_train, y_train)
    print("Final training iterations:", estimator.named_steps["classifier"].n_iter_)
    print(f"Outputs: {output_dir}")
    return {MODEL_NAME: estimator}


def main():
    from src.cleaning import clean, load_raw, validate

    df = clean(load_raw())
    validate(df)
    X_train, _, y_train, _ = split_data(df)
    fit_mlp_models(X_train, y_train)


if __name__ == "__main__":
    main()
