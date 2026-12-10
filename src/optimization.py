"""Lab 6, block A - Hyperparameter optimization (Malo).

Run from the repository root: python -m src.optimization
Public interface: fit_optimized_models(X_train, y_train) -> dict[str, Pipeline]
All model selection is performed on training folds only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from packaging.version import Version
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.baseline import build_models, validate_inputs
from src.preprocessing import build_cv, build_preprocessor, split_data

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "report" / "lab6"


def build_searches(cv, n_jobs=2):
    """Use the same folds and ROC-AUC criterion for both searches."""
    # liblinear supports both L1 and L2 for binary classification.
    # sklearn >= 1.8 expresses these penalties via l1_ratio.
    new_api = Version(sklearn.__version__) >= Version("1.8")
    logistic_grid = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
        ("classifier__l1_ratio" if new_api else "classifier__penalty"):
            ([0.0, 1.0] if new_api else ["l2", "l1"]),
    }
    tree_grid = {
        "classifier__max_depth": [2, 4, 6, 8, 12, None],
        "classifier__min_samples_leaf": [1, 20, 100],
        "classifier__criterion": ["gini", "entropy"],
    }
    specs = {
        "Optimized logistic": (LogisticRegression(
            solver="liblinear", max_iter=3000, random_state=0), logistic_grid),
        "Optimized decision tree": (DecisionTreeClassifier(random_state=0), tree_grid),
    }
    return {
        name: GridSearchCV(
            estimator=Pipeline([
                ("preprocessor", build_preprocessor()), ("classifier", estimator)
            ]),
            param_grid=grid, scoring="roc_auc", cv=cv, n_jobs=n_jobs,
            refit=True, return_train_score=True, error_score="raise",
        )
        for name, (estimator, grid) in specs.items()
    }


def _tree_depth_curve(search, output_dir):
    """Plot train and validation scores at fixed selected leaf size/criterion."""
    results = pd.DataFrame(search.cv_results_)
    best = search.best_params_
    mask = (
        (results["param_classifier__min_samples_leaf"] == best["classifier__min_samples_leaf"])
        & (results["param_classifier__criterion"] == best["classifier__criterion"])
    )
    subset = results.loc[mask].copy()
    subset["depth"] = subset["param_classifier__max_depth"].map(
        lambda x: "Unlimited" if pd.isna(x) else str(int(x))
    )
    order = ["2", "4", "6", "8", "12", "Unlimited"]
    subset = subset.set_index("depth").reindex(order)
    cols = ["mean_train_score", "std_train_score", "mean_test_score", "std_test_score"]
    subset[cols].to_csv(output_dir / "tree_depth_scores.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(order, subset["mean_train_score"], "o-", label="Training ROC-AUC")
    ax.errorbar(order, subset["mean_test_score"], yerr=subset["std_test_score"],
                fmt="s-", capsize=3, label="CV ROC-AUC (±1 fold SD)")
    ax.set(xlabel="Maximum tree depth", ylabel="ROC-AUC",
           title="Decision tree complexity: train vs validation")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "tree_depth_curve.png", dpi=160)
    plt.close(fig)


def fit_optimized_models(X_train, y_train, output_dir=OUTPUT_DIR, n_jobs=2):
    """Fit selected pipelines on all train rows and export CV results.

    Returns a dictionary of the two optimized, fitted pipelines for block C.
    Does not accept or evaluate X_test or y_test.
    """
    validate_inputs(X_train, y_train)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv = list(build_cv().split(X_train, y_train))
    rows = []
    # Recompute the Lab 5 baselines using the same splits and population SD
    # convention as GridSearchCV, for a like-for-like comparison.
    for name, estimator in build_models().items():
        scores = cross_validate(estimator, X_train, y_train, scoring="roc_auc",
                                cv=cv, n_jobs=n_jobs, error_score="raise")["test_score"]
        rows.append(dict(model=name, best_params="{}", roc_auc_mean=scores.mean(),
                         roc_auc_std=scores.std(ddof=0)))

    fitted = {}
    for name, search in build_searches(cv, n_jobs=n_jobs).items():
        print(f"Fitting {name} ...", flush=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        params = dict(search.best_params_)
        if "classifier__l1_ratio" in params:
            params["penalty_equivalent"] = "L1" if params["classifier__l1_ratio"] == 1 else "L2"
        rows.append(dict(model=name, best_params=json.dumps(params, sort_keys=True),
                         roc_auc_mean=search.best_score_,
                         roc_auc_std=search.cv_results_["std_test_score"][search.best_index_]))
        slug = "logistic" if name == "Optimized logistic" else "tree"
        pd.DataFrame(search.cv_results_).to_csv(output_dir / f"grid_{slug}.csv", index=False)
        if slug == "tree":
            _tree_depth_curve(search, output_dir)

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "optimization_summary.csv", index=False)
    print("\nTraining-only CV results (mean and population SD):")
    print(summary.to_string(index=False))
    print(f"\nOutputs: {output_dir}")
    return fitted


def main():
    from src.cleaning import clean, load_raw, validate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--save-models", type=Path, default=None,
                        help="Optional local joblib file for sharing fitted pipelines with block C")
    args = parser.parse_args()
    df_clean = clean(load_raw())
    validate(df_clean)
    X_train, _, y_train, _ = split_data(df_clean)
    fitted = fit_optimized_models(X_train, y_train, n_jobs=args.jobs)
    if args.save_models is not None:
        import joblib
        args.save_models.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, args.save_models)
        print(f"Saved fitted models to {args.save_models}")


if __name__ == "__main__":
    main()
