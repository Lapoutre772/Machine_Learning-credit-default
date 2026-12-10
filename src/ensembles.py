"""Block B - Ensemble models: bagging of decision trees, soft voting, optional stacking.

Every model is a full Pipeline (preprocessor + estimator), so scaling and one-hot
encoding are fitted inside each CV fold and never see the validation data.
Only X_train / y_train are used here. The test set is left to the final evaluation.

Usage (the preprocessor comes from the preprocessing module):
    models, summary = fit_all(build_preprocessor, X_train, y_train)
"""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import RANDOM_STATE, build_cv

SEED = RANDOM_STATE

# The shared 5-fold splitter from preprocessing.py: every model in the project is
# scored on exactly the same folds, so the CV scores can be compared fairly.
CV = build_cv()

REPO_DIR = Path(__file__).resolve().parent.parent
TABLE_DIR = REPO_DIR / "report" / "tables"
# Fitted models are saved here (gitignored: too big for Git, each machine rebuilds them).
MODEL_PATH = REPO_DIR / "models" / "ensembles.joblib"

# Grid for the bagging of trees. The `model__estimator__` prefix targets the base tree,
# `model__` targets the BaggingClassifier itself.
BAGGING_GRID = {
    "model__estimator__max_depth": [6, 10, None],
    "model__estimator__min_samples_leaf": [5, 30],
    "model__n_estimators": [50, 150],
    "model__max_samples": [0.5, 1.0],
}

# Tiny grid to check in about a minute that the whole pipeline runs. Not for results.
QUICK_GRID = {
    "model__estimator__max_depth": [6, None],
    "model__n_estimators": [20],
    "model__max_samples": [0.5],
}


def load_models(path=MODEL_PATH):
    """Load the fitted ensemble models saved by src/run_ensembles.py."""
    return joblib.load(path)


def make_logistic(build_preprocessor, C=1.0):
    """Logistic regression pipeline, used as a member of the voting and stacking models."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=1000)),
    ])


def make_bagging(build_preprocessor):
    """Bagging of decision trees. class_weight='balanced' handles the 22% default rate."""
    base_tree = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", BaggingClassifier(estimator=base_tree, random_state=SEED)),
    ])


def tune_bagging(build_preprocessor, X_train, y_train, grid=None, n_jobs=-1):
    """GridSearchCV on the bagging, scored by ROC-AUC on the 5 stratified folds.

    return_train_score=True keeps the train score of each combination, so we can show
    the gap between train and validation (the bias / variance trade-off) in the report.
    """
    search = GridSearchCV(
        make_bagging(build_preprocessor),
        param_grid=grid or BAGGING_GRID,
        scoring="roc_auc",
        cv=CV,
        refit=True,
        n_jobs=n_jobs,
        return_train_score=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


def cv_scores(model, X_train, y_train, n_jobs=-1):
    """ROC-AUC and PR-AUC of a model on the shared 5 folds (train data only)."""
    out = cross_validate(
        model, X_train, y_train, cv=CV, n_jobs=n_jobs,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
    )
    return {
        "roc_auc_mean": out["test_roc_auc"].mean(),
        "roc_auc_std": out["test_roc_auc"].std(),
        "pr_auc_mean": out["test_pr_auc"].mean(),
    }


def fit_all(build_preprocessor, X_train, y_train, grid=None, include_stacking=False,
            lr_pipeline=None, save=True):
    """Tune the bagging, build the voting (and stacking) models, fit everything on train.

    lr_pipeline: optional tuned logistic regression from block A. If it is None, a
    default logistic regression is used inside the voting and stacking models.

    Returns:
        models:  {name: Pipeline or ensemble fitted on X_train}
        summary: DataFrame with the CV scores of every model
    """
    rows = []

    # 1) Bagging of trees, tuned by grid search.
    t0 = time.time()
    search = tune_bagging(build_preprocessor, X_train, y_train, grid)
    best = search.best_index_
    rows.append({
        "model": "bagging_tree",
        "best_params": str(search.best_params_),
        "roc_auc_mean": search.cv_results_["mean_test_score"][best],
        "roc_auc_std": search.cv_results_["std_test_score"][best],
        "pr_auc_mean": float("nan"),  # not computed by the grid search
        "fit_seconds": round(time.time() - t0, 1),
    })
    models = {"bagging_tree": search.best_estimator_}

    # 2) Soft voting: average the probabilities of the logistic regression and the bagging.
    lr = lr_pipeline if lr_pipeline is not None else make_logistic(build_preprocessor)
    members = [("lr", clone(lr)), ("bagging", clone(search.best_estimator_))]
    voting = VotingClassifier(estimators=members, voting="soft")

    # 3) Optional stacking: a logistic regression learns how to combine the two models.
    to_build = {"voting_lr_bagging": voting}
    if include_stacking:
        to_build["stacking_lr_bagging"] = StackingClassifier(
            estimators=members,
            final_estimator=LogisticRegression(max_iter=1000),
            stack_method="predict_proba",
            cv=CV,
        )

    for name, model in to_build.items():
        t0 = time.time()
        scores = cv_scores(model, X_train, y_train)
        model.fit(X_train, y_train)
        models[name] = model
        rows.append({"model": name, "best_params": "", **scores,
                     "fit_seconds": round(time.time() - t0, 1)})

    summary = pd.DataFrame(rows)
    if save:
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        summary.to_csv(TABLE_DIR / "ensembles_cv.csv", index=False)
        grid_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        keep = [c for c in grid_results.columns
                if c.startswith("param_") or c in
                ("mean_train_score", "mean_test_score", "std_test_score", "rank_test_score")]
        grid_results[keep].to_csv(TABLE_DIR / "bagging_grid_results.csv", index=False)
    return models, summary
