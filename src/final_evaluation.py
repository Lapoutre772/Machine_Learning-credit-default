"""Final evaluation of the selected models on the held-out test set (block C).

Run from the repository root:  python -m src.final_evaluation

Each model is rebuilt with the hyperparameters selected by cross-validation on the
training set (src/baseline.py, src/optimization.py, src/run_ensembles.py,
src/neural_network.py), fitted once on the full training set, then evaluated once
on the 9,000 test clients. No choice is made from the test scores.

Outputs:
    report/test_evaluation_results.csv      metrics with 95% bootstrap intervals
    report/test_confusion_matrices.csv      TN, FP, FN, TP at threshold 0.5
    report/figures/test_*.png               ROC, precision-recall, metrics, confusion matrices
"""
import pandas as pd
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.baseline import build_models
from src.cleaning import clean, load_raw, validate
from src.ensembles import make_logistic
from src.evaluation import REPORT_DIR, evaluate_models, generate_all_figures
from src.preprocessing import build_preprocessor, split_data, verify_no_leakage


def build_selected_models():
    """Selected hyperparameters, copied from the cross-validation results."""
    models = {
        # M4: balanced L2 logistic regression (C=1.0, lbfgs, max_iter=3000).
        "Logistic Regression (Baseline)": build_models()["Balanced logistic L2"],
        # Lab 6: best of 36 combinations (entropy, depth 8, at least 100 clients per leaf).
        "Decision Tree (Tuned)": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                criterion="entropy", max_depth=8, min_samples_leaf=100, random_state=0)),
        ]),
    }
    # Block B: best of 24 combinations (no depth limit, 30 per leaf, 150 trees, 50% of the data).
    bagging = Pipeline([
        ("prep", build_preprocessor()),
        ("model", BaggingClassifier(
            estimator=DecisionTreeClassifier(
                class_weight="balanced", min_samples_leaf=30, max_depth=None, random_state=0),
            n_estimators=150, max_samples=0.5, random_state=0)),
    ])
    models["Bagging (Trees)"] = bagging
    models["Voting (Soft)"] = VotingClassifier(
        estimators=[("lr", make_logistic(build_preprocessor)), ("bagging", bagging)],
        voting="soft",
    )
    # Block D: fixed MLP (only if the module is present in the repository).
    try:
        from src.neural_network import build_mlp_pipeline
        models["MLP (Neural Net)"] = build_mlp_pipeline()
    except ImportError:
        print("src/neural_network.py not found: MLP skipped")
    return models


def main():
    df = clean(load_raw())
    validate(df)
    X_train, X_test, y_train, y_test = split_data(df)
    verify_no_leakage(X_train, X_test, y_train, y_test, build_preprocessor())

    models = build_selected_models()
    for name, model in models.items():
        print(f"Fitting on the training set: {name}")
        model.fit(X_train, y_train)

    results, predictions = evaluate_models(models, X_test, y_test, n_bootstrap=1000)
    generate_all_figures(predictions, y_test, results)

    rows = []
    for name, pred in predictions.items():
        tn, fp, fn, tp = confusion_matrix(y_test, pred["y_pred"]).ravel()
        rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    matrices = pd.DataFrame(rows).set_index("Model")
    matrices.to_csv(REPORT_DIR / "test_confusion_matrices.csv")

    pd.set_option("display.width", 200)
    print(results.drop(columns="Interpretability").round(3).to_string())
    print(matrices.to_string())


if __name__ == "__main__":
    main()
