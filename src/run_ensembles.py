"""Run block B end to end: tune the bagging, build the voting model, save everything.

    python -m src.run_ensembles --quick       (about a minute, checks that it runs)
    python -m src.run_ensembles               (full grid, for the real results)
    python -m src.run_ensembles --stacking    (adds the optional stacking model)

The test set is never used here. It is only passed through the leakage checks.
"""
import argparse

import joblib

from src import cleaning, ensembles
from src.preprocessing import build_preprocessor, split_data, verify_no_leakage


def main(quick: bool = False, stacking: bool = False) -> None:
    # 1) Same cleaned data and same split as every other module.
    df = cleaning.clean(cleaning.load_raw())
    cleaning.validate(df)
    X_train, X_test, y_train, y_test = split_data(df)

    # 2) Anti-leakage checks written in preprocessing.py, run before any model is fitted.
    verify_no_leakage(X_train, X_test, y_train, y_test, build_preprocessor())
    print(f"Split OK: train={X_train.shape}, test={X_test.shape} (the test set stays untouched)")

    # 3) Tune the bagging, then build the voting (and stacking) models. Train data only.
    models, summary = ensembles.fit_all(
        build_preprocessor, X_train, y_train,
        grid=ensembles.QUICK_GRID if quick else None,
        include_stacking=stacking,
        save=not quick,  # a quick run must not overwrite the real result tables
    )

    # 4) Save the fitted models so the final evaluation does not have to refit them.
    if not quick:
        ensembles.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, ensembles.MODEL_PATH)
        print(f"Models saved to {ensembles.MODEL_PATH}")

    print(summary.drop(columns="best_params").round(4).to_string(index=False))
    print(summary[["model", "best_params"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny grid, no files written")
    parser.add_argument("--stacking", action="store_true", help="also build the stacking model")
    args = parser.parse_args()
    main(quick=args.quick, stacking=args.stacking)
