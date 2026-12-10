"""M3 - Stratified train/test split, preprocessing pipeline, CV, and leakage checks.

Interface used by the other modules:
    split_data(df)       -> (X_train, X_test, y_train, y_test) stratified 70/30 split
    build_preprocessor() -> unfitted ColumnTransformer (StandardScaler + OneHotEncoder)
    build_cv()           -> StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    verify_no_leakage()  -> sanity and anti-leakage assertions
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.cleaning import CATEGORICAL_COLS, NUMERIC_COLS, TARGET, clean, load_raw, validate
RANDOM_STATE = 0
TEST_SIZE = 0.30
N_SPLITS = 5

def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified 70/30 train/test split before any fitting."""
    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numeric_cols: list[str] = NUMERIC_COLS,
    categorical_cols: list[str] = CATEGORICAL_COLS,
) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for safe use inside sklearn Pipelines.

    - Numeric features (20 cols): standardized to zero mean and unit variance.
    - Categorical features (SEX, EDUCATION, MARRIAGE): one-hot encoded.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(numeric_cols)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical_cols),
            ),
        ],
        remainder="drop",
    )


def build_cv(
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return the shared 5-fold stratified cross-validation splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def verify_no_leakage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
) -> None:
    """Run anti-leakage and integrity checks on the split and preprocessor."""
    # 1. Target must not leak into the feature matrices.
    assert TARGET not in X_train.columns and TARGET not in X_test.columns, (
        "Target column found in features"
    )

    # 2. Train and test must have zero overlapping row indices.
    assert set(X_train.index).isdisjoint(set(X_test.index)), (
        "Index overlap detected between train and test sets"
    )

    # 3. Split ratio (70/30) and stratification must be preserved.
    total = len(X_train) + len(X_test)
    assert abs(len(X_test) / total - TEST_SIZE) < 1e-6, "Unexpected train/test ratio"
    assert abs(y_train.mean() - y_test.mean()) < 0.001, (
        "Target prevalence differs between train and test sets"
    )

    # 4. Preprocessor returned by build_preprocessor() must be unfitted.
    assert not hasattr(preprocessor, "transformers_"), (
        "Preprocessor must be returned unfitted so it is fit inside each CV fold"
    )

    # 5. Fitting on a clone using X_train only must see strictly len(X_train) rows.
    fitted_prep = clone(preprocessor)
    X_train_t = fitted_prep.fit_transform(X_train)
    X_test_t = fitted_prep.transform(X_test)

    scaler = fitted_prep.named_transformers_["num"]
    assert scaler.n_samples_seen_ == len(X_train), (
        f"Scaler saw {scaler.n_samples_seen_} samples instead of {len(X_train)}"
    )

    # 6. Numeric features in X_train_t must be centered/scaled; no NaNs produced.
    n_num = len(NUMERIC_COLS)
    assert np.allclose(X_train_t[:, :n_num].mean(axis=0), 0.0, atol=1e-6), (
        "Standardized training numeric features do not have zero mean"
    )
    assert np.allclose(X_train_t[:, :n_num].std(axis=0), 1.0, atol=1e-6), (
        "Standardized training numeric features do not have unit variance"
    )
    assert not np.isnan(X_train_t).any() and not np.isnan(X_test_t).any(), (
        "NaN values introduced during preprocessing"
    )


if __name__ == "__main__":
    df_clean = clean(load_raw())
    validate(df_clean)

    X_train, X_test, y_train, y_test = split_data(df_clean)
    preprocessor = build_preprocessor()
    cv = build_cv()

    verify_no_leakage(X_train, X_test, y_train, y_test, preprocessor)

    # Quick summary to confirm everything works end-to-end.
    X_train_proc = clone(preprocessor).fit_transform(X_train)
    print(f"Split OK       : X_train={X_train.shape}, X_test={X_test.shape}")
    print(f"Target rate    : train={y_train.mean():.4f}, test={y_test.mean():.4f}")
    print(f"Preprocessed   : {X_train_proc.shape[1]} features (20 scaled + 9 one-hot)")
    print(f"CV splitter    : {cv}")
    print("All anti-leakage checks passed.")