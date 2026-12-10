"""Block B - Bias/variance figure for the tuned bagging of decision trees.

Run from the repo root:  python -m src.figures_ensembles
Reads  report/tables/bagging_grid_results.csv  (written by src.run_ensembles)
Writes report/figures/bagging_bias_variance.png

Reading the figure: for each tree depth, the train score (dashed) is the score on the
folds the trees were fitted on, the CV score (solid) is the score on held-out folds.
A large gap = high variance (overfitting); both low = high bias (underfitting).
Only max_depth and min_samples_leaf vary; the other two parameters are fixed at the
values of the best grid combination, so each point is one real grid cell (no averaging).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window: the figure is saved to a file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
TABLE_PATH = REPO_DIR / "report" / "tables" / "bagging_grid_results.csv"
FIG_DIR = REPO_DIR / "report" / "figures"

P_DEPTH = "param_model__estimator__max_depth"
P_LEAF = "param_model__estimator__min_samples_leaf"
P_TREES = "param_model__n_estimators"
P_FRAC = "param_model__max_samples"


def depth_label(v) -> str:
    """max_depth=None is saved as the text 'None' or as NaN depending on the pandas version."""
    return "None" if pd.isna(v) or str(v) == "None" else str(int(float(v)))


def slice_at_best(grid: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep the rows that share the best combination's n_estimators and max_samples."""
    best = grid.sort_values("rank_test_score").iloc[0]
    fixed = {P_TREES: best[P_TREES], P_FRAC: best[P_FRAC]}
    sub = grid[(grid[P_TREES] == fixed[P_TREES]) & (grid[P_FRAC] == fixed[P_FRAC])].copy()
    sub["depth_label"] = sub[P_DEPTH].map(depth_label)
    return sub, fixed


def plot_bias_variance(grid: pd.DataFrame, out_path: Path) -> None:
    sub, fixed = slice_at_best(grid)
    order = sorted(sub["depth_label"].unique(),
                   key=lambda s: np.inf if s == "None" else float(s))
    leaves = sorted(sub[P_LEAF].unique(), key=float)

    fig, axes = plt.subplots(1, len(leaves), figsize=(4.2 * len(leaves), 3.8),
                             sharey=True, squeeze=False)
    for ax, leaf in zip(axes[0], leaves):
        part = sub[sub[P_LEAF] == leaf].set_index("depth_label").reindex(order)
        x = np.arange(len(order))
        ax.errorbar(x, part["mean_test_score"], yerr=part["std_test_score"],
                    marker="o", capsize=3, label="CV (held-out folds)")
        ax.plot(x, part["mean_train_score"], marker="s", linestyle="--",
                label="Train (fitted folds)")
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_xlabel("Tree max_depth")
        ax.set_title(f"min_samples_leaf = {int(float(leaf))}")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("ROC-AUC (5-fold stratified CV)")
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        f"Bagging of decision trees: train vs CV score "
        f"(n_estimators={int(float(fixed[P_TREES]))}, max_samples={float(fixed[P_FRAC])})",
        fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    grid = pd.read_csv(TABLE_PATH)
    out = FIG_DIR / "bagging_bias_variance.png"
    plot_bias_variance(grid, out)
    sub, _ = slice_at_best(grid)
    sub["gap_train_minus_cv"] = (sub["mean_train_score"] - sub["mean_test_score"]).round(4)
    print(sub[["depth_label", P_LEAF, "mean_train_score", "mean_test_score",
               "std_test_score", "gap_train_minus_cv"]]
          .sort_values([P_LEAF, "depth_label"]).round(4).to_string(index=False))
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
