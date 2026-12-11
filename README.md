# Credit Card Default Prediction (UCI dataset id 350)

Group project, ESILV A4, Machine Learning 2026-2027 (Maxence Batongue, Malo Grasmuck, Noa Chabassier).
Goal: predict whether a credit card client defaults on the next monthly payment (30,000 clients, 22.12% defaults).

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

The data are downloaded from the UCI repository with `ucimlrepo` on the first run (internet needed) and cached in `data/`.
Versions are pinned in `requirements.txt` (scikit-learn 1.9.1). All random seeds are fixed (`random_state=0`).

## Run order (from the repository root)

```
python -m src.preprocessing      # stratified 70/30 split and leakage checks
python -m src.eda                # exploratory figures and tables
python -m src.baseline           # dummy classifier and balanced logistic baseline, 5-fold CV (report/m4)
python -m src.optimization       # grid search: logistic regression and decision tree (report/lab6)
python -m src.run_ensembles      # bagging and soft voting, about 4 minutes (report/tables)
python -m src.figures_ensembles  # bias-variance figure of the bagging
python -m src.neural_network     # MLP, 5-fold CV (report/mlp)
python -m src.final_evaluation   # single evaluation of the selected models on the test set
```

## Protocol

Stratified 70/30 split (21,000 train / 9,000 test). All model selection uses the same stratified 5-fold CV on the training set.
Preprocessing (scaling, one-hot encoding) lives inside scikit-learn pipelines and is refitted in every fold.
The test set is used once, by `src/final_evaluation.py`, with 95% bootstrap confidence intervals.

## Repository

```
src/            code (cleaning, preprocessing, eda, baseline, optimization, ensembles, neural_network, evaluation)
report/         report (Report_Group_XX.pdf), figures and result tables
ai_governance/  CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```
