# Project Contributions

## Team Members and Module Ownership

| Student | Module | Responsibilities |
|---|---|---|
| Maxence | M1 – Data Cleaning | Data loading, cleaning, recoding and integrity checks |
| Maxence | M2 – Exploratory Data Analysis | Target distribution, feature analysis, correlations and visualizations |
| Noa | M3 – Preprocessing | Stratified train/test split, preprocessing pipeline, cross-validation and leakage prevention |
| Malo | M4 – Baseline and Evaluation | DummyClassifier, logistic regression, performance metrics, confusion matrices and model comparison |

### Lab 6 – Optimization, Ensembles, Evaluation & Final Delivery

| Block / Deliverable | Owner | Scope |
| :--- | :--- | :--- |
| **Block A – Optimization (GridSearch)** | Malo | `GridSearchCV` on Logistic Regression and Decision Tree, bias/variance curve, CV scores CSV |
| **Block B – Ensemble Models** | Maxence | `BaggingClassifier` (trees), soft `VotingClassifier`, optional `StackingClassifier`, CV scores CSV |
| **Block C – Final Evaluation & Figures** | Noa | Single test-set evaluation (ROC-AUC, PR-AUC, Precision, Recall, F1), bootstrap 95% CIs, inference time, model size, interpretability table, 4 figures in `report/figures/`; final run of the selected models with `src/final_evaluation.py` (Maxence, reusing Noa's `evaluation.py`) |
| **Block D – Out-of-Course Algorithm** | Malo | `MLPClassifier` with two hidden layers (32, 16), early stopping, stratified five-fold CV, results CSV and report section (CV ROC-AUC 0.7788, Average Precision 0.5421) |
| **Block E – Report & Presentation** | All | Report in English (Maxence: data/EDA/ensembles & assembly; Noa: preprocessing/final evaluation; Malo: baseline/optimization/MLP) + 6 slides in English (assembled by Noa) |
| **AI Governance & Reproducibility** | All | `CONTRIBUTIONS.md` & `AI_AUDIT.md` (Noa), `PROMPT_LOG.md` (Malo), `requirements.txt` & clean-clone zip check (Maxence) |

## Shared Responsibilities

| Deliverable | Coordinator |
|---|---|
| Requirements and reproducibility | Maxence |
| CONTRIBUTIONS.md | Noa |
| PROMPT_LOG.md | Malo |
| AI_AUDIT.md | Noa |
| Scientific report | All members |
| Final integration and testing | All members |

## AI-Assisted Development

Generative AI was used to support code development, debugging, methodological verification and documentation.

Each team member is responsible for reviewing, testing and understanding their assigned module.

All team members share responsibility for the scientific validity and reproducibility of the final project.

## Validation Status

Ownership reflects the work actually delivered. Each member reviewed the whole project and is able to explain every module.
