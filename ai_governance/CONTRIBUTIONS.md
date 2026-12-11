# Project Contributions

## Team Members and Module Ownership

| Student | Module | Responsibilities |
|---|---|---|
| Maxence | M1 – Data Cleaning | Data loading, cleaning, recoding and integrity checks |
| Maxence | M2 – Exploratory Data Analysis | Target distribution, feature analysis, correlations and visualizations |
| Noah | M3 – Preprocessing | Stratified train/test split, preprocessing pipeline, cross-validation and leakage prevention |
| Malo | M4 – Baseline and Evaluation | DummyClassifier, logistic regression, performance metrics, confusion matrices and model comparison |

### Lab 6 – Optimization, Ensembles, Evaluation & Final Delivery

| Block / Deliverable | Owner | Scope |
| :--- | :--- | :--- |
| **Block A – Optimization (GridSearch)** | Malo | `GridSearchCV` on Logistic Regression and Decision Tree, bias/variance curve, CV scores CSV |
| **Block B – Ensemble Models** | Maxence | `BaggingClassifier` (trees), soft `VotingClassifier`, optional `StackingClassifier`, CV scores CSV |
| **Block C – Final Evaluation & Figures** | Noa | Single test-set evaluation (ROC-AUC, PR-AUC, Precision, Recall, F1), bootstrap 95% CIs, inference time, model size, interpretability table, 4 figures in `report/figures/` |
| **Block D – Out-of-Course Algorithm** | Malo |MLPClassifier with two hidden layers (32, 16), early stopping,
stratified five-fold CV, results CSV and scientific report.
CV ROC-AUC: 0.7788; Average Precision: 0.5421. |
| **Block E – Report & Presentation** | All | Report in English (Maxence: data/EDA/ensembles & assembly; Noa: preprocessing/final evaluation; Malo: baseline/optimization/MLP) + 6 slides in English (assembled by Noa) |
| **AI Governance & Reproducibility** | All | `CONTRIBUTIONS.md` & `AI_AUDIT.md` (Noa), `PROMPT_LOG.md` (Malo), `requirements.txt` & clean-clone zip check (Maxence) |

## Shared Responsibilities

| Deliverable | Coordinator |
|---|---|
| Requirements and reproducibility | Maxence |
| CONTRIBUTIONS.md | Noah |
| PROMPT_LOG.md | Malo |
| AI_AUDIT.md | Noah |
| Scientific report | All members |
| Final integration and testing | All members |

## AI-Assisted Development

Generative AI was used to support code development, debugging, methodological verification and documentation.

Each team member is responsible for reviewing, testing and understanding their assigned module.

All team members share responsibility for the scientific validity and reproducibility of the final project.

## Validation Status

The module ownership reflects the proposed team organization. Individual contributions and final integration must be validated by all team members before submission.
