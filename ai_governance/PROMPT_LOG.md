# AI Prompt Log

## M4 – Baseline and Model Evaluation

**Student:** Malo  
**AI tool:** ChatGPT

### Interaction 1 – Baseline development

**Initial prompt:**  
Generate the Machine Learning project, focusing on Module 4: baseline models and evaluation.

**Refined requirements:**
- Compare a constant-zero DummyClassifier with an L2-regularized logistic regression.
- Use balanced class weights to address class imbalance.
- Evaluate both models using stratified 5-fold cross-validation.
- Perform cross-validation exclusively on the training dataset.
- Report accuracy, precision, recall, F1-score, ROC-AUC and Average Precision.
- Prevent preprocessing leakage by using a scikit-learn Pipeline.

**AI contribution:**  
Generated the initial Python implementation and proposed evaluation metrics and integrity checks.

**Verification status:**  
The implementation was tested on synthetic data by the AI. Validation on the actual UCI dataset remains necessary.

### Interaction 2 – Integration with Module 3

**Context:**  
The existing preprocessing module developed by Noa was provided to the AI to adapt Module 4 to the shared project architecture.

**Interface constraints:**
- Reuse `split_data()`.
- Reuse `build_preprocessor()`.
- Reuse `build_cv()`.
- Reuse `verify_no_leakage()`.
- Keep the existing cleaning and preprocessing modules unchanged.
- Keep the test dataset separate from cross-validation.

**AI contribution:**  
Adapted the baseline implementation to the existing preprocessing interface.

**Verification status:**  
The adapted module was added to the `m4-baseline` GitHub branch. End-to-end execution with the real dataset is still pending.

## Interaction 3 – Lab 6: Hyperparameter Optimization

**Student:** Malo  
**AI tool:** ChatGPT

**Context:**  
The Lab 6 task allocation document and the existing project architecture were provided to ChatGPT to develop the optimization module.

**Technical requirements from the project specification:**
- Optimize logistic regression and decision tree hyperparameters using GridSearchCV.
- Use ROC-AUC as the optimization metric.
- Apply stratified five-fold cross-validation exclusively on the training dataset.
- Keep preprocessing inside the Pipeline.
- Compare optimized models with the original Lab 5 baselines.
- Generate a tree-depth validation curve to investigate the bias-variance trade-off.
- Preserve the held-out test dataset for final evaluation.

**AI contribution:**  
Generated the optimization module, proposed hyperparameter grids and developed the result-export functions.

**Verification:**  
The student successfully executed the module on the actual UCI dataset using PowerShell.

**Results:**
- Baseline logistic regression ROC-AUC: 0.729664.
- Optimized logistic regression ROC-AUC: 0.729673.
- Optimized decision tree ROC-AUC: 0.766057.

The improvement in logistic regression is negligible compared with cross-validation variability. The decision tree achieves a higher cross-validation score, which remains to be confirmed on the held-out test dataset.

### interaction 4 – Noa (M3 Preprocessing & Block C Evaluation)

- **Vague prompt:** "Write Python code to preprocess the credit card default dataset and evaluate several machine learning models."
- **Why it was insufficient:** No column schema, high risk of data leakage (fitting scaler before train/test split), default accuracy metric unsuitable for 22.12% class imbalance, and no uncertainty estimates.
- **Constrained prompt:** "Write `src/evaluation.py` in English for the UCI Credit Card Default dataset (30,000 rows, 20 numeric + 3 categorical features, binary target `default` with 22.12% positives). Take a dict `{name: fitted_pipeline}` already trained on the 70% stratified train split (`random_state=0`) and evaluate each model once on the untouched 30% test set. Compute ROC-AUC, PR-AUC, Precision, Recall, F1, 95% percentile bootstrap CIs (1,000 resamples), inference time (`time.perf_counter`), and serialized size (`pickle.dumps`). Save the summary CSV and 4 PNG figures in `report/figures/`. Plan B: if a bootstrap resample contains only one class, skip it rather than crashing `roc_auc_score`."
- **Outcome & verification:** Generated `src/evaluation.py`, validated locally on the baseline `LogisticRegression` pipeline (`ROC-AUC = 0.716 [0.703, 0.729]`, `PR-AUC = 0.502`), and verified that `X_test` is never used for fitting.


### Interaction – Neural network implementation

**Student:** Malo Grasmuck  
**AI tool:** ChatGPT  
**Date:** December 11, 2026

**Task:** Implement an MLP classifier using the existing preprocessing pipeline and stratified cross-validation protocol.

**AI contribution:** Generation of the initial Python implementation and assistance with interpreting the results and drafting the corresponding report section.

**Human verification:** Execution on the actual UCI dataset, verification of the generated CSV files and comparison with the other models.

**Verified results:**
- ROC-AUC: 0.778751 ± 0.008437
- Average Precision: 0.542084 ± 0.021618

**Limitations:** Early stopping monitors accuracy rather than ROC-AUC. Independent test-set performance and probability calibration have not been evaluated at this stage.

## Maxence – Block B (ensembles), final test-set evaluation and report

**Student:** Maxence Batongue  
**AI tool:** Claude (Anthropic)

### Interaction 5 – Final test-set evaluation (December 11, 2026)

**Prompt (translated from French, sent in chat):**  
"But Noa's part [the final test-set evaluation], I can do it now. What is left to do?"

**Context given to the AI:** read access to the group repository (src/, report/ tables), the cross-validation results of every block and the project brief. Constraints the code had to respect: the shared 70/30 split and preprocessing of `src/preprocessing.py`, hyperparameters taken from the cross-validation results only, the test set evaluated once, and the functions of `src/evaluation.py` reused.

**AI contribution:** `src/final_evaluation.py`, which rebuilds the five selected models, fits them on the training set and evaluates them once on the test set (bootstrap 95% CIs with 1,000 resamples, confusion matrices, inference time, model size, figures).

**Verification:**
- Every hyperparameter checked against the cross-validation outputs: tree with entropy, depth 8 and 100 clients per leaf (best of 36); bagging with no depth limit, 30 per leaf, 150 trees and 50% of the data (best of 24); baseline with C = 1.0 and balanced weights.
- Executed locally on the real UCI data: every confusion matrix sums to 9,000 clients with 1,991 defaulters (22.1%).
- Test ROC-AUC is 0.007 to 0.013 below the cross-validated value for every model and the ranking is unchanged, as expected after selection on the same folds; no sign of leakage.

**Results (test set):** bagging 0.777 [0.764, 0.789], MLP 0.766 [0.752, 0.778], voting 0.763 [0.751, 0.776], tuned tree 0.753 [0.740, 0.766], balanced baseline 0.717 [0.703, 0.730].

### Interaction 6 – Meaning of the repayment status PAY_0 (December 11, 2026)

**Prompt (translated from French):**  
"But at 0 it is the number of people who did not repay their credit at the end of the month; the bars for the following months measure what, concretely?"

**AI contribution:** explanation of the coding of `PAY_0` (-1 = paid duly, k >= 1 = k months of delay) and of the bars of the EDA figure (default rate of each group, with its size n).

**Verification:** my own reading of the value 0 was wrong. The UCI documentation only defines -1 and 1 to 9; the values -2 and 0 are not documented. The report therefore states that their usual reading ("no consumption", "revolving credit") is not verified, and `PAY_0` is kept as a numeric variable.

### Interaction 7 – Other AI use (declaration)

- **Claude (Anthropic):** drafting and formatting of the report (LaTeX and Word versions) from our results. Prompt that started the final update (translated): "Send me the report with the updates, but first let's do a git pull of the project so that you have all the information." Every number in the report was checked against the CSV files produced by our code (`report/m4`, `report/lab6`, `report/tables`, `report/mlp`, `report/test_evaluation_results.csv`).
- **Gamma:** layout of the presentation slides from our own content.
