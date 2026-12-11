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
