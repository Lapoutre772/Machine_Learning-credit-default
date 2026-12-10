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
The existing preprocessing module developed by Noah was provided to the AI to adapt Module 4 to the shared project architecture.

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
