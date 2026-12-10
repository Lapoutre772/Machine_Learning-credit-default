# Lab 6 – Hyperparameter Optimization

**Author: Malo**

## 1. Objective

The objective is to improve the baseline models developed in Lab 5 through systematic hyperparameter optimization and to investigate the bias-variance trade-off.

## 2. Methodology

GridSearchCV was applied to logistic regression and decision tree classifiers using stratified five-fold cross-validation.

ROC-AUC was selected as the optimization metric because accuracy alone is insufficient for this imbalanced classification problem.

All hyperparameter selection was performed exclusively on the 21,000 training observations. Preprocessing remained inside the Pipeline to prevent data leakage. The held-out test dataset was reserved for final evaluation.

## 3. Optimal Hyperparameters

| Parameter | Logistic Regression | Decision Tree |
|---|---|---|
| C | 10 | — |
| Regularization | L2 | — |
| Class weight | Balanced | — |
| Criterion | — | Entropy |
| Maximum depth | — | 8 |
| Minimum samples per leaf | — | 100 |

## 4. Cross-Validation Results

| Model | Mean ROC-AUC | Standard Deviation |
|---|---:|---:|
| Dummy classifier | 0.500000 | 0.000000 |
| Baseline logistic regression | 0.729664 | 0.015755 |
| Optimized logistic regression | 0.729673 | 0.015698 |
| Optimized decision tree | 0.766057 | 0.011970 |

Hyperparameter optimization produced a negligible improvement of 0.000009 in logistic regression ROC-AUC. This difference is substantially smaller than the observed cross-validation variability.

The optimized decision tree achieved a higher mean ROC-AUC, improving upon the original logistic regression by approximately 0.0364.

## 5. Bias-Variance Analysis

![Tree depth validation curve](lab6/tree_depth_curve.png)

| Maximum Depth | Training ROC-AUC | Validation ROC-AUC |
|---|---:|---:|
| 2 | 0.7037 | 0.7023 |
| 4 | 0.7568 | 0.7497 |
| 6 | 0.7786 | 0.7632 |
| 8 | 0.7943 | 0.7661 |
| 12 | 0.8106 | 0.7645 |
| Unlimited | 0.8149 | 0.7635 |

Shallow decision trees exhibit relatively high bias and underfitting.

Increasing tree depth improves both training and validation performance up to a depth of eight. Beyond this point, training performance continues to improve while validation performance slightly decreases.

The training-validation gap increases from 0.0014 at depth two to 0.0514 with unlimited depth, indicating increasing overfitting.

A maximum depth of eight achieves the highest mean validation ROC-AUC among the evaluated configurations. However, differences between neighboring depths remain small relative to cross-validation variability.

## 6. Limitations

Hyperparameter selection and performance comparison rely on the same cross-validation procedure. Consequently, the optimized scores may be optimistic estimates of generalization performance.

Cross-validation standard deviations describe variability across folds and are not confidence intervals.

Independent evaluation on the held-out test dataset is required to confirm model performance.

## 7. Conclusion

GridSearchCV demonstrates that increasing model complexity does not necessarily improve generalization.

Logistic regression remains a useful and interpretable baseline, while the optimized decision tree achieves the highest cross-validation ROC-AUC among the models evaluated in this module.

These models will subsequently be compared with ensemble methods and evaluated on the independent test dataset.
