# M4 – Baseline Models and Evaluation

**Author: Malo**

## Methodology

Two baseline classifiers were evaluated using stratified five-fold cross-validation on the training dataset of 21,000 observations.

The first classifier systematically predicts the absence of default. The second is an L2-regularized logistic regression with balanced class weights.

Preprocessing was integrated into a scikit-learn Pipeline to prevent data leakage during cross-validation. The held-out test dataset was not used for this evaluation.

## Results

| Metric | Dummy Classifier | Balanced Logistic Regression |
|---|---:|---:|
| Accuracy | 0.7788 | 0.6811 |
| ROC-AUC | 0.5000 | 0.7297 |
| Average Precision | 0.2212 | 0.5054 |
| Trapezoidal PR-AUC | 0.6106 | 0.5047 |
| Precision | 0.0000 | 0.3741 |
| Recall | 0.0000 | 0.6564 |
| F1-score | 0.0000 | 0.4766 |

## Interpretation

Although the dummy classifier achieves an accuracy of 77.88%, it fails to identify any defaulting customers. This demonstrates why accuracy alone is insufficient for evaluating an imbalanced classification problem.

The balanced logistic regression achieves a ROC-AUC of 0.7297 and an Average Precision of 0.5054, compared with a positive class prevalence of 0.2212.

The model correctly identifies 3,049 defaulting customers out of 4,645, corresponding to approximately 65.64% recall.

## Stability and Uncertainty

The cross-validation standard deviations are 0.0176 for ROC-AUC, 0.0251 for Average Precision and 0.0219 for recall.

These values describe performance variability across validation folds and should not be interpreted as confidence intervals.

## Methodological Limitations

The trapezoidal PR-AUC of the constant classifier is misleading because linear interpolation between precision-recall endpoints can inflate its apparent performance. Average Precision is therefore preferred for the comparison.

The logistic regression also generates 5,100 false positives and misses 1,596 actual defaults. Future work could investigate threshold selection and the economic costs of false-positive and false-negative predictions.

## Conclusion

The balanced logistic regression provides a substantially more informative baseline than the constant classifier for identifying credit default risk. However, further improvement and independent test-set evaluation are required before considering operational use.
