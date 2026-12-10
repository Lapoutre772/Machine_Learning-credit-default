# AI Audit

## M4 – Baseline and Model Evaluation

**Student:** Malo  
**AI tool:** ChatGPT

### Issue 1 – Misalignment between features and target labels

**Identified error:**  
The initial AI-generated implementation did not verify that the feature matrix and the target vector had identical row indices.

**Root cause:**  
The code assumed that observations and target labels were correctly ordered.

**Impact:**  
Misaligned data could associate customers with incorrect default labels, leading to unreliable model training and invalid performance metrics.

**Correction:**  
An explicit validation check was added:

```python
if not X_train.index.equals(y_train.index):
    raise ValueError("Features and labels must have identical ordered indices")
```

**Verification:**  
The issue was reproduced on synthetic data by reversing the target vector. The corrected implementation rejects misaligned inputs. Independent student verification remains pending.

### Issue 2 – Misleading Precision-Recall AUC interpretation

**Identified error:**  
The initial AI-generated report did not explain the limitations of trapezoidal PR-AUC for a constant classifier.

**Root cause:**  
Trapezoidal integration and Average Precision use different calculation methods.

**Impact:**  
For a constant classifier with a positive class prevalence of 20%, trapezoidal PR-AUC can reach 0.60, despite the model having no discriminative

### Additional verification on the actual UCI dataset

The Lab 5 execution on the actual dataset confirmed the misleading trapezoidal PR-AUC interpretation for the constant classifier:

- ROC-AUC: 0.5000
- Average Precision: 0.2212
- Trapezoidal PR-AUC: 0.6106

These results confirm the importance of distinguishing Average Precision from trapezoidal PR-AUC when evaluating an imbalanced classification problem.
