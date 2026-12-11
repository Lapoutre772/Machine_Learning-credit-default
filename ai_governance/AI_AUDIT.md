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

### Issue 2 – Misleading trapezoidal Precision-Recall AUC

**Identified error:**  
The initial AI-generated implementation did not distinguish the interpretation of trapezoidal PR-AUC from Average Precision.

**Root cause:**  
Trapezoidal integration uses linear interpolation between precision-recall points, which can produce misleading results for a constant classifier.

**Impact:**  
The constant classifier appears to perform well despite having no discriminative ability.

**Correction:**  
Average Precision is used as the primary Precision-Recall summary metric. Trapezoidal PR-AUC is reported separately.

**Verification on the actual UCI dataset:**
- Positive class prevalence: 0.2212
- ROC-AUC: 0.5000
- Average Precision: 0.2212
- Trapezoidal PR-AUC: 0.6106

These results confirm that trapezoidal PR-AUC can overstate the apparent performance of the constant classifier.

## M3 – Preprocessing and Local Reproducibility

**Student:** Noa 
**AI tool:** Gemini

### Issue 3 – Invalid Python interpreter and non-existent Spyder runtime path

**Identified error:**  
When guiding local verification of `src/preprocessing.py`, the AI first suggested running `python -m pip install -r requirements.txt` and then provided a hardcoded Spyder path (`$env:LOCALAPPDATA\spyder-6\envs\spyder-runtime\python.exe`) without verifying the local Python installations.

**Root cause:**  
The default `python` and `py` launchers pointed to Spyder's minimal base executable (`spyder-6\python.exe`), which contains neither `pip` nor `numpy`, and the assumed `spyder-runtime` subfolder did not exist in this local installation.

**Impact:**  
Running the suggested commands failed with `No module named pip`, `ModuleNotFoundError: No module named 'numpy'`, and PowerShell `ObjectNotFound` errors, blocking execution and testing of the preprocessing module.

**Correction:**  
All local `python.exe` binaries were enumerated via PowerShell (`Get-ChildItem`) to identify the actual scientific Python environment (`anaconda3\python.exe`), the missing `ucimlrepo` package was installed explicitly into it, and that interpreter was selected in VS Code.

**Verification:**  
Running `src.preprocessing` with the Anaconda interpreter executed cleanly, produced the stratified 70/30 split (`X_train=(21000, 23)`, `X_test=(9000, 23)`, default rate `0.2212` on both sets), and passed all anti-leakage assertions.
