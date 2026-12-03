# Validation of the delivered project

Tested in Python 3.11.18 on Linux, with requirements.txt versions installed.
`uv pip check`: all installed packages compatible.

- Both notebooks pass nbformat schema validation.
- Every code cell in both notebooks was executed in order through IPython, including %%writefile.
- A separate Jupyter kernel process could not start because the execution host restricts network-interface discovery. Cell execution was therefore verified in-process; VS Code/Windows itself was not exercised here.
- The training script completed and saved a pipeline; predictions and probabilities agree after joblib reload.
- Streamlit AppTest: all five pages load without exceptions.
- Default prediction, partially missing inputs, all-unknown rejection, empty EDA selection and categorical EDA chart passed.
- The all-unknown selection exposed a None-valued selectbox problem during development; an explicit Unknown option fixed it, and the complete checks passed again.
- Browser appearance and the user's actual GitHub/Streamlit deployment have not been tested or modified.

## Reproducible measured results
Five-fold training validation ROC-AUC (mean ± sample SD):
- Logistic regression: 0.906 ± 0.022.
- Random Forest: 0.898 ± 0.031.

Selected by mean validation ROC-AUC: logistic regression.
Held-out test: 61 records, 33 absent and 28 present.
- Accuracy: 0.8689.
- Disease precision: 0.8125.
- Disease recall: 0.9286.
- F1: 0.8667.
- ROC-AUC: 0.9578.
- Confusion matrix (actual rows, predicted columns; absent/present): [[27, 6], [2, 26]].

The modest CV difference is not evidence of statistically established superiority.
Results from this small test set are not clinical validation.
