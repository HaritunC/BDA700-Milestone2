# Version 2 validation

Python 3.11.18; pinned requirements installed, including SHAP 0.49.1.
Dependency check passed. This update does not retrain or replace the delivered model.

Checks completed:
- Notebook format validation and sequential execution of all code cells via IPython in a temporary copy.
- Generated source files match the app notebook's %%writefile content.
- All five Streamlit pages load in both Plain and Statistical language (AppTest).
- Blank and disabled numeric fields respond immediately to Unknown selection.
- Unchecking Unknown restores the previous value.
- Changing language preserves the live page, input values and prediction.
- Editing a measurement clears a stale prediction/explanation.
- Default and partially missing profiles produce predictions and SHAP explanations.
- An entirely missing profile is rejected.
- Grouped SHAP has 13 contributions, one per original feature.
- Base plus SHAP sum reconstructs the log-odds, and the sigmoid reconstructs all
  61 test probabilities within 1e-10 absolute tolerance.
- Confusion matrix display reverses both axes from absent/present to present/absent:
  [[26, 2], [6, 27]] = [[TP, FN], [FP, TN]]. Stored evaluation is unchanged.
- Original and updated classification_model.joblib files have identical SHA-256 hashes.

No browser screenshot or actual Windows/Streamlit Cloud deployment was tested here.
The UI checks used Streamlit's application test framework; notebook cells used IPython
in-process rather than a separately launched VS Code kernel.

Original metrics remain: validation ROC-AUC ~0.906 logistic regression vs ~0.898 Random Forest;
held-out accuracy 0.8689, precision 0.8125, recall 0.9286, F1 0.8667, ROC-AUC 0.9578.
