# Cleveland Heart Disease Explorer
BDA700 — Health Analytics, Milestone 2 · Seneca Polytechnic

**Chris Haritun (111474235) · Lester Li (136759230)**

An educational Streamlit classifier using the original UCI Cleveland cohort.
Five pages: EDA; Preprocessing; Model & Evaluation; Live Prediction; Insights & Limitations.

## Start here

### VS Code / Windows / Python 3.11
Open the extracted project folder in VS Code, then use PowerShell:
```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv311\Scripts\python.exe -m streamlit run classification_app.py
```
If an appropriate `.venv311` already exists, reuse it; do not create it again. Activation is optional.
Use http://localhost:8501 and Ctrl+C to stop. In each notebook choose the `.venv311` kernel.
`sys.executable` should end in `.venv311\Scripts\python.exe`.

## Notebook workflow and template origins
1. **Cleveland_Model_Development.ipynb**:
   load data → split → build pipeline → fit/evaluate → save using joblib.
   It extends the original with Cleveland code validation, fold-safe preprocessing,
   identical-fold model comparison and exported evaluation evidence.
2. **Cleveland_Streamlit_App.ipynb**:
   explained `%%writefile` cells generate app/deployment files. The original EDA,
   preprocessing, evaluation and live prediction structure is retained, with an insights page.
   In-app training is replaced by the first template's cached saved-model loader.


Run development sections in order. Restart the kernel after dependency changes.
The app notebook overwrites generated source files; edit its cells if it is your source of truth.
It does NOT train the model or overwrite evaluation evidence. Never edit only the generated
app and then run an older writefile cell: that would replace your changes.

## Model design
Original cohort: 303 rows, 13 predictors. Raw num=0 becomes target=0; num=1–4 becomes target=1.
Question marks become missing values. Numeric fields use median imputation; categorical
fields use most-frequent imputation and one-hot encoding of original UCI codes.
`ca` is a numeric count. Logistic regression scales numerical fields; Random Forest does not.
All fitted preprocessing happens inside CV folds and in the final training pipeline.

A fixed stratified 80/20 split (seed 42) yields 242 training and 61 test rows.
Two prespecified models are compared using the same five stratified training folds:
- Logistic regression: C=1, max_iter=2000.
- Random Forest: 300 trees, max_depth=5, min_samples_leaf=3, seed=42.

Selection uses mean validation ROC-AUC, with recall, precision, F1 and accuracy reported.
Fold standard deviations are descriptive, not confidence intervals. No test-driven model
or threshold tuning is performed. The selected model is trained on training rows only,
evaluated on the held-out test rows, and saved without refitting on the full cohort.
See results/evaluation.json and results/cv_comparison.csv for measured outcomes.

## Repository/deployment files
Keep these paths together at repository root:
- classification_app.py
- classification_model.joblib
- feature_schema.py
- requirements.txt
- README.md
- data/ (original source, attribution and derived cleveland.csv)
- results/ (CV tables, evaluation, defaults and feature weights)
- .streamlit/config.toml (theme; include this normally hidden folder)

The notebooks, train_model.py, requirements-dev.txt and VALIDATION.md document/reproduce the work.
Do not upload `.venv311`, caches or secrets. `.gitignore` handles them.

## Interpretation and limitations
Disease presence is the positive class. Predictions concern the dataset's recorded status,
not future risk. Probabilities are uncalibrated model estimates. The app is an educational
assignment, not a diagnostic service. The small historical cohort, limited test size,
imputation, clinical input requirements, correlated features and lack of external or
subgroup validation limit generalization. Test results are not clinical effectiveness evidence.
Numeric form bounds come from the observed cohort; they are not clinical normal ranges.
Unknown inputs are imputed; an all-unknown profile is rejected. No submitted inputs are saved.

### Explanation interpretation
The delivered logistic model uses independent/interventional Linear SHAP in log-odds.
Contributions sum to the model's decision score, not directly to a probability.
One-hot columns are summed into their original feature. Global averages use the held-out
records for descriptive explanation only; they do not select or tune the model.
Correlations are not modelled by this masker, so credit may differ with a conditional approach.
A missing measurement's contribution describes its imputed value, not an observed measurement.
Source: https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html
