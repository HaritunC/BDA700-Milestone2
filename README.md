# Cleveland Heart Disease Explorer
BDA700 — Health Analytics, Milestone 2 · Seneca Polytechnic

**Chris Haritun (111474235) · Lester Li (136759230)**

An educational Streamlit classifier using the original UCI Cleveland cohort.
Five pages: EDA; Preprocessing; Model & Evaluation; Live Prediction; Insights & Limitations.

## Start here
The package already includes a trained model and saved results. You can run the app immediately,
or work through the two notebooks to understand and regenerate it. Extract the WHOLE ZIP into
a separate folder before copying files into your existing Git repository. Keep your original
professor notebooks unchanged as references.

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
1. **Cleveland_Model_Development.ipynb** follows `BDA700_Week8_Streamlit1.ipynb`:
   load data → split → build pipeline → fit/evaluate → save using joblib.
   It extends the original with Cleveland code validation, fold-safe preprocessing,
   identical-fold model comparison and exported evaluation evidence.
2. **Cleveland_Streamlit_App.ipynb** follows `week 8 - streamlit2.ipynb`:
   explained `%%writefile` cells generate app/deployment files. The original EDA,
   preprocessing, evaluation and live prediction structure is retained, with an insights page.
   In-app training is replaced by the first template's cached saved-model loader.
3. `train_model.py` is the equivalent runnable training code for users who prefer scripts.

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

### Streamlit Community Cloud
Repository: HaritunC/BDA700-Milestone2; branch: main; entrypoint: classification_app.py.
Choose **Python 3.11 in Advanced settings before deployment**.
The app uses only requirements.txt; FastAPI and Uvicorn are unnecessary here.
The runtime pins retain the professor's pandas, matplotlib, seaborn, scikit-learn and
Streamlit versions; explicit NumPy, SciPy and joblib pins align serialization dependencies.
Python 3.11.18 was used to generate the delivered model. Use the pinned versions when
retraining and deploying; retrain after changing the machine-learning dependencies.
Copy model and results together after a training run; a SHA-256 check detects mismatched files.

Live URL: add your deployed URL here after deployment.

## Interpretation and limitations
Disease presence is the positive class. Predictions concern the dataset's recorded status,
not future risk. Probabilities are uncalibrated model estimates. The app is an educational
assignment, not a diagnostic service. The small historical cohort, limited test size,
imputation, clinical input requirements, correlated features and lack of external or
subgroup validation limit generalization. Test results are not clinical effectiveness evidence.
Numeric form bounds come from the observed cohort; they are not clinical normal ranges.
Unknown inputs are imputed; an all-unknown profile is rejected. No submitted inputs are saved.

## Source and license
Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.
Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
CC BY 4.0. See data/SOURCE.md for the original download URL and raw-file checksum.
Only processed.cleveland.data is used; other cohorts are excluded.
The app and notebooks are adaptations of the two instructor-provided templates, with
AI-assisted implementation. Review and explain the code before submission and follow
course rules regarding assistance and attribution.
