# Cleveland Heart Disease Explorer
BDA700 — Health Analytics, Milestone 2 · Seneca Polytechnic

**Chris Haritun (111474235) · Lester Li (136759230)**

An educational Streamlit classifier using the original UCI Cleveland cohort.
Six pages: EDA; Preprocessing; Model & Evaluation; Live Prediction; Fairness & bias; Insights & Limitations.

## Start here
The package already includes a trained model and saved results. You can run the app immediately,
or work through the two notebooks to understand and regenerate it. Extract the WHOLE ZIP into
a separate folder before copying files into your existing Git repository. Keep your original
professor notebooks unchanged as references. When updating your existing Milestone 2 repository,
copy ALL contents into Milestone 2; do not leave supporting files in a nested project folder.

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
- explanations.py
- Logo V2.png (sidebar image; preserve the exact filename)
- requirements.txt
- README.md
- data/ (original source, attribution and derived cleveland.csv)
- results/ (CV tables, evaluation, defaults and feature weights)
- .streamlit/config.toml (theme; include this normally hidden folder)

The two notebooks document and reproduce the work; requirements-dev.txt supplies the local notebook dependencies.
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

Live URL: https://bda700-chris-haritun-lester-li.streamlit.app/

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

## Version 2 — visual, language and SHAP update
- Dark theme with matching charcoal sidebar/notice and readable labels.
- Sidebar Plain language / Statistical language selector (plain is the default).
- EDA plots use 80% of content width; both outcomes are always included.
- Missing-value table sorted descending; concise model-parameter tables.
- Confusion matrix displays Present first on both axes: TP/FN then FP/TN.
- Global and live SHAP explanations, original-feature labels, and explanatory text.
- Unknown numeric inputs blank and disable immediately, then restore the last value.
- A changed profile clears the previous prediction to avoid stale explanations.

### Update your existing installation
Copy **all ZIP contents directly into Milestone 2**, replacing matching files.
Keep data/, results/ and .streamlit/ as folders. Leave .venv311 and .git untouched.
From your activated Python 3.11 PowerShell terminal:
```powershell
python -m pip install -r requirements-dev.txt
python -m streamlit run classification_app.py
```
SHAP is a new dependency. A trained model and SHAP evidence are already included; you do
not need to retrain to preview the update. Commit and merge to the branch your cloud app watches.

### New files
- explanations.py: shared SHAP creation, grouping, and mathematical checks.
- results/shap_background.npz: fitted training data in the model's transformed feature space.
- results/shap_values.csv: original-feature grouped contributions for test records.
- results/shap_global.csv: mean absolute grouped SHAP ranking across test records.
- results/shap_metadata.json: method, units, row counts and matching-model checksum.
All five are used by the app and must be uploaded.

### Explanation interpretation
The optional standard local score explanation uses independent/interventional Linear SHAP in log-odds.
The global summary and default local waterfall use original-feature probability SHAP.
Contributions sum to the model's decision score, not directly to a probability.
One-hot columns are summed into their original feature. Global averages use the held-out
records for descriptive explanation only; they do not select or tune the model.
Correlations are not modelled by this masker, so credit may differ with a conditional approach.
A missing measurement's contribution describes its imputed value, not an observed measurement.
Source: https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html


## Live prediction: two SHAP explanations

The live page offers standard and correlation-aware SHAP for the saved linear classifier.
Both use the same full training-only transformed background and explain log-odds.
Changing explanation methods never changes the class or probability. A waterfall shows
the baseline plus all 13 grouped contributions; additivity is checked on every explanation.
Correlation-aware SHAP uses `LinearExplainer` with `maskers.Impute`, 2,000 sampled
permutations and seed 42. Its Gaussian covariance approximation is imperfect for
one-hot and imputed features. It shares attribution among related inputs and is not
a causal or necessarily more accurate explanation. The global summary uses saved original-feature probability SHAP. Category-column sums are not a separately defined grouped SHAP game.
The correlation-aware option is limited to linear classifiers; a future model change
requires reconsidering the explainer. No model retraining is required for this update.


## Probability waterfall (default live explanation)

Three buttons update one waterfall: Prediction explained (%), Standard SHAP, and
Correlation-aware SHAP. The percentage view explains predict_proba directly with
PermutationExplainer, an identity link, all training records, and 32 paired
permutation cycles (seed 42). Original feature categories are masked together.
Fitted imputers supply missing values before masking; no new preprocessing is fit.
Contributions are approximate but their sum plus the baseline is checked against
the prediction. Baseline = mean training predicted probability, not the disease
prevalence or sigmoid of mean log-odds. Plot values are multiplied by 100 only after
probability SHAP is computed: endpoints are percentages, arrows are percentage
points. The log-odds methods retain their existing calculations. The probability
mode uses original-feature masking rather than aggregation of encoded columns,
so attribution differences reflect both output scale and the feature grouping.
Results are cached by model, method, and entered profile. First calculation can
take longer; switching methods never changes the predictive model or probability.
No dependencies, retraining, or regeneration of saved model/results are required.
After pushing the updated app and helper, reboot Streamlit Cloud once to reload
the imported helper. Re-running notebooks is optional; the generated app is included.


## Probability-based Insights summary

The Insights summary and its measurement interpretations use precomputed
probability SHAP for all held-out records, calculated with the same helper and
per-record seed as the default live waterfall. Save files:
- results/shap_probability_values.csv: raw probability-fraction contributions, row IDs, baselines, predictions
- results/shap_probability_global.csv: mean absolute probability-fraction contributions
- results/shap_probability_metadata.json: model/data/value hashes, units and method settings

The app multiplies contributions by 100 once, for percentage-point display.
The baseline is mean training predicted probability, not observed disease prevalence.
Section 8 of Cleveland_Model_Development.ipynb regenerates both standard log-odds
and probability evidence without retraining. Existing log-odds evidence is retained.
Uploaded update includes ready-to-use probability evidence for the current saved
model. Preserve the results/ folder when copying files into the repository.


## Fairness and bias

Page 05 uses the saved aggregate report in `results/fairness.json`. The deployed app needs no additional packages.
The representation view includes all 303 records and both partitions. Group performance and fairness measures use the 61 held-out records. Selection means predicting disease. The four-fifths comparison is exploratory.
The mitigation experiment uses only the 242 training records. It compares the baseline, two weighting strategies and a Fairlearn equal-opportunity constraint over ten repeats of five folds. The experiment leaves the deployed classifier unchanged.

To reproduce the audit locally, install the project requirements and Fairlearn 0.13.0, then run `python fairness_analysis.py` from the project root. Only use the trusted project model. The script overwrites the aggregate report. Review the written interpretations and counts in the Fairness section before publishing any new results, especially after changing the model or data.
