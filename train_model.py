"""Reproducible equivalent of the development notebook. Run from project root."""

# 1. Imports and project settings
from pathlib import Path
import json, sys, hashlib
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from feature_schema import FEATURES, NUMERIC, CATEGORICAL, OPTIONS
ROOT = Path.cwd()
assert (ROOT / 'data/processed.cleveland.data').exists(), 'Open the project folder first.'
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
(ROOT / 'results').mkdir(exist_ok=True)
print('Python:', sys.version.split()[0], '| scikit-learn:', sklearn.__version__)
print('Output folder:', ROOT)

# 2. Load and validate the original Cleveland cohort
raw_path = ROOT / 'data/processed.cleveland.data'
df = pd.read_csv(raw_path, names=FEATURES + ['num'], na_values='?')
assert df.shape == (303, 14)
assert set(df['num'].unique()) == {0, 1, 2, 3, 4}
for feature, mapping in OPTIONS.items():
    assert set(df[feature].dropna().unique()).issubset(mapping)
df['target'] = (df['num'] > 0).astype(int)
print('Rows and columns:', df.shape)
print('Target counts (0 absent, 1 present):', df['target'].value_counts().to_dict())
print('Missing values:', df[FEATURES].isna().sum().loc[lambda x: x > 0].to_dict())

# 3. Reserve the test set, then explore training data
X = df[FEATURES]
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
print('Training:', X_train.shape, '| Test:', X_test.shape)
print(X_train.describe().round(2).to_string())
# Numeric-only descriptive correlations; association is not causation.
print(X_train[NUMERIC].corr().round(2).to_string())

# 4. Build leakage-safe preprocessing pipelines
def make_preprocessor(scale_numeric):
    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        numeric_steps.append(('scaler', StandardScaler()))
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(
            categories=[list(OPTIONS[f]) for f in CATEGORICAL],
            handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('numeric', Pipeline(numeric_steps), NUMERIC),
        ('categorical', categorical, CATEGORICAL),
    ])

# Two prespecified candidates, not a test-set-driven hyperparameter search.
candidates = {
    'Logistic regression': Pipeline([
        ('preprocess', make_preprocessor(True)),
        ('classifier', LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
    ]),
    'Random Forest': Pipeline([
        ('preprocess', make_preprocessor(False)),
        ('classifier', RandomForestClassifier(n_estimators=300, max_depth=5,
                     min_samples_leaf=3, random_state=SEED, n_jobs=1)),
    ]),
}

# 5. Compare candidates on identical validation folds
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
folds = list(cv.split(X_train, y_train))
scoring = {'roc_auc':'roc_auc', 'recall':'recall', 'precision':'precision',
           'f1':'f1', 'accuracy':'accuracy'}
rows, fold_rows = [], []
for name, candidate in candidates.items():
    scores = cross_validate(candidate, X_train, y_train, cv=folds,
                            scoring=scoring, error_score='raise', n_jobs=1)
    row = {'model':name}
    for metric in scoring:
        values = scores['test_' + metric]
        row[metric + '_mean'] = float(values.mean())
        row[metric + '_std'] = float(values.std(ddof=1))
        for fold, value in enumerate(values, 1):
            fold_rows.append({'model':name, 'fold':fold, 'metric':metric, 'score':float(value)})
    rows.append(row)
comparison = pd.DataFrame(rows).sort_values('roc_auc_mean', ascending=False, kind='stable')
selected_name = comparison.iloc[0]['model']
comparison.to_csv(ROOT / 'results/cv_comparison.csv', index=False)
pd.DataFrame(fold_rows).to_csv(ROOT / 'results/cv_folds.csv', index=False)
print(comparison.round(3).to_string(index=False))
print('Selected using training CV only:', selected_name)

# 6. Fit the winner and evaluate once on held-out data
model = candidates[selected_name]
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
metrics = {
    'accuracy':float(accuracy_score(y_test, pred)),
    'precision':float(precision_score(y_test, pred, zero_division=0)),
    'recall':float(recall_score(y_test, pred, zero_division=0)),
    'f1':float(f1_score(y_test, pred, zero_division=0)),
    'roc_auc':float(roc_auc_score(y_test, prob)),
}
cm = confusion_matrix(y_test, pred, labels=[0, 1])
fpr, tpr, _ = roc_curve(y_test, prob)
print('Held-out metrics:', metrics)
print('Confusion matrix: rows actual, columns predicted; order absent, present')
print(cm)

# 7. Save the pipeline and app-ready evidence
model_path = ROOT / 'classification_model.joblib'
joblib.dump(model, model_path)
df['partition'] = 'train'
df.loc[X_test.index, 'partition'] = 'test'
df.to_csv(ROOT / 'data/cleveland.csv', index=False)
# Coefficients/importances describe this fitted model, not causal effects.
names = model.named_steps['preprocess'].get_feature_names_out()
classifier = model.named_steps['classifier']
if hasattr(classifier, 'coef_'):
    weights = classifier.coef_[0]
    weight_kind = 'Logistic coefficients: numeric inputs are standardized; categories are one-hot encoded.'
else:
    weights = classifier.feature_importances_
    weight_kind = 'Random Forest impurity importance: unsigned; may favour some feature types.'
importance = pd.DataFrame({'feature':names, 'weight':weights})
importance['absolute_weight'] = importance['weight'].abs()
importance.sort_values('absolute_weight', ascending=False).to_csv(ROOT / 'results/feature_weights.csv', index=False)
summary = {
    'selected_model':selected_name, 'selection_rule':'Highest mean training-set 5-fold ROC-AUC',
    'seed':SEED, 'train_rows':len(X_train), 'test_rows':len(X_test),
    'cv_folds':CV_FOLDS, 'metrics':metrics, 'confusion_matrix':cm.tolist(),
    'roc':{'fpr':fpr.tolist(), 'tpr':tpr.tolist()},
    'weight_kind':weight_kind, 'python':sys.version.split()[0],
    'sklearn':sklearn.__version__,
    'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
    'raw_sha256':hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    'model_parameters':{name:{k:v for k,v in pipeline.named_steps['classifier'].get_params().items()}
                        for name,pipeline in candidates.items()},
}
(ROOT / 'results/evaluation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
# Use training-only medians/modes for the initial demonstration profile.
defaults = {f:float(X_train[f].median()) for f in NUMERIC}
defaults.update({f:int(X_train[f].mode().iloc[0]) for f in CATEGORICAL})
(ROOT / 'results/input_defaults.json').write_text(json.dumps(defaults, indent=2), encoding='utf-8')
loaded = joblib.load(model_path)
assert np.array_equal(loaded.predict(X_test), pred)
assert np.allclose(loaded.predict_proba(X_test)[:, 1], prob)
print('Saved pipeline reload verified. Next: open Cleveland_Streamlit_App.ipynb.')


# 8. Save SHAP evidence for the global and live explanation pages.
# This step explains the saved model. It does not retrain or change predictions.
# The shared helper is included with the project and generated by the app notebook.
from explanations import export_explanations
shap_metadata = export_explanations(ROOT)
print(shap_metadata)
