"""Cleveland explorer — adapted from the professor's Streamlit1 and Streamlit2.
Run: python -m streamlit run classification_app.py
Edit in the companion notebook's %%writefile cell OR here, not both independently.
"""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from feature_schema import FEATURES, NUMERIC, CATEGORICAL, LABELS, OPTIONS

# Resolve files relative to this script, not the terminal's working directory.
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Cleveland Heart Disease Explorer', page_icon='🫀', layout='wide')
sns.set_theme(style='whitegrid', palette=['#007F86', '#D26B54'])


@st.cache_data
def load_evidence():
    """Cache descriptive data and results; these do not contain a fitted estimator."""
    return (pd.read_csv(ROOT / 'data/cleveland.csv'),
            pd.read_csv(ROOT / 'results/cv_comparison.csv'),
            json.loads((ROOT / 'results/evaluation.json').read_text()),
            json.loads((ROOT / 'results/input_defaults.json').read_text()))


@st.cache_resource
def load_model(expected_hash):
    """Load once per process and reuse across reruns; never train in the app."""
    path = ROOT / 'classification_model.joblib'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Model and results differ. Copy the model and results from the same training run.')
    return joblib.load(path)


required = ['classification_model.joblib', 'data/cleveland.csv',
            'results/evaluation.json', 'results/cv_comparison.csv',
            'results/cv_folds.csv', 'results/feature_weights.csv', 'results/input_defaults.json']
missing = [f for f in required if not (ROOT / f).exists()]
if missing:
    st.error('Missing project files: ' + ', '.join(missing))
    st.info('Run the model-development notebook, then upload the generated files together.')
    st.stop()
df, comparison, evidence, defaults = load_evidence()
try:
    model = load_model(evidence['model_sha256'])
except Exception as exc:
    st.error(f'Unable to load the saved pipeline: {exc}')
    st.stop()
class_labels = {0:'Absent', 1:'Present'}
df['Disease status'] = df['target'].map(class_labels)
st.title('Cleveland Heart Disease Explorer')
st.caption('BDA700 · Health Analytics · Chris Haritun & Lester Li')
st.info('Educational exploration of recorded disease presence. Predictions are not a clinical diagnosis or future-risk estimate.')
page = st.sidebar.radio('Explore the project', ['EDA', 'Preprocessing', 'Model & Evaluation', 'Live Prediction', 'Insights & Limitations'])
st.sidebar.markdown('**Selected model**\n\n' + evidence['selected_model'])
st.sidebar.caption('Original UCI Cleveland cohort · 303 records · 13 predictors')
st.sidebar.markdown('[Dataset source](https://archive.ics.uci.edu/dataset/45/heart+disease)')


def show_figure(fig):
    """Close figures after rendering so repeated interactions do not accumulate them."""
    st.pyplot(fig)
    plt.close(fig)


if page == 'EDA':
    st.header('Explore the cohort')
    st.caption('These descriptive filters change charts only. They do not retrain the model or change evaluation results.')
    a, b = st.columns(2)
    partition = a.selectbox('Rows to explore', ['Training set', 'Full cohort', 'Held-out test set'])
    statuses = b.multiselect('Recorded disease status', ['Absent', 'Present'], default=['Absent','Present'])
    view = df.copy()
    if partition != 'Full cohort':
        view = view[view['partition'] == ('train' if partition == 'Training set' else 'test')]
    view = view[view['Disease status'].isin(statuses)]
    if view.empty:
        st.info('Select at least one disease status to display data.')
    else:
        a, b, c = st.columns(3)
        a.metric('Selected records', len(view))
        b.metric('Disease present', f"{view['target'].mean():.1%}")
        c.metric('Missing feature values', int(view[FEATURES].isna().sum().sum()))
        st.subheader('Class balance')
        st.bar_chart(view['Disease status'].value_counts().rename('Records'))
        feat = st.selectbox('Feature to explore', FEATURES, format_func=lambda x:LABELS[x])
        fig, ax = plt.subplots(figsize=(8, 4))
        if feat in NUMERIC:
            bins = st.slider('Histogram bins', 5, 40, 15)
            for status in statuses:
                ax.hist(view.loc[view['Disease status']==status, feat].dropna(), bins=bins, alpha=.65, label=status)
            ax.legend(title='Disease status')
            ax.set_ylabel('Records')
        else:
            chart_data = pd.crosstab(view[feat].map(OPTIONS[feat]), view['Disease status'])
            chart_data.plot.bar(ax=ax, rot=20)
            ax.set_ylabel('Records')
        ax.set_xlabel(LABELS[feat])
        show_figure(fig)
        st.subheader('Numeric feature correlations')
        st.caption('Pearson correlations are descriptive associations, not causal evidence.')
        if len(view) > 1:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.heatmap(view[NUMERIC].corr(), annot=True, fmt='.2f', cmap='vlag', center=0, ax=ax)
            show_figure(fig)
        with st.expander('View sample records and summary statistics'):
            st.dataframe(view[FEATURES + ['Disease status']].head(20), use_container_width=True)
            st.dataframe(view[FEATURES].describe().T, use_container_width=True)

elif page == 'Preprocessing':
    st.header('From raw values to model inputs')
    st.markdown('''1. Convert original **num = 0** to absent; **num = 1–4** to present.
2. Reserve a stratified **20% test set** before model comparison.
3. Fit imputation inside each training fold: numeric median, categorical most frequent.
4. One-hot encode categorical fields using original UCI codes.
5. Scale numeric features for logistic regression; leave them unscaled for Random Forest.
6. Fit the selected pipeline on the training set and save preprocessing and classifier together.''')
    st.caption('ca is a numerical vessel count. It is imputed and scaled with numeric fields for logistic regression.')
    st.subheader('Missing values in the original cohort')
    st.dataframe(df[FEATURES].isna().sum().rename('Missing').to_frame(), use_container_width=True)
    st.subheader('Training-only preprocessing preview')
    feat = st.selectbox('Numeric feature', NUMERIC, format_func=lambda x:LABELS[x])
    training = df.loc[df['partition']=='train', FEATURES]
    # Inspect the actual saved preprocessing, not a newly fitted demonstration scaler.
    numeric_pipeline = model.named_steps['preprocess'].named_transformers_['numeric']
    transformed = numeric_pipeline.transform(training[NUMERIC])
    preview = pd.DataFrame({'Original':training[feat].to_numpy(),
                            'After fitted preprocessing':transformed[:, NUMERIC.index(feat)]})
    st.dataframe(preview.head(15), use_container_width=True)
    st.caption('The selected model determines whether scaling is applied. The preview does not refit anything.')
    st.subheader('Original categorical codebook')
    st.dataframe(pd.DataFrame([{'Feature':f, 'Label':LABELS[f], 'Code':code, 'Meaning':label}
                              for f,mapping in OPTIONS.items() for code,label in mapping.items()]),
                 use_container_width=True, hide_index=True)

elif page == 'Model & Evaluation':
    st.header('Why this model?')
    st.write('Two prespecified candidates were compared on identical five-fold splits within the training set. The highest mean validation ROC-AUC determines the selection.')
    st.success('Selected model: ' + evidence['selected_model'])
    st.subheader('1 · Training-set cross-validation')
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    st.caption('Means and sample standard deviations across folds. Fold standard deviations are not confidence intervals; a small difference is not proof of superiority.')
    candidate = st.selectbox('Inspect candidate', comparison['model'].tolist())
    st.json(evidence['model_parameters'][candidate])
    folds = pd.read_csv(ROOT / 'results/cv_folds.csv')
    fold_view = folds[folds['model']==candidate].pivot(index='fold', columns='metric', values='score')
    st.dataframe(fold_view.round(3), use_container_width=True)
    st.subheader('2 · Selected model on the held-out test set')
    st.caption(f"{evidence['train_rows']} training records · {evidence['test_rows']} test records · positive class = disease present. The test set did not select the model.")
    cols = st.columns(5)
    for col, (metric, value) in zip(cols, evidence['metrics'].items()):
        col.metric(metric.replace('_',' ').upper(), f'{value:.3f}')
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(np.array(evidence['confusion_matrix']), annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Absent','Present'], yticklabels=['Absent','Present'], ax=ax)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title('Confusion matrix')
        show_figure(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5,4))
        ax.plot(evidence['roc']['fpr'], evidence['roc']['tpr'], color='#007F86', label='Selected model')
        ax.plot([0,1],[0,1], '--', color='gray', label='Chance reference')
        ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Held-out ROC curve')
        ax.legend(); show_figure(fig)
    tn, fp = evidence['confusion_matrix'][0]
    fn, tp = evidence['confusion_matrix'][1]
    st.write(f'**False negatives: {fn}** recorded disease cases classified as absent. **False positives: {fp}** absent cases classified as present.')
    st.markdown('**Recall** measures the proportion of recorded disease cases detected. **Precision** measures the proportion of positive predictions that match recorded disease. **ROC-AUC** summarizes ranking across thresholds; it does not establish probability calibration.')
    st.caption('The decision rule is the saved classifier’s default (approximately a 0.5 disease-probability threshold). No threshold was tuned on test data.')

elif page == 'Live Prediction':
    st.header('Try the saved model')
    st.write('Enter all 13 measurements. Defaults form an illustrative training-derived profile, not a real patient. Keep original units; some inputs require clinical tests.')
    st.caption('Numeric controls use observed cohort ranges as demonstration bounds, not clinical reference ranges. Use Unknown where a measurement is unavailable; the fitted imputer will handle it.')
    # A form batches changes: inference happens only when the button is pressed.
    with st.form('prediction_form'):
        cols = st.columns(3)
        inputs = {}
        for i, feature in enumerate(FEATURES):
            with cols[i % 3]:
                if feature in CATEGORICAL:
                    choices = list(OPTIONS[feature]) + ['Unknown']
                    value = st.selectbox(LABELS[feature], choices,
                        index=choices.index(int(defaults[feature])), key='input_' + feature,
                        format_func=lambda v,f=feature: 'Unknown' if v == 'Unknown' else OPTIONS[f][v])
                    inputs[feature] = np.nan if value == 'Unknown' else value
                else:
                    unknown = st.checkbox('Unknown: ' + LABELS[feature], key='unknown_' + feature)
                    value = st.number_input(LABELS[feature],
                        min_value=float(df[feature].min()), max_value=float(df[feature].max()),
                        value=float(defaults[feature]) if feature=='oldpeak' else float(round(defaults[feature])), step=0.1 if feature=='oldpeak' else 1.0,
                        format='%.1f' if feature=='oldpeak' else '%.0f', key='input_' + feature)
                    inputs[feature] = np.nan if unknown else value
        submitted = st.form_submit_button('Generate prediction', type='primary')
    if submitted:
        row = pd.DataFrame([inputs], columns=FEATURES)
        # Reject fractional values for discrete counts/measurements displayed as integers.
        invalid = [f for f in NUMERIC if f != 'oldpeak' and pd.notna(row.at[0,f]) and not float(row.at[0,f]).is_integer()]
        if row.isna().all(axis=None):
            st.warning('Provide at least one observed feature; an entirely imputed profile is not meaningful.')
        elif invalid:
            st.warning('Enter whole numbers for: ' + ', '.join(LABELS[f] for f in invalid))
        else:
            predicted = int(model.predict(row)[0])
            probability = float(model.predict_proba(row)[0, list(model.classes_).index(1)])
            st.subheader('Model classification: disease ' + class_labels[predicted].lower())
            st.metric('Model-estimated probability of disease present', f'{probability:.1%}')
            st.caption('This is an uncalibrated model estimate, not a validated individual clinical risk.')
            st.bar_chart(pd.Series({'Absent':1-probability, 'Present':probability}, name='Model probability'))
            st.write(f'Missing inputs imputed: {int(row.isna().sum().sum())} of 13')
            with st.expander('Review submitted values'):
                st.dataframe(row.rename(columns=LABELS), hide_index=True)

else:
    st.header('What can we learn—and what remains uncertain?')
    st.subheader('Evidence from model comparison')
    top = comparison.iloc[0]
    gap = float(top['roc_auc_mean'] - comparison.iloc[1]['roc_auc_mean'])
    st.write(f"{evidence['selected_model']} achieved the highest mean validation ROC-AUC ({top['roc_auc_mean']:.3f}); the difference from the other candidate was {gap:.3f}.")
    st.write('This selection applies to these candidates and this split. It does not prove that this model is best for every sample or population.')
    st.subheader('How the fitted model uses features')
    weights = pd.read_csv(ROOT / 'results/feature_weights.csv').head(10)
    fig, ax = plt.subplots(figsize=(9,5))
    weights.iloc[::-1].plot.barh(x='feature', y='weight', ax=ax, legend=False, color='#007F86')
    ax.set_title('Top 10 transformed features by absolute weight'); show_figure(fig)
    st.caption(evidence['weight_kind'])
    st.write('Correlated features can share or distort apparent importance. Logistic coefficient signs indicate model direction conditional on other inputs, not causation; numerical and dummy coefficients are on different input scales. Forest importance provides no effect direction.')
    st.subheader('Limitations and practical interpretation')
    st.markdown('''- **Small historical cohort:** results from 303 Cleveland records are not representative of all populations or current care.
- **Limited evaluation:** the held-out test set is small; metrics can vary substantially with the split. No external validation is included.
- **Current recorded status:** this model classifies the dataset’s disease label; it does not predict future disease onset.
- **Input availability:** fluoroscopy and stress-test measurements are not ordinary self-reported screening inputs.
- **Missingness:** imputation makes a prediction possible but does not recover the true measurement.
- **Probabilities:** the model has not undergone a separate calibration study or clinical validation.
- **Fairness:** overall performance does not establish equal performance across demographic groups.
- **Next steps:** external validation, calibration and subgroup assessment would be needed before considering real-world use.''')
    st.markdown('[UCI dataset and attribution](https://archive.ics.uci.edu/dataset/45/heart+disease) · [Dataset DOI](https://doi.org/10.24432/C52P4X)')
    st.caption('Adapted from the professor-provided Streamlit1 serialization workflow and Streamlit2 EDA/preprocessing/evaluation/prediction structure.')
