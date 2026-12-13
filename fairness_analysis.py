"""Reproduce the Fairness & Bias page from the trusted project files.

Run from the repository root. Only aggregate counts and rates are exported.
"""
from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import fairlearn
from fairlearn.metrics import MetricFrame, equalized_odds_difference
from sklearn.metrics import confusion_matrix
from statistics import NormalDist

# A group may have no recorded cases or no positive predictions.
# An undefined rate is different from zero observed errors.
def ratio(n, d):
    return n / d if d else np.nan


def counts(y, pred):
    return tuple(map(int, confusion_matrix(y, pred, labels=[1, 0]).ravel()))


def metrics(y, pred):
    tp, fn, fp, tn = counts(y, pred)
    n = tp + fn + fp + tn
    return dict(n=n, cases=tp+fn, absent=tn+fp, tp=tp, fn=fn, fp=fp, tn=tn,
                accuracy=ratio(tp+tn, n), precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp),
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, fp+tn),
                fnr=ratio(fn, fn+tp))


# Wilson score intervals for individual error proportions only.
# They do not quantify uncertainty in a difference between groups.
def interval(k, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(.975)
    p = k / n
    centre = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [max(0., centre-half), min(1., centre+half)]


def audit(y, pred, groups, order):
    # Each entry is a scalar metric. Use the same classifier output for
    # both audits, with sex and age as separate sensitive features.
    def get_metric(key):
        return lambda yt, yp: metrics(yt, yp)[key]

    functions = {key: get_metric(key) for key in metrics(y, pred)}
    frame = MetricFrame(metrics=functions, y_true=y, y_pred=pred,
                        sensitive_features=groups)
    table = frame.by_group.reindex(order)
    assert table.n.sum() == len(y) and not table.n.isna().any()
    for name in ['tp','fn','fp','tn']:
        assert table[name].sum() == frame.overall[name]
    # Check all metrics independently against a direct subset calculation.
    rows = []
    for name in order:
        mask = groups == name
        direct = metrics(y[mask], pred[mask])
        row = {'group': name}
        for key, check in direct.items():
            value = table.at[name,key]
            np.testing.assert_allclose(value, check, equal_nan=True)
            row[key] = None if pd.isna(value) else int(value) if isinstance(check,int) else float(value)
        row['fnr_ci'] = interval(row['fn'], row['cases'])
        row['fpr_ci'] = interval(row['fp'], row['absent'])
        rows.append(row)

    # Compare the highest and lowest observed rates. Leave a comparison
    # unavailable when any required denominator is zero.
    gaps = {key: float(table[key].max()-table[key].min()) if table[key].notna().all() else None
            for key in functions}
    eo = None
    if gaps['fpr'] is not None and gaps['fnr'] is not None:
        eo = float(equalized_odds_difference(y, pred, sensitive_features=groups))
        np.testing.assert_allclose(eo, max(gaps['fnr'],gaps['fpr']))
    return {'rows':rows, 'gaps':gaps, 'eo':eo}


def build(root=Path('.')):
    root = Path(root)
    saved = json.loads((root/'results/evaluation.json').read_text())
    model_file = root/'classification_model.joblib'
    if hashlib.sha256(model_file.read_bytes()).hexdigest() != saved['model_sha256']:
        raise ValueError('Model fingerprint differs from the saved evaluation.')
    # Load only the trusted project model. Never refit on the test set.
    model = joblib.load(model_file)
    data = pd.read_csv(root/'data/cleveland.csv')
    test = data.loc[data.partition.eq('test')].reset_index(drop=True)
    assert len(test) == saved['test_rows']
    X = test.loc[:,model.feature_names_in_]
    y = test.target.astype(int)
    pred = pd.Series(model.predict(X), index=test.index)
    assert set(y.unique()) == {0,1}
    np.testing.assert_array_equal(confusion_matrix(y,pred,labels=[0,1]),saved['confusion_matrix'])
    np.testing.assert_array_equal(pred,model.predict_proba(X)[:,list(model.classes_).index(1)] >= .5)
    overall = metrics(y,pred)
    for key in ['accuracy','precision','recall','f1']:
        np.testing.assert_allclose(overall[key],saved['metrics'][key])
    sex = test.sex.map({1:'Male',0:'Female'}).rename('Recorded sex')
    ages = ['Under 45','45–54','55–64','65+']
    age = pd.cut(test.age, [-np.inf,45,55,65,np.inf], right=False, labels=ages).rename('Age')
    assert not sex.isna().any() and not age.isna().any()
    return dict(model=saved['selected_model'], fingerprint=saved['model_sha256'],
                version=fairlearn.__version__, overall=overall,
                sex=audit(y,pred,sex,['Male','Female']),
                age=audit(y,pred,age.astype(str),ages))


# Training-only mitigation experiment. Each fit starts with a fresh pipeline.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from fairlearn.reductions import GridSearch, TruePositiveRateParity
from fairlearn.metrics import demographic_parity_ratio, equalized_odds_difference
from threadpoolctl import threadpool_limits
from feature_schema import FEATURES, NUMERIC, CATEGORICAL, OPTIONS

AGE = ['Under 45', '45–54', '55–64', '65+']
METHODS = ['Baseline', 'Sex weights', 'Sex and outcome weights', 'Equal opportunity']


def load_data(path='data/cleveland.csv'):
    d = pd.read_csv(path)
    d['recorded_sex'] = d.sex.map({0:'Female', 1:'Male'})
    d['age_band'] = pd.cut(d.age, [-np.inf,45,55,65,np.inf], labels=AGE, right=False)
    assert d[['recorded_sex','age_band','target']].notna().all().all()
    assert d.partition.value_counts().to_dict() == {'train':242, 'test':61}
    return d


def representation(d):
    # Reindex to keep combinations with zero cases visible.
    out = []
    for name, cols in [('Sex',['recorded_sex']), ('Age',['age_band']),
                       ('Sex and age',['recorded_sex','age_band'])]:
        for part in ['train','test','all']:
            sub = d if part=='all' else d[d.partition==part]
            counts = sub.groupby(cols+['target'],observed=False).size().unstack(fill_value=0)
            assert counts.to_numpy().sum()==len(sub)
            for k,(a,b) in counts.iterrows():
                label = ' / '.join(k) if isinstance(k,tuple) else str(k)
                out.append([name,label,part,a,b,a+b,b/(a+b) if a+b else np.nan])
    return pd.DataFrame(out, columns=['breakdown','group','partition','absent','present','n','prevalence'])


def baseline():
    # Same feature order, imputation, encoding and classifier as the project.
    num = Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    cat = Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                    ('encoder',OneHotEncoder(categories=[list(OPTIONS[f]) for f in CATEGORICAL],
                                             handle_unknown='ignore',sparse_output=False))])
    prep = ColumnTransformer([('numeric',num,NUMERIC),('categorical',cat,CATEGORICAL)])
    return Pipeline([('preprocess',prep),('classifier',LogisticRegression(C=1,max_iter=2000,random_state=42))])


def score(frame, pred):
    # Pool the out-of-fold predictions once per repeat before computing rates.
    y = frame.target.to_numpy()
    sex = frame.sex.to_numpy()
    out = {'accuracy':np.mean(y==pred),'misses':sum((y==1)&(pred==0)),
           'false_alarms':sum((y==0)&(pred==1))}
    for group,values in [('sex',sex),('age',frame.age_band.to_numpy())]:
        out[group+'_selection_ratio'] = demographic_parity_ratio(y,pred,sensitive_features=values)
        out[group+'_eo_gap'] = equalized_odds_difference(y,pred,sensitive_features=values)
    for code,name in enumerate(['female','male']):
        for truth,metric in [(1,'recall'),(0,'fpr')]:
            out[name+'_'+metric] = pred[(sex==code)&(y==truth)].mean()
    for key in ['recall','fpr']:
        out[key+'_gap'] = abs(out['female_'+key]-out['male_'+key])
    return out


def compare(d, repeats=10):
    # No test observations enter any fit, weight, selection or validation score.
    frame = d.loc[d.partition=='train'].reset_index(drop=True)
    X, y = frame[FEATURES], frame.target
    strata = 2*frame.sex+y
    records=[]
    with threadpool_limits(limits=1):
        for seed in range(42,42+repeats):
            oof = np.full((len(METHODS),len(frame)), -1)
            splits = StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
            for fit, valid in splits.split(X,strata):
                xf = X.iloc[fit].reset_index(drop=True)
                yf = y.iloc[fit].reset_index(drop=True)
                sex = xf.sex
                xv = X.iloc[valid]
                oof[0,valid] = baseline().fit(xf,yf).predict(xv)
                # Inverse cell frequencies, normalized to mean 1, from this fold only.
                for j,group in enumerate([sex,2*sex+yf],1):
                    w = 1 / group.map(group.value_counts())
                    oof[j,valid] = baseline().fit(xf,yf,classifier__sample_weight=w/w.mean()).predict(xv)
                # In-processing with equal opportunity as an explicit training objective.
                # Fairlearn selects among the grid candidates using only the fit fold.
                search = GridSearch(baseline(), constraints=TruePositiveRateParity(),
                                    grid_size=11, grid_limit=2.0, constraint_weight=0.5,
                                    sample_weight_name='classifier__sample_weight')
                search.fit(xf,yf,sensitive_features=sex)
                oof[3,valid] = search.predict(xv)
            assert np.isin(oof,[0,1]).all()
            for name,pred in zip(METHODS,oof):
                records.append(dict(seed=seed,method=name,**score(frame,pred)))
    return pd.DataFrame(records)


# Run offline after training. The Streamlit page reads only the aggregate report.
def export_report():
    data = load_data()
    report = build()
    report['data_hash'] = hashlib.sha256(Path('data/cleveland.csv').read_text(encoding='utf-8').encode()).hexdigest()
    scores = compare(data)
    means = scores.drop(columns='seed').groupby('method',sort=False).mean().reset_index()
    report['experiment'] = dict(rep=representation(data).to_dict('records'),
                                means=means.to_dict('records'), runs=scores.to_dict('records'))
    Path('results/fairness.json').write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf-8')
    print(means.round(4).to_string())

if __name__ == '__main__':
    export_report()
