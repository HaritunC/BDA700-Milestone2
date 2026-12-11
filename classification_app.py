"""Five-page Cleveland app, adapted from the instructor's two notebooks.
Edit the matching %%writefile cell in Cleveland_Streamlit_App.ipynb, then rerun it.
Run: python -m streamlit run classification_app.py
"""

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from matplotlib.ticker import PercentFormatter
import streamlit as st
import base64
from feature_schema import FEATURES, NUMERIC, CATEGORICAL, LABELS, OPTIONS
from explanations import make_explainer, explain_rows

ROOT = Path(__file__).resolve().parent
BLUE, LIGHT_BLUE, ORANGE = "#6EA8E0", "#A6CAED", "#E7AB72"
BG, PANEL, TEXT = "#14181F", "#252A32", "#F0F3F7"
st.set_page_config(
    page_title="Cleveland Heart Disease Explorer", page_icon="🫀", layout="wide"
)
# Theme is also saved in .streamlit/config.toml. Scoped CSS enlarges the small
# widget/expander labels that Streamlit 1.41 does not expose as theme settings.
st.markdown(
    """<style>
.stApp {background-color:#14181F;color:#F0F3F7;}
[data-testid="stSidebar"] {background-color:#252A32;}
[data-testid="stHeader"] {background-color:#14181F;}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stExpander"] summary p {font-size:1.06rem;line-height:1.6;}
[data-testid="stTable"] td, [data-testid="stTable"] th {font-size:1rem;}
[data-testid="stCaptionContainer"] p {font-size:1rem;color:#D6DDE6;}
.notice {background:#252A32;border:1px solid #46505E;border-left:4px solid #6EA8E0;
 padding:16px 20px;border-radius:8px;font-size:1.06rem;line-height:1.6;margin:12px 0 24px;}
</style>""",
    unsafe_allow_html=True,
)
sns.set_theme(style="darkgrid", palette=[BLUE, ORANGE])
plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.edgecolor": "#647080",
        "grid.color": "#35404F",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.facecolor": PANEL,
        "legend.edgecolor": "#647080",
    }
)

# Store page identifiers independently of translated labels: changing language
# keeps the same page and the same selected patient inputs.
plain = (
    st.sidebar.radio(
        "Language / terminology",
        ["Plain language", "Statistical language"],
        key="language",
    )
    == "Plain language"
)


def t(simple, technical):
    """One place to choose wording; never changes a numerical calculation."""
    return simple if plain else technical


PLAIN_LABELS = dict(
    LABELS,
    oldpeak="ST change during exercise (dataset units)",
    ca="Number of vessels visible in the imaging test",
    thal="Stress-test result",
    restecg="Resting heart tracing (ECG)",
    slope="Shape of the ST segment during exercise",
)


def label(feature):
    # Keep input labels stable across language switches so widget identity is preserved.
    return PLAIN_LABELS[feature]


PAGES = [
    "EDA",
    "Preprocessing",
    "Model & Evaluation",
    "Live Prediction",
    "Insights & Limitations",
]
SIMPLE_PAGES = [
    "Explore the data",
    "Prepare the data",
    "Compare and check models",
    "Try a prediction",
    "Insights & limitations",
]
# Navigation keeps both labels visible and stable; page content switches terminology.
NAV_LABELS = [
    "Explore data (EDA)",
    "Prepare data (Preprocessing)",
    "Compare models (Model & Evaluation)",
    "Live Prediction",
    "Insights & Limitations",
]
page = st.sidebar.radio(
    "Explore the project",
    PAGES,
    format_func=lambda p: NAV_LABELS[PAGES.index(p)],
    key="page",
)


@st.cache_data
def load_evidence():
    return (
        pd.read_csv(ROOT / "data/cleveland.csv"),
        pd.read_csv(ROOT / "results/cv_comparison.csv"),
        json.loads((ROOT / "results/evaluation.json").read_text()),
        json.loads((ROOT / "results/input_defaults.json").read_text()),
        json.loads((ROOT / "results/shap_metadata.json").read_text()),
    )


@st.cache_resource
def load_model(expected_hash):
    path = ROOT / "classification_model.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(
            "Model and results do not match. Copy them from the same training run."
        )
    return joblib.load(path)


@st.cache_resource
def load_explainer(expected_hash):
    model = load_model(expected_hash)
    with np.load(ROOT / "results/shap_background.npz") as saved:
        background = saved["data"].copy()
    return make_explainer(model, background)


@st.cache_data
def pdp_values(feature, expected_hash):
    """Average predictions after replacing one raw feature across training rows.

    The fitted pipeline handles imputation, scaling and encoding exactly as it
    does for live predictions. No fitting or test-set tuning occurs here.
    """
    model = load_model(expected_hash)
    training = load_evidence()[0]
    training = training.loc[training["partition"].eq("train"), FEATURES].copy()
    observed = training[feature].dropna().to_numpy()
    if feature in CATEGORICAL or feature == "ca":
        grid = np.sort(np.unique(observed))
    else:
        low, high = np.quantile(observed, [0.05, 0.95])
        grid = np.unique(np.linspace(low, high, 40))
    positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
    averages = []
    for value in grid:
        changed = training.copy()
        changed[feature] = value
        averages.append(model.predict_proba(changed)[:, positive_column].mean())
    return grid, np.asarray(averages)


required = [
    "classification_model.joblib",
    "data/cleveland.csv",
    "results/cv_comparison.csv",
    "results/evaluation.json",
    "results/input_defaults.json",
    "results/cv_folds.csv",
    "results/shap_metadata.json",
    "results/shap_background.npz",
    "results/shap_global.csv",
    "results/shap_values.csv",
]
missing = [name for name in required if not (ROOT / name).exists()]
if missing:
    st.error("Missing project files: " + ", ".join(missing))
    st.write(
        "Copy the complete updated package or run the model-development notebook, including its SHAP section."
    )
    st.stop()
df, comparison, evidence, defaults, shap_meta = load_evidence()
try:
    model = load_model(evidence["model_sha256"])
    if shap_meta["model_sha256"] != evidence["model_sha256"]:
        raise ValueError(
            "SHAP evidence belongs to a different model. Regenerate explanations."
        )
except Exception as exc:
    st.error(str(exc))
    st.stop()
df["Disease status"] = df.target.map({0: "Absent", 1: "Present"})
st.title("Cleveland Heart Disease Explorer")
st.write("BDA700 · Health Analytics · Chris Haritun & Lester Li")
st.markdown(
    '<div class="notice">'
    + t(
        "A learning tool for exploring recorded heart disease. It cannot diagnose someone or predict their future health.",
        "Educational exploration of recorded disease presence. Predictions are not a clinical diagnosis or future-risk estimate.",
    )
    + "</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("**" + t("Model used", "Selected model") + "**")
st.sidebar.write(evidence["selected_model"])
st.sidebar.write(
    t(
        "303 records from Cleveland · 13 measurements per record",
        "Original UCI Cleveland cohort · 303 records · 13 predictors",
    )
)
st.sidebar.markdown(
    "[Dataset source](https://archive.ics.uci.edu/dataset/45/heart+disease)"
)
# Embed the local image so it also works on Streamlit Cloud.
image_data = base64.b64encode((ROOT / "Images" /"Logo V2.png").read_bytes()).decode("utf-8")

with st.sidebar:
    st.divider()

    st.markdown(
        f"""
        <div style="display: flex; justify-content: center;">
            <img src="data:image/png;base64,{image_data}"
                 width="100"
                 alt="Project logo">
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart(fig, compact=False):
    """EDA gets 80% of the content width; text sizes stay readable."""
    if compact:
        main, _ = st.columns([4, 1])
        with main:
            st.pyplot(fig, use_container_width=True)
    else:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def shap_note():
    st.write(
        t(
            "SHAP compares the model’s answer with a reference based on training records. It describes the model, not the causes of disease. Related measurements may share credit differently under other explanation methods.",
            "Interventional SHAP uses training-only background data and independent masking. It does not account for predictor correlations or establish causality. One-hot contributions are summed back to source features.",
        )
    )
    if shap_meta["units"] == "log-odds":
        st.write(
            t(
                "SHAP contributions use the model’s internal score, called log-odds—not percentage points. Positive values push toward disease present; negative values push toward absent.",
                "SHAP units: log-odds of disease present. Base value + summed contributions = decision_function; the sigmoid converts that total to probability.",
            )
        )


if page == "EDA":
    st.header(t("Explore the records", "Explore the cohort"))
    st.write(
        t(
            "These choices only change the charts. They do not change the trained model or its scores.",
            "These descriptive filters change charts only. They do not retrain the model or change evaluation results.",
        )
    )
    partition = st.selectbox(
        t("Which records would you like to explore?", "Rows to explore"),
        ["Training set", "Full cohort", "Held-out test set"],
        key="partition",
        format_func=lambda v: (
            {
                "Training set": "Records used for learning",
                "Full cohort": "All records",
                "Held-out test set": "Records kept aside for the final check",
            }[v]
            if plain
            else v
        ),
    )
    view = (
        df
        if partition == "Full cohort"
        else df[df.partition == ("train" if partition == "Training set" else "test")]
    )
    # Both outcomes always remain visible; no disease-status selector.
    cols = st.columns(3)
    cols[0].metric(t("Records shown", "Selected records"), len(view))
    cols[1].metric(
        t("Records with disease present", "Disease-positive records"),
        int(view["target"].eq(1).sum()),
    )
    cols[2].metric(
        t("Percentage with disease present", "Disease prevalence"),
        f"{view['target'].mean():.1%}",
    )
    st.subheader(t("Records with and without disease", "Class distribution"))
    counts = view.target.value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(["Absent", "Present"], counts, color=BLUE, width=0.55)
    ax.grid(False)
    ax.bar_label(bars, padding=4, color=TEXT, fontsize=14)
    ax.set_ylabel("Number of records")
    ax.set_xlabel("Recorded disease status")
    ax.set_ylim(0, counts.max() * 1.2)
    chart(fig, True)
    feat = st.selectbox(
        t("Measurement to explore", "Feature to explore"),
        FEATURES,
        format_func=label,
        key="eda_feature",
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    if feat in NUMERIC:
        bins = st.slider(
            t("Number of histogram groups", "Histogram bins"),
            5,
            40,
            15,
            key="bins",
            help=t(
                "More groups show finer detail; fewer groups give a simpler overview.",
                "Number of equal-width histogram bins.",
            ),
        )
        # Shared edges allow direct comparison between absent and present groups.
        edges = np.histogram_bin_edges(view[feat].dropna(), bins=bins)
        for status, color in [("Absent", BLUE), ("Present", ORANGE)]:
            ax.hist(
                view.loc[view["Disease status"] == status, feat].dropna(),
                bins=edges,
                alpha=0.70,
                label=status,
                color=color,
            )
        ax.legend(title="Disease status")
    else:
        counts = pd.crosstab(
            view[feat].map(OPTIONS[feat]), view["Disease status"]
        ).reindex(columns=["Absent", "Present"], fill_value=0)
        counts.plot.bar(ax=ax, color=[BLUE, ORANGE], rot=20)
    ax.grid(False)
    ax.set_xlabel(label(feat))
    ax.set_ylabel("Number of records")
    fig.tight_layout()
    chart(fig, True)
    st.subheader(
        t("Which measurements tend to vary together?", "Numeric feature correlations")
    )
    st.write(
        t(
            "These colours show which measurements tend to change together. They do not show that one causes another.",
            "Pearson correlations are descriptive associations, not causal evidence.",
        )
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    corr = view[NUMERIC].corr()
    corr.index = [label(f) for f in NUMERIC]
    corr.columns = corr.index
    # Short code labels avoid unreadably long heatmap axes; readable legend is below.
    sns.heatmap(
        view[NUMERIC].corr(),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        ax=ax,
        annot_kws={"fontsize": 11},
    )
    ax.tick_params(axis="x", labelsize=11)  # Bottom column labels
    ax.tick_params(axis="y", labelsize=11)  # Left row labels
    chart(fig, True)
    for f in NUMERIC:
        st.write(f"**{f}**: {label(f)}")
    with st.expander(
        t(
            "See example records and a summary of measurements",
            "View sample records and summary statistics",
        )
    ):
        st.dataframe(
            view[FEATURES + ["Disease status"]].head(20), use_container_width=True
        )
        st.dataframe(view[FEATURES].describe().T, use_container_width=True)

elif page == "Preprocessing":
    st.header(t("How we prepare the data", "From raw values to model inputs"))
    st.markdown(
        t(
            """1. Group the recorded outcome into **disease absent** or **disease present**.
2. Keep **20% of records aside** for the final model check.
3. Learn replacement values for missing measurements from the training records only.
4. Convert category choices into a format the model can use.
5. Put numerical measurements on comparable scales for logistic regression. Random Forest does not need this step.
6. Save these preparation steps together with the trained model.""",
            """1. Map num = 0 to absent; num = 1–4 to present.
2. Reserve a stratified 20% test set.
3. Fit numeric median / categorical mode imputation within training folds.
4. One-hot encode categorical features using the original UCI codebook.
5. Standardize numerical features for logistic regression; leave them unscaled for Random Forest.
6. Fit and serialize the selected preprocessing/classifier pipeline.""",
        )
    )
    st.write(
        t(
            "The vessel-count measurement (ca) is treated as a number. Missing values receive a training-derived replacement, and logistic regression adjusts its scale.",
            "ca is a numerical vessel count. It is imputed and scaled with numeric fields for logistic regression.",
        )
    )
    st.subheader(
        t("Where measurements are missing", "Missing values in the original cohort")
    )
    missing_counts = (
        df[FEATURES].isna().sum().sort_values(ascending=False, kind="stable")
    )
    st.table(
        pd.DataFrame(
            {
                t("Measurement", "Feature"): [label(f) for f in missing_counts.index],
                t("Missing records", "Missing count"): missing_counts.values,
            }
        )
    )
    st.subheader(
        t("See an example of the preparation", "Training-only preprocessing preview")
    )
    feat = st.selectbox(
        t("Measurement", "Numeric feature"),
        NUMERIC,
        format_func=label,
        key="prep_feature",
    )
    training = df.loc[df.partition == "train", FEATURES]
    transformed = (
        model.named_steps["preprocess"]
        .named_transformers_["numeric"]
        .transform(training[NUMERIC])
    )
    st.dataframe(
        pd.DataFrame(
            {
                t("Original measurement", "Original"): training[feat].to_numpy(),
                t("Value used by the model", "After fitted preprocessing"): transformed[
                    :, NUMERIC.index(feat)
                ],
            }
        ).head(15),
        use_container_width=True,
    )
    st.write(
        t(
            "This shows the steps already learned by the saved model. Selecting another measurement does not train it again.",
            "The selected model determines whether scaling is applied. The preview does not refit anything.",
        )
    )
    with st.expander(
        t("What do the category codes mean?", "Original categorical codebook")
    ):
        st.table(
            pd.DataFrame(
                [
                    {"Measurement": label(f), "Code": k, "Meaning": v}
                    for f, m in OPTIONS.items()
                    for k, v in m.items()
                ]
            )
        )

elif page == "Model & Evaluation":
    st.header(t("How we chose and checked the model", "Model selection and evaluation"))
    st.write(
        t(
            "We compared two models using five checks within the training data. We chose the model that was better, on average, at distinguishing records with disease from those without it. We then evaluated it using separate records that were not used to train or select the model.",
            "Two prespecified models were compared on identical five-fold training splits. Highest mean validation ROC-AUC determined selection; the test set was reserved for final evaluation.",
        )
    )
    st.subheader(t("What does ROC-AUC tell us?", "Primary selection metric: ROC-AUC"))
    st.write(
        t(
            "ROC-AUC measures how well the model ranks records with disease above records without disease. A score of 0.5 is chance-level ranking; 1.0 is perfect ranking. It is not the percentage of correct predictions.",
            "ROC-AUC measures discrimination across classification thresholds. It is the probability that a randomly chosen positive record ranks above a randomly chosen negative record (with ties counted half). It does not measure calibration.",
        )
    )
    st.write(
        "**" + t("Model chosen: ", "Selected model: ") + evidence["selected_model"]
    )
    st.subheader(
        t(
            "1 · Compare the five cross validated learning checks",
            "1 · Training-set cross-validation",
        )
    )
    display = comparison[
        [
            "model",
            "roc_auc_mean",
            "roc_auc_std",
            "recall_mean",
            "precision_mean",
            "accuracy_mean",
        ]
    ].copy()
    display.columns = [
        t("Model", "Model"),
        t("Average ranking score (ROC-AUC)", "Mean ROC-AUC"),
        t("Variation between checks (SD)", "ROC-AUC SD"),
        t("Disease cases detected (recall)", "Mean recall"),
        t("Positive predictions confirmed (precision)", "Mean precision"),
        t("Correct classifications (accuracy)", "Mean accuracy"),
    ]
    st.table(display.set_index("Model").round(3))
    st.write(
        t(
            "Each model was checked on five different portions of the training data. We show its average score and how much the scores varied. That variation is not a guaranteed range for future results, and a small score difference does not prove one model is better.",
            "Means and sample standard deviations across folds. Fold standard deviations are not confidence intervals; a small difference is not proof of superiority.",
        )
    )
    candidate = st.selectbox(
        t("Choose a model to inspect", "Inspect candidate"),
        comparison.model.tolist(),
        key="candidate",
    )
    params = evidence["model_parameters"][candidate]
    settings = {
        "C": (
            "Regularization setting",
            "Controls the trade-off between fitting the training records and keeping coefficients small.",
        ),
        "max_iter": (
            "Maximum fitting steps",
            "Upper limit on optimization iterations.",
        ),
        "n_estimators": (
            "Number of trees",
            "Number of decision trees combined in the forest.",
        ),
        "max_depth": (
            "Maximum tree depth",
            "Limits how many levels each tree can grow.",
        ),
        "min_samples_leaf": (
            "Minimum records per leaf",
            "Requires this many training records in each final branch.",
        ),
        "random_state": (
            "Repeatability seed",
            "Helps reproduce the same split or random choices.",
        ),
    }
    st.table(
        pd.DataFrame(
            [
                {
                    t("Setting", "Parameter"): title if plain else key,
                    "Value": str(params[key]),
                    t("What it means", "Explanation"): description,
                }
                for key, (title, description) in settings.items()
                if key in params
            ]
        )
    )
    with st.expander(t("See the five individual checks", "Fold-level scores")):
        folds = pd.read_csv(ROOT / "results/cv_folds.csv")
        st.dataframe(
            folds[folds.model == candidate]
            .pivot(index="fold", columns="metric", values="score")
            .round(3),
            use_container_width=True,
        )
    st.subheader(
        t("2 · Final check on records kept aside", "2 · Held-out test evaluation")
    )
    st.write(
        t(
            f"The model learned from {evidence['train_rows']} records and was checked on {evidence['test_rows']} separate records. We focus on finding disease-present cases. The final check did not choose the model.",
            f"{evidence['train_rows']} training records · {evidence['test_rows']} test records · positive class = disease present. The test set did not select the model.",
        )
    )
    metric_names = {
        "accuracy": "Overall correct predictions",
        "precision": "Of those predicted to have disease, how many did?",
        "recall": "Of those with disease, how many were detected?",
        "f1": "Detection and prediction quality",
        "roc_auc": "Ranking score (ROC-AUC)",
    }
    for keys in [["accuracy", "precision", "recall"], ["f1", "roc_auc"]]:
        for col, key in zip(st.columns(len(keys)), keys):
            value = evidence["metrics"][key]

            formatted_value = (
                f"{value:.1%}"
                if key in ["accuracy", "precision", "recall"]
                else f"{value:.3f}"
            )

            col.metric(
                (
                    metric_names[key]
                    if plain
                    else "F1 SCORE" if key == "f1" else key.replace("_", " ").upper()
                ),
                formatted_value,
            )
    left, right = st.columns(2)
    with left:
        # Evidence is stored [absent,present]; reverse BOTH axes for TP top-left.
        cm = np.array(evidence["confusion_matrix"])[::-1, ::-1]
        tags = np.array([["TP", "FN"], ["FP", "TN"]])
        annotations = np.array(
            [[f"{tags[i,j]}\n{cm[i,j]}" for j in range(2)] for i in range(2)]
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=annotations,
            fmt="",
            cmap=sns.light_palette(BLUE, as_cmap=True),
            cbar=False,
            xticklabels=["Present", "Absent"],
            yticklabels=["Present", "Absent"],
            ax=ax,
            annot_kws={"fontsize": 17, "color": "#102338"},
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Recorded")
        ax.set_title(t("Correct answers and mistakes", "Confusion matrix"))
        chart(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(evidence["roc"]["fpr"], evidence["roc"]["tpr"], color=BLUE, lw=2.5)
        ax.plot([0, 1], [0, 1], "--", color="#ABB5C4")
        ax.set(
            xlabel=t("False alarms (rate)", "False positive rate"),
            ylabel=t("Disease cases detected (rate)", "True positive rate"),
            title="ROC curve",
        )
        chart(fig)
    tn, fp = evidence["confusion_matrix"][0]
    fn, tp = evidence["confusion_matrix"][1]
    st.write(
        f"**True Positives: {tp}** correctly identified disease-present records \n\n **False Negatives: {fn}** missed disease-present records \n\n **False Positives: {fp}** false alarms \n\n **True Negatives: {tn}** correctly identified disease-absent records."
    )
    st.write(
        t(
            "The model predicts “disease present” when its estimated probability is above 50%, and “disease absent” when it is below 50%. We kept this rule unchanged when evaluating the model on the test records.",
            "The decision rule is the saved classifiers default (approximately a 0.5 disease-probability threshold). No threshold was tuned on test data.",
        )
    )

elif page == "Live Prediction":
    st.header(t("Try a prediction", "Live prediction"))
    st.write(
        t(
            "Enter the measurements below. Starting values are examples based on the learning records—not a real person. Some measurements require clinical tests.",
            "Enter all 13 features. Defaults are training-derived medians/modes, not a patient record. Several features require clinical testing.",
        )
    )
    st.write(
        t(
            "The input limits reflect values in this dataset, not healthy ranges. Select Unknown if a measurement is unavailable; the model will use a replacement learned from the training data.",
            "Numeric controls use observed cohort ranges as demonstration bounds, not clinical reference ranges. Unknown values are handled by the fitted imputer.",
        )
    )

    # Controls are intentionally outside st.form: checkboxes must rerun immediately
    # to blank/disable numeric inputs. Prediction occurs only on explicit button press.
    def toggle_unknown(feature):
        k = "input_" + feature
        if st.session_state["unknown_" + feature]:
            st.session_state["remember_" + feature] = st.session_state.get(k)
            st.session_state[k] = None
        else:
            previous = st.session_state.get("remember_" + feature)
            fallback = (
                float(defaults[feature])
                if feature == "oldpeak"
                else float(round(defaults[feature]))
            )
            st.session_state[k] = previous if previous is not None else fallback

    cols = st.columns(3)
    inputs = {}
    for i, feature in enumerate(FEATURES):
        with cols[i % 3]:
            if feature in CATEGORICAL:
                choices = list(OPTIONS[feature]) + ["Unknown"]
                value = st.selectbox(
                    label(feature),
                    choices,
                    index=choices.index(int(defaults[feature])),
                    key="input_" + feature,
                    format_func=lambda v, f=feature: (
                        "Unknown" if v == "Unknown" else OPTIONS[f][v]
                    ),
                )
                inputs[feature] = np.nan if value == "Unknown" else value
            else:
                unknown = st.checkbox(
                    "Unknown: " + label(feature),
                    key="unknown_" + feature,
                    on_change=toggle_unknown,
                    args=(feature,),
                )
                k = "input_" + feature
                if k not in st.session_state:
                    st.session_state[k] = (
                        float(defaults[feature])
                        if feature == "oldpeak"
                        else float(round(defaults[feature]))
                    )
                value = st.number_input(
                    label(feature),
                    min_value=float(df[feature].min()),
                    max_value=float(df[feature].max()),
                    value=None,
                    key=k,
                    step=0.1 if feature == "oldpeak" else 1.0,
                    format="%.1f" if feature == "oldpeak" else "%.0f",
                    disabled=unknown,
                    placeholder="",
                )
                inputs[feature] = np.nan if unknown or value is None else value
    row = pd.DataFrame([inputs], columns=FEATURES)
    signature = row.to_json()
    # Do not show an old explanation for a newly edited profile.
    if st.session_state.get("pred_signature") != signature:
        st.session_state.pop("prediction", None)
    if st.button(
        t("Generate prediction", "Generate prediction"), type="primary", key="predict"
    ):
        invalid = [
            f
            for f in NUMERIC
            if f != "oldpeak"
            and pd.notna(row.at[0, f])
            and not float(row.at[0, f]).is_integer()
        ]
        if row.isna().all(axis=None):
            st.warning("Provide at least one observed measurement before predicting.")
        elif invalid:
            st.warning(
                "Enter whole numbers for: " + ", ".join(label(f) for f in invalid)
            )
        else:
            explainer, units = load_explainer(evidence["model_sha256"])
            values, bases = explain_rows(model, explainer, units, row)
            st.session_state["prediction"] = {
                "class": int(model.predict(row)[0]),
                "probability": float(
                    model.predict_proba(row)[0, list(model.classes_).index(1)]
                ),
                "values": values[0],
                "base": float(bases[0]),
                "units": units,
                "missing": int(row.isna().sum().sum()),
            }
            st.session_state["pred_signature"] = signature
    result = st.session_state.get("prediction")
    if result:
        st.subheader(
            t("Model’s answer: disease ", "Model classification: disease ")
            + ("present" if result["class"] else "absent")
        )
        st.metric(
            t(
                "Model’s estimate for disease present",
                "Model-estimated probability of disease present",
            ),
            f"{result['probability']:.1%}",
        )
        st.write(
            t(
                "This estimate has not been checked for clinical use and is not a diagnosis.",
                "Uncalibrated probability estimate; no clinical validation or individual-risk calibration is claimed.",
            )
        )
        st.write(
            t(
                f"The model substituted values for {result['missing']} missing measurements.",
                f"Imputed inputs: {result['missing']} of 13.",
            )
        )
        st.subheader(t("Why did the model give this answer?", "Local SHAP explanation"))
        contributions = pd.Series(result["values"], index=FEATURES)
        up = contributions[contributions > 1e-10].nlargest(3)
        down = contributions[contributions < -1e-10].nsmallest(3)
        if len(up):
            st.write(
                "**"
                + t(
                    "Pushed toward disease present: ",
                    "Largest positive contributions: ",
                )
                + "**"
                + ", ".join(label(f) for f in up.index)
                + "."
            )
        if len(down):
            st.write(
                "**"
                + t(
                    "Pushed toward disease absent: ", "Largest negative contributions: "
                )
                + "**"
                + ", ".join(label(f) for f in down.index)
                + "."
            )
        ordered = contributions.reindex(contributions.abs().sort_values().index)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(
            [label(f) for f in ordered.index],
            ordered,
            color=[ORANGE if v > 0 else BLUE for v in ordered],
        )
        ax.axvline(0, color=TEXT, lw=1)
        ax.set_xlabel("SHAP contribution (" + result["units"] + ")")
        ax.set_title(
            t(
                "Blue: toward absent · Amber: toward present",
                "Grouped feature SHAP contributions",
            )
        )
        fig.tight_layout()
        chart(fig)
        shap_note()
        total = result["base"] + float(contributions.sum())
        st.write(
            t(
                f"The model starts from a reference score of {result['base']:.3f}. The contributions bring it to {total:.3f} ({result['units']}).",
                f"Base {result['base']:.6f} + ΣSHAP {contributions.sum():.6f} = output {total:.6f} ({result['units']}).",
            )
        )
        with st.expander(t("Review your inputs", "Submitted feature values")):
            st.dataframe(
                row.rename(columns={f: label(f) for f in FEATURES}), hide_index=True
            )

else:
    st.header(
        t(
            "What the model suggests—and what it cannot tell us",
            "Insights & limitations",
        )
    )
    gap = comparison.iloc[0].roc_auc_mean - comparison.iloc[1].roc_auc_mean
    st.write(
        t(
            f"{evidence['selected_model']} had the highest average ranking score in our learning checks. Its lead was {gap:.3f}, which is small and does not prove it will always be better.",
            f"{evidence['selected_model']} had the highest mean CV ROC-AUC. The gap was {gap:.3f}; this does not establish statistically significant superiority.",
        )
    )
    st.subheader(
        t("How measurements influenced individual predictions", "SHAP beeswarm summary")
    )
    st.write(
        t(
            "Each dot represents one test record. Dots to the right push the model toward disease present; dots to the left push toward absent. Measurements are ordered by their average influence. Blue means a lower numerical value and red means a higher one; grey indicates a category or a missing value.",
            "Grouped SHAP values for held-out records, ordered by mean absolute SHAP. Colour represents raw numeric feature values; categorical and missing values are grey. One-hot contributions are summed to their source measurement.",
        )
    )
    # Match each saved SHAP row to its original record before assigning colours.
    vals = pd.read_csv(ROOT / "results/shap_values.csv")
    records = df.loc[vals["row_index"], FEATURES].copy()
    colour_values = records.astype(object)
    # Category codes are labels, not a meaningful low-to-high measurement scale.
    for feature in CATEGORICAL:
        colour_values[feature] = records[feature].map(OPTIONS[feature])
    summary = shap.Explanation(
        values=vals[FEATURES].to_numpy(dtype=float),
        data=colour_values.to_numpy(),
        feature_names=[label(feature) for feature in FEATURES],
    )
    fig, ax = plt.subplots(figsize=(11, 8))
    shap.plots.beeswarm(
        summary,
        max_display=len(FEATURES),
        ax=ax,
        plot_size=None,
        show=False,
        axis_color=TEXT,
        color_bar_label=t("Numerical measurement value", "Numeric feature value"),
    )
    ax.set_xlabel("SHAP (" + shap_meta["units"] + ")")
    ax.tick_params(axis="both", labelsize=12)
    fig.tight_layout()
    chart(fig)
    shap_note()

    st.subheader(
        t("How predictions change with a measurement", "Partial dependence plot (PDP)")
    )
    feat = st.selectbox(
        t("Measurement", "Feature"), FEATURES, format_func=label, key="shap_feature"
    )
    st.write(
        t(
            "For each value shown, we give every training record that value, keep its other measurements unchanged, and average the model’s predictions. The model is not retrained.",
            "One-way brute-force partial dependence of disease-present probability, averaged over training records using the saved preprocessing and classifier pipeline.",
        )
    )
    grid, averages = pdp_values(feat, evidence["model_sha256"])
    fig, ax = plt.subplots(figsize=(9, 5))
    if feat in CATEGORICAL:
        # Separate points avoid implying a continuous order between categories.
        positions = np.arange(len(grid))
        ax.scatter(positions, averages, color=BLUE, s=80)
        ax.set_xticks(positions)
        ax.set_xticklabels([OPTIONS[feat].get(v, str(v)) for v in grid], rotation=20, ha="right")
    else:
        ax.plot(grid, averages, color=BLUE, linewidth=2.5)
    ax.set_xlabel(label(feat))
    ax.set_ylabel(t("Average predicted probability of disease present", "Partial dependence: P(disease present)"))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.grid(False, axis="x")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    chart(fig)
    st.write(
        t(
            "This describes the model’s behaviour, not what would happen if someone changed a measurement. Related measurements can produce unrealistic combinations in this calculation. Numerical curves show the middle 90% of observed training values; vessel counts use observed whole numbers.",
            "PDPs are descriptive, not causal. Correlated predictors can create off-distribution combinations. Continuous grids span training percentiles 5–95; categorical and vessel-count grids use observed training values. Probabilities have not been externally calibrated.",
        )
    )
    st.subheader(t("What to keep in mind", "Limitations"))
    st.markdown(
        t(
            """- These are **303 historical records from one cohort**, not a representative sample of everyone today.
- A small final test set means scores may change with different records.
- The model classifies **recorded disease status**, not future disease risk.
- Some inputs require medical tests. Replacement values cannot recover missing measurements.
- SHAP explains model behaviour, not what causes disease.
- We have not established equally good performance across demographic groups.
- Independent data, probability checks and clinical evaluation would be needed before considering real-world use.""",
            """- Small historical Cleveland cohort; limited external validity.
- Small held-out test set and no external validation.
- Outcome is recorded disease presence, not prospective risk.
- Clinical input requirements and imputation limit interpretation.
- Interventional SHAP does not model predictor correlations or causality.
- No calibration study, subgroup fairness assessment or clinical validation.
- Future work: external validation, calibration and subgroup evaluation.""",
        )
    )
    st.write(
        t(
            "Built from the professor’s examples for saving a model and creating an interactive app.",
            "Adapted from the professor-provided Streamlit1 serialization workflow and Streamlit2 EDA/preprocessing/evaluation/prediction structure.",
        )
    )
    st.markdown(
        "[UCI dataset and attribution](https://archive.ics.uci.edu/dataset/45/heart+disease) · [Dataset DOI](https://doi.org/10.24432/C52P4X)"
    )
