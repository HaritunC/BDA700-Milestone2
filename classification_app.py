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
from explanations import make_explainer, explain_rows, explain_probability_rows

ROOT = Path(__file__).resolve().parent
BLUE, LIGHT_BLUE, ORANGE = "#6EA8E0", "#A6CAED", "#E7AB72"
BG, PANEL, TEXT = "#14181F", "#252A32", "#F0F3F7"
st.set_page_config(
    page_title="Beyond prediction: Cardiovascular Risk Assessment using SHAP Explanations", page_icon="🫀", layout="wide"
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
def load_explainer(expected_hash, method="standard"):
    model = load_model(expected_hash)
    with np.load(ROOT / "results/shap_background.npz") as saved:
        background = saved["data"].copy()

    return make_explainer(model, background, method=method)


@st.cache_data(max_entries=64, show_spinner=False)
def local_explanation(expected_hash, method, profile):
    """Cache by model, method and entered values, independent of UI language."""
    model = load_model(expected_hash)
    rows = pd.DataFrame([[np.nan if value is None else value for value in profile]], columns=FEATURES)
    if method == "probability":
        data = load_evidence()[0]
        training = data.loc[data.partition == "train", FEATURES]
        values, bases = explain_probability_rows(model, training, rows)
        return values, bases, "probability"
    explainer, units = load_explainer(expected_hash, method)
    values, bases = explain_rows(model, explainer, units, rows)
    return values, bases, units


@st.cache_data(show_spinner=False)
def load_probability_summary(expected_hash):
    """Read and verify the precomputed probability explanations."""
    meta = json.loads((ROOT / "results/shap_probability_metadata.json").read_text())
    path = ROOT / "results/shap_probability_values.csv"
    if meta["model_sha256"] != expected_hash:
        raise ValueError("Probability SHAP belongs to a different model. Regenerate Section 8 explanations.")
    if meta["data_sha256"] != hashlib.sha256((ROOT / "data/cleveland.csv").read_text().encode("utf-8")).hexdigest():
        raise ValueError("Probability SHAP and data differ. Regenerate Section 8 explanations.")
    if meta["values_sha256"] != hashlib.sha256(path.read_text().encode("utf-8")).hexdigest():
        raise ValueError("Probability SHAP values do not match their metadata.")
    if meta["units"] != "probability" or meta["features"] != FEATURES:
        raise ValueError("Unexpected probability SHAP units or feature order.")
    values = pd.read_csv(path)
    data = load_evidence()[0]
    expected_rows = data.index[data.partition == "test"].to_numpy()
    np.testing.assert_array_equal(values["row_index"].to_numpy(), expected_rows)
    np.testing.assert_allclose(
        values["base_value"] + values[FEATURES].sum(axis=1),
        values["predicted_probability"], atol=1e-8,
    )
    return values, meta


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
    "results/shap_probability_values.csv",
    "results/shap_probability_metadata.json",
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
st.title("Beyond Prediction")
st.markdown("### Exploring Heart Disease Predictions with SHAP Explanations")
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
st.sidebar.markdown(
    f'<p style="font-size: 22px; font-weight: 600;">'
    f'{evidence["selected_model"]}'
    '</p>',
    unsafe_allow_html=True,
)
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

    inputs = {}

    for start in range(0, len(FEATURES), 3):
        cols = st.columns(3)

        for col, feature in zip(cols, FEATURES[start:start + 3]):
            with col:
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
                    # Read the checkbox state before rendering the input.
                    unknown = st.session_state.get(
                        "unknown_" + feature, False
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

                    unknown = st.checkbox(
                        "Measurement unavailable",
                        key="unknown_" + feature,
                        on_change=toggle_unknown,
                        args=(feature,),
                    )

                    inputs[feature] = (
                        np.nan if unknown or value is None else value
                    )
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
            st.session_state["prediction"] = {
                "class": int(model.predict(row)[0]),
                "probability": float(
                    model.predict_proba(row)[0, list(model.classes_).index(1)]
                ),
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
        # Three buttons drive ONE waterfall; the percentage view is the default.
        method_labels = {
            "probability": t(
                "Explain the probability (%)",
                "Probability SHAP",
            ),
            "standard": t(
                "Explain the model score",
                "Standard SHAP (log-odds)",
            ),
            "correlation": t(
                "Account for related measurements",
                "Correlation-aware SHAP (log-odds)",
            ),
        }

        methods = ["probability", "standard"]
        if hasattr(model.named_steps["classifier"], "coef_"):
            methods.append("correlation")

        if st.session_state.get("waterfall_method") not in methods:
            st.session_state["waterfall_method"] = "probability"

        def choose_waterfall_method(value):
            st.session_state["waterfall_method"] = value

        for column, option in zip(st.columns(len(methods)), methods):
            column.button(
                method_labels[option],
                key="waterfall_button_" + option,
                type=(
                    "primary"
                    if st.session_state["waterfall_method"] == option
                    else "secondary"
                ),
                use_container_width=True,
                on_click=choose_waterfall_method,
                args=(option,),
            )

        method = st.session_state["waterfall_method"]
        if method == "probability":
            st.write(t(
                "This view explains the probability shown above. It starts from the model’s average predicted probability across training records, then adds or subtracts each measurement’s contribution in percentage points to reach your prediction.",
                "Permutation SHAP explains disease-present predict_proba with an identity link and independent masking over the 13 original, fitted-imputed features. All training rows form the background; 32 paired permutation cycles (seed 42) estimate the attributions. The sum is checked against the prediction.",
            ))
            st.write(t(
                "This explanation is recalculated on the probability scale, not converted from the log-odds bars. It does not account for relationships between measurements, and individual contributions are estimates.",
                "These are approximate original-feature probability attributions, not sigmoid-transformed log-odds SHAP. Their baseline is E[P], not sigmoid(E[log-odds]); original-feature masking also differs from aggregating encoded-feature attributions.",
            ))
        elif method == "standard":
            st.write(t(
                "Standard SHAP assigns credit without accounting for relationships between measurements. For this linear model, it reflects how each input contributes through the fitted model relative to the training baseline.",
                "Interventional SHAP uses independent masking against the training background. Linear contributions reflect coefficients multiplied by deviations from background means, then summed from encoded columns to the 13 source features.",
            ))
        else:
            st.write(t(
                "Correlation-aware SHAP allows measurements that tend to vary together to share credit. Contributions may change, or even switch direction, although the model’s prediction stays the same. This is an approximate alternative explanation, not a more accurate prediction.",
                "Correlation-dependent LinearExplainer with an Impute masker approximates conditional expectations using training means and covariances. Credit can be shared among correlated inputs, including inputs with zero model coefficients. The transform uses 2,000 sampled permutations (seed 42).",
            ))
            st.write(t(
                "This method simplifies relationships between measurements. Category codes and missing-value replacements make that approximation imperfect, so interpret it as another view of the model.",
                "The conditional calculation assumes a multivariate Gaussian distribution. Imputed and one-hot features violate that assumption; one-hot covariance is singular and handled internally by SHAP. Summing encoded attributions is not a separately computed conditional game over original features.",
            ))
        st.write(t(
            "Switching methods changes how credit is shared, not the prediction. Neither method identifies causes of disease.",
            "All views preserve the same fitted prediction and use training-only background records. Probability and log-odds views explain different scales. Attribution is descriptive, not causal.",
        ))
        with st.spinner(t("Preparing the explanation…", "Computing SHAP attributions…")):
            profile = tuple(None if pd.isna(row.at[0, f]) else float(row.at[0, f]) for f in FEATURES)
            values, bases, units = local_explanation(evidence["model_sha256"], method, profile)
        # Keep method-specific explanation local; prediction state contains only
        # the unchanged class/probability and submitted-record signature.
        result = dict(result, values=values[0], base=float(bases[0]), units=units)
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
        # Show original category names and mark unavailable values explicitly.
        # The fitted imputer, not the missing marker, supplies the model input.
        display_values = []
        for feature in FEATURES:
            value = row.at[0, feature]
            if pd.isna(value):
                display_values.append(t("Unavailable (imputed)", "Missing (imputed)"))
            elif feature in CATEGORICAL:
                display_values.append(OPTIONS[feature][value])
            else:
                display_values.append(f"{value:g}")
        probability_view = units == "probability"
        scale = 100.0 if probability_view else 1.0
        explanation = shap.Explanation(
            values=result["values"] * scale, base_values=result["base"] * scale,
            data=np.asarray(display_values, dtype=object),
            feature_names=[label(feature) for feature in FEATURES],
        )
        shap.plots.waterfall(explanation, max_display=14, show=False)
        fig = plt.gcf()
        fig.set_size_inches(11, 7)
        ax = fig.axes[0]
        ax.set_title(method_labels[method], pad=40)
        ax.set_xlabel(
            t(
                "Predicted probability (%) · arrows show percentage-point changes" if probability_view else "Contributions on the model’s internal scale (log-odds)",
                "Probability (%) / SHAP contributions (percentage points)" if probability_view else "Model output and SHAP contributions (" + units + ")",
            ),
            labelpad=35,
        )
        if probability_view:
            ax.xaxis.set_major_formatter(PercentFormatter(100))
        # Waterfall creates twin axes for baseline/output labels. Keep text
        # readable on the application's dark theme without changing its data.
        for plot_ax in fig.axes:
            plot_ax.tick_params(colors=TEXT)
            for text in plot_ax.texts:
                if isinstance(text.get_color(), str) and text.get_color() in ["#999999", "gray", "grey", "black", "#000000"]:
                    text.set_color(TEXT)
        for plot_ax in fig.axes:
            plot_ax.grid(False)

            # Remove SHAP's dotted guides; keep the dashed baseline/output lines.
            for line in plot_ax.lines:
                if line.get_linestyle() == ":":
                    line.set_visible(False)
        fig.tight_layout()
        chart(fig)
        total = result["base"] + float(contributions.sum())
        if probability_view:
            st.write(t(
                "Red arrows add percentage points; blue arrows subtract them. E[f(X)] is the average model prediction for training records, and f(x) is your predicted probability. For example, +5 means five percentage points—not a 5% relative increase.",
                "Waterfall values are scaled by 100: endpoints are probabilities in percent and arrows are percentage-point attributions. E[P] + Σ probability SHAP = P(disease present). Display rounding can produce small apparent discrepancies.",
            ))
            st.write(t(
                f"**Starting probability: {result['base']:.1%}** → combined contribution **{contributions.sum() * 100:+.1f} percentage points** → **your prediction: {total:.1%}**.",
                f"E[P] = {result['base']:.6f}; ΣSHAP = {contributions.sum():+.6f}; P = {total:.6f}. Additivity verified before display.",
            ))
        else:
            st.write(t(
                "Start at E[f(X)], the model’s baseline score. Red arrows increase the score toward disease present; blue arrows decrease it toward absent. Together they reach f(x), the score for your inputs. These contributions are log-odds, not percentage-point changes. The probability is displayed above.",
                "E[f(X)] + Σ grouped SHAP = f(x). For logistic regression these quantities are log-odds; sigmoid(f(x)) recovers disease-present probability. Feature values display submitted values; missing inputs use the fitted imputer.",
            ))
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
            f"{evidence['selected_model']} had the highest average score for ranking records with disease above those without disease. "
            f"Its score was **{gap:.3f} points higher** than the next model’s on a **0–1 scale**, where higher is better. "
            "This small lead in our validation checks does not prove it will perform better on new records.",
            f"{evidence['selected_model']} had the highest mean CV ROC-AUC. The gap was **{gap:.3f} ROC-AUC points**; this does not establish statistically significant superiority.",
        )
    )
    st.subheader(
        t("How measurements influenced individual predictions", "Probability SHAP beeswarm summary")
    )
    st.write(t(
        "This summary uses the same percentage explanation as the default Live Prediction waterfall. Each dot shows one measurement’s contribution to one test record’s predicted probability.",
        "Precomputed independent probability Permutation SHAP over held-out records; same original-feature masking, training background and per-record seed as the local probability view.",
    ))
    # Match each saved SHAP row to its original record before assigning colours.
    try:
        vals, probability_meta = load_probability_summary(evidence["model_sha256"])
    except (ValueError, KeyError, AssertionError) as exc:
        st.error(str(exc))
        st.stop()
    records = df.loc[vals["row_index"], FEATURES].copy()

    # Keep SHAP values and feature values in matching row and column order.
    # Save fractions; convert to percentage points once for plotting and summaries.
    shap_values = vals[FEATURES].to_numpy(dtype=float) * 100.0

    # Numeric values allow SHAP to colour the dots.
    X = records[FEATURES].astype(float).copy()
    X.columns = [label(feature) for feature in FEATURES]

    plt.figure(figsize=(11, 8))
    shap.summary_plot(
        shap_values,
        X,
        show=False,
        plot_type="dot",
        max_display=len(FEATURES),
        plot_size=(10, 6),
        axis_color=TEXT,
        color_bar_label=t(
            "Measurement value / category code",
            "Feature value / category code",
        ),
    )
    fig, ax = plt.gcf(), plt.gca()
    plt.gca().grid(False, axis="x")
    ax.set_xlabel(
        t(
            "Contribution to predicted probability (percentage points)",
            "Probability SHAP value (percentage points)",
        )
    )
    ax.tick_params(axis="both", labelsize=12)
    fig.tight_layout()
    chart(fig)
    st.subheader(t("How to read this chart", "Interpreting the SHAP summary"))
    st.write(t(
        f"The starting probability is **{probability_meta['base_value']:.1%}**, the model’s average prediction across training records. It is not the percentage of people with disease.",
        f"Baseline E[P] = {probability_meta['base_value']:.6f}, computed over {probability_meta['background_rows']} training records. Explained records: {probability_meta['explained_rows']}. This is mean predicted probability, not observed prevalence.",
    ))
    st.write(
        t(
            "Each dot shows how one measurement changes a test record’s predicted probability relative to the model’s baseline. A dot at +5 adds five percentage points; a dot at −3 subtracts three. For each record, its 13 contributions plus the baseline equal its predicted probability. Measurements with larger average contribution sizes appear higher in the chart.",
            "Each dot is an approximate original-feature probability SHAP attribution, displayed ×100. E[P] + ΣSHAP = predicted P for each held-out record. Features are ranked by mean absolute probability attribution. Attributions use 32 paired permutation cycles per record; additivity is verified before export.",
        )
    )
    st.write(
        t(
            "Blue means a lower measurement value or category code; pink/red means a higher one. Grey indicates a missing recorded value. Category codes are labels: higher codes do not necessarily mean more severe disease. Colours describe the input; left or right shows its contribution to the prediction.",
            "Colour encodes raw feature values or original UCI category codes; missing raw values are grey. Codes are not a common severity scale. Whole original features are masked together; colour is not the attribution sign.",
        )
    )
    st.write(
        t(
            "SHAP explains the model’s behaviour, not the causes of disease. Related measurements may receive different shares of credit under other explanation methods.",
            "Interventional SHAP uses a training-only background and independent masking; it does not model predictor correlations or establish causality.",
        )
    )

    st.subheader(t("Select a measurement to explain", "Explore a feature’s SHAP pattern"))
    # Persistent source-feature keys keep selection stable across language changes.
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-importance, kind="stable")
    ordered_features = [FEATURES[index] for index in order]
    if st.session_state.get("summary_measurement") not in FEATURES:
        st.session_state["summary_measurement"] = ordered_features[0]

    def select_summary_measurement(feature):
        st.session_state["summary_measurement"] = feature

    short_labels = {
        "age": "Age", "sex": "Sex", "cp": "Chest pain",
        "trestbps": "Blood pressure", "chol": "Cholesterol",
        "fbs": "Blood sugar", "restecg": "Resting ECG",
        "thalach": "Max. heart rate", "exang": "Exercise angina",
        "oldpeak": "ST depression", "slope": "ST slope",
        "ca": "Vessel count", "thal": "Stress-test result",
    }
     # Seven buttons per row.
    for start in range(0, len(ordered_features), 7):
        columns = st.columns(7)
        for column, feature in zip(columns, ordered_features[start:start + 7]):
            column.button(
                short_labels[feature],
                key="summary_button_" + feature,
                help=label(feature),
                type="primary" if st.session_state["summary_measurement"] == feature else "secondary",
                use_container_width=True,
                on_click=select_summary_measurement,
                args=(feature,),
            )
    st.write(t(
        "These patterns describe this model, not causes of disease. Numerical summaries compare the lowest and highest quarters of recorded values, including ties; category summaries use each named group. Averages can hide differences between individual records.",
        "Held-out probability SHAP: numeric groups use ≤ Q1 and ≥ Q3 (including ties); categorical groups use original codes. Missing raw values are excluded per feature. Means are in percentage points, not group disease prevalence or causal effects.",
    ))

    def describe_group(name, values):
        """Describe the selected feature's mean contribution, not a group rate."""
        mean = float(np.mean(values))  # already scaled to percentage points
        if abs(mean) < 0.05:
            sentence = t(
                "this measurement’s average contribution was less than 0.05 percentage points from zero",
                f"mean probability SHAP = {mean:+.3f} percentage points",
            )
        elif mean > 0:
            sentence = t(
                f"this measurement added **{mean:.1f} percentage points** to the predicted probability on average",
                f"mean probability SHAP = **{mean:+.3f} percentage points** (toward disease present)",
            )
        else:
            sentence = t(
                f"this measurement subtracted **{abs(mean):.1f} percentage points** from the predicted probability on average",
                f"mean probability SHAP = **{mean:+.3f} percentage points** (toward disease absent)",
            )
        return f"**{name}** ({len(values)} records): {sentence}."

    for index in [FEATURES.index(st.session_state["summary_measurement"])]:
        feature = FEATURES[index]
        raw = records[feature].to_numpy(dtype=float)
        contributions = shap_values[:, index]
        known = np.isfinite(raw)
        st.subheader(label(feature))
        if not plain:
            st.write(f"Mean absolute SHAP: {importance[index]:.3f} percentage points")
        if not known.any():
            st.write(t("No recorded values are available to describe this row.", "No non-missing raw values available."))
            continue
        if feature in CATEGORICAL:
            for code, category in OPTIONS[feature].items():
                mask = known & (raw == code)
                if mask.any():
                    st.markdown(describe_group(category, contributions[mask]))
                else:
                    st.write(t(f"{category}: no test records in this chart.", f"{category} (code {code}): n = 0."))
        else:
            q1, q3 = np.quantile(raw[known], [0.25, 0.75])
            if q1 == q3:
                # Sparse/discrete values may share quartile boundaries.
                # Exact-value groups avoid presenting overlapping low/high groups.
                for value in np.unique(raw[known]):
                    mask = known & (raw == value)
                    st.markdown(describe_group(f"{value:g}", contributions[mask]))
            else:
                low = contributions[known & (raw <= q1)]
                high = contributions[known & (raw >= q3)]
                st.markdown(describe_group(t(f"Lower values (≤ {q1:g})", f"Lower quartile (≤ {q1:g})"), low))
                st.markdown(describe_group(t(f"Higher values (≥ {q3:g})", f"Upper quartile (≥ {q3:g})"), high))
        missing = int((~known).sum())
        if missing:
            st.write(t(f"{missing} records had no recorded value and are not included in this description.", f"Excluded missing raw values: n = {missing}."))
    
    st.markdown(
        '<div style="height: 20px;"></div>',
        unsafe_allow_html=True,
    )
    st.subheader(
        t("How predictions change with a measurement", "Partial dependence plot (PDP)")
    )
    feat = st.selectbox(
        t("Measurement", "Feature"), FEATURES, format_func=label, key="shap_feature"
    )
    st.write(
        t(
            "This chart shows how the model’s average prediction changes across values of the selected measurement. At each point, we set that measurement to the same value for every training record, leave all other measurements unchanged, and average the predicted probabilities. The model is not retrained.",
            "One-way brute-force partial dependence of disease-present probability, averaged over training records using the saved preprocessing and classifier pipeline.",
        )
    )
    # Use training records for averaging; keep the fitted pipeline unchanged.
    X = df.loc[df["partition"].eq("train"), FEATURES].copy()
    categorical = feat in CATEGORICAL
    group = "categorical" if categorical else "numeric"
    fields = CATEGORICAL if categorical else NUMERIC
    imputer = model.named_steps["preprocess"].named_transformers_[group].named_steps["imputer"]
    # Filling the selected field with its fitted replacement avoids NaN bounds
    # and means inside SHAP. Other missing fields remain handled by the pipeline.
    X[feat] = X[feat].fillna(imputer.statistics_[fields.index(feat)])
    categories = np.sort(X[feat].unique()) if categorical else None
    if categorical:
        # SHAP uses evenly spaced grids. Map category codes to positions so it
        # evaluates only valid categories (including irregular codes such as thal).
        X[feat] = X[feat].map({value: i for i, value in enumerate(categories)})
    positive_class = list(model.classes_).index(1)

    def predict_disease_probability(rows):
        rows = pd.DataFrame(rows, columns=FEATURES).copy()
        if categorical:
            positions = rows[feat].to_numpy().round().astype(int)
            rows[feat] = categories[positions]
        return model.predict_proba(rows)[:, positive_class]

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.partial_dependence_plot(
        feat,
        predict_disease_probability,
        X,
        ice=False,
        model_expected_value=True,
        feature_expected_value=not categorical,
        show=False,
        hist=True,
        xmin=float(X[feat].min()),
        xmax=float(X[feat].max()),
        npoints=(len(categories) if categorical else
                 int(X[feat].max() - X[feat].min()) + 1 if feat == "ca" else 50),
        ax=ax,
    )
    # SHAP creates extra axes for the expected-value labels. Synchronize their
    # ranges with the main axes so reference labels remain aligned with lines.
    ax.set_ylim(0, 1)
    for extra in fig.axes[1:]:
        if extra.get_yticklabels():
            extra.set_ylim(0, 1)
            extra.set_yticklabels([t("Average model prediction", "E[f(X)]")])
        if extra.get_xticklabels() and extra.get_xlabel() == "":
            if len(extra.get_xticks()) == 1:
                extra.set_xlim(ax.get_xlim())
                extra.set_xticklabels([t("Average measurement", "E[X]")])
    if categorical:
        curve = ax.lines[0]
        curve.set_linestyle("None")
        curve.set_marker("o")
        curve.set_markersize(8)
        ax.set_xticks(np.arange(len(categories)))
        ax.set_xticklabels([OPTIONS[feat].get(v, str(v)) for v in categories], rotation=20, ha="right")
    for plot_ax in fig.axes:
        for bar in plot_ax.patches:
            bar.set_facecolor(ORANGE)
            bar.set_edgecolor(ORANGE)
            bar.set_alpha(0.55)
    ax.set_title(label(feat) + " and predicted disease presence", pad=35)
    ax.set_xlabel(label(feat))
    ax.set_ylabel(t("Average predicted probability of disease present", "Partial dependence: P(disease present)"))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(False, axis="x")
    ax.grid(False, axis="y")
    fig.tight_layout()
    chart(fig)
    st.write(
        t(
            "The horizontal dashed line is the model’s average prediction across training records. For numerical measurements, the vertical dashed line marks the average measurement (after filling missing values with the fitted replacement). Category codes have no meaningful average, so their vertical line is omitted. This describes the model, not what would happen if a person changed a measurement; related measurements can create unrealistic combinations.",
            "SHAP PDP with ICE disabled, model expectation shown, and feature expectation shown for numeric inputs only. Grids span training ranges; vessel counts and categories use discrete values. Correlated predictors can create off-distribution combinations. These are descriptive model probabilities, not causal effects or externally calibrated risk estimates.",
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
