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
    page_title="Heart Disease Explorer", page_icon="🫀", layout="wide"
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
st.title("Heart Disease Explorer")
st.markdown("### Cardiovascular Risk Assessment using SHAP Explanations")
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


def notes(simple, technical):
    """Keep each explanation together as a short list in the selected language."""
    st.markdown("\n".join("- " + line for line in t(simple, technical)))

if page == "EDA":
    st.header(t("Explore the records", "Explore the cohort"))
    notes(
        [
            "Choose which records to explore. The charts and counts update together.",
            "The fitted model and its evaluation stay the same.",
        ],
        [
            "The partition filter updates descriptive summaries and plots only.",
            "Model parameters and evaluation metrics remain fixed.",
        ],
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
    notes(
        [
            "Values near **+1** mean the two measurements tend to rise together. Near **−1**, they tend to move in opposite directions.",
            "A value near **0** means little straight-line association. The chart cannot establish cause and effect.",
        ],
        [
            "Pearson correlation ranges from **−1** to **+1**. The sign indicates direction and the magnitude indicates linear association.",
            "Near-zero correlation can hide nonlinear patterns. Correlation alone cannot establish causality.",
        ],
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
            """1. Group the original results into **disease absent** (0) and **disease present** (1–4).
2. Set aside **20%** of the records for a final check, keeping a similar share of disease cases in each set.
3. Learn replacements from training records only. Use the middle value for numbers and the most common choice for categories.
4. Give each category its own yes/no column so the model can distinguish the choices.
5. Put numbers on comparable scales for logistic regression. Random forest can use the original scales.
6. Save these steps with the model so new records receive the same preparation.""",
            """1. Binarize the UCI outcome (0 = absent, 1–4 = present).
2. Reserve a stratified 20% test set.
3. Fit median and mode imputers within training folds to prevent validation leakage.
4. One-hot encode categorical features using the UCI codebook.
5. Standardize numeric inputs for logistic regression only.
6. Save the fitted preprocessing and classification pipeline together.""",
        )
    )
    notes(
        [
            "Vessel count (**ca**) measures how many vessels were visible. We treat it as a number.",
            "Learning replacements only from training records keeps the final check independent.",
        ],
        [
            "Treat **ca** as a numeric count with median imputation and model-specific scaling.",
            "Exclude test observations from fitting all preprocessing steps.",
        ],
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
    notes(
        [
            "The preview applies the saved preparation steps to the selected record.",
            "Choosing another record leaves the model unchanged.",
        ],
        [
            "The preview uses the fitted preprocessing pipeline, including any model-specific scaling.",
            "Changing rows calls transform without refitting.",
        ],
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
    notes(
        [
            "We compared two models using the same five groups of training records.",
            "Each group took a turn as the check while the model learned from the other four.",
            "We chose the model with the highest average ranking score and saved the test records for the final check.",
        ],
        [
            "Compare both candidates on identical five-fold splits of the training set.",
            "Select the highest mean validation ROC-AUC.",
            "Reserve the held-out test set for final evaluation.",
        ],
    )
    st.subheader(t("What does ROC-AUC tell us?", "Primary selection metric: ROC-AUC"))
    notes(
        [
            "Imagine picking one record with disease and one without. How often does the model give the higher score to the record with disease? A tie counts as half.",
            "**0.5** is chance-level ranking. **1.0** means every pair is ranked correctly.",
            "This lets us compare models before choosing a cutoff for a yes/no answer.",
        ],
        [
            "ROC-AUC measures discrimination across thresholds. It estimates the proportion of positive–negative pairs correctly ordered, with half credit for ties.",
            "**0.5** indicates chance discrimination and **1.0** perfect separation. ROC-AUC does not measure probability calibration.",
        ],
    )
    st.write(
        "**" + t("Model chosen: ", "Selected model: ") + evidence["selected_model"]
    )
    st.subheader(
        t(
            "1 · Compare the models across five checks",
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
    notes(
        [
            "Each column shows an average across five checks, except **SD**, which shows how much the ranking score varied.",
            "A smaller SD means more consistent scores across these checks. A small lead may disappear on other records.",
        ],
        [
            "Report fold means and the sample standard deviation of ROC-AUC.",
            "Fold SD describes dispersion. It cannot serve as a confidence interval or establish superiority.",
        ],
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
    notes(
        [
            f"The model learned from **{evidence['train_rows']} records**. We checked it on **{evidence['test_rows']} separate records**.",
            "The final check asks how well the model identified recorded disease.",
        ],
        [
            f"Training n = {evidence['train_rows']}. Held-out test n = {evidence['test_rows']}.",
            "Positive class = recorded disease presence. Test records were excluded from selection.",
        ],
    )
    metric_names = {
        "accuracy": "Share of correct predictions",
        "precision": "Predicted cases confirmed",
        "recall": "Share of actual cases detected",
        "f1": "Balance of precision and recall (F1)",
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
    notes(
        [
            "**Accuracy** counts correct answers among all records.",
            "**Precision** asks how many predicted cases had disease. **Recall** asks how many actual cases the model detected.",
            "**F1** combines precision and recall. A low value for either pulls the score down.",
            "**ROC-AUC** measures how well the model ranks cases across possible cutoffs. F1 and ROC-AUC use a 0–1 scale.",
        ],
        [
            "**Accuracy** = (TP + TN) / total. **Precision** = TP / (TP + FP). **Recall** = TP / (TP + FN).",
            "**F1** is the harmonic mean of precision and recall. **ROC-AUC** summarizes discrimination across thresholds.",
            "Accuracy, precision and recall appear as percentages. F1 and ROC-AUC use a 0–1 scale.",
        ],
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
    notes(
        [
            f"**{tp}** cases correctly detected.",
            f"**{fn}** cases missed.",
            f"**{fp}** false alarms.",
            f"**{tn}** records correctly identified as disease absent.",
        ],
        [
            f"**True positives (TP)** {tp}",
            f"**False negatives (FN)** {fn}",
            f"**False positives (FP)** {fp}",
            f"**True negatives (TN)** {tn}",
        ],
    )
    notes(
        [
            "The model uses its usual cutoff of about **50%** to decide whether to flag a case.",
            "We left this cutoff unchanged during the final check.",
        ],
        [
            "The saved classifier uses its default decision rule (approximately 0.5 probability).",
            "No threshold tuning used test outcomes.",
        ],
    )

elif page == "Live Prediction":
    st.header(t("Try a prediction", "Live prediction"))
    notes(
        [
            "The starting values come from training records and form an example profile. Some measurements require clinical tests.",
            "Input limits reflect the range in this dataset. They do not define healthy values.",
            "For missing information, tick **Measurement unavailable** or choose **Unknown**. The model fills the gap using a value learned during training.",
        ],
        [
            "The 13 defaults combine training medians and modes into a synthetic profile.",
            "Numeric bounds reflect observed cohort ranges and have no clinical interpretation.",
            "**Measurement unavailable** and **Unknown** pass missing values to the fitted imputer.",
        ],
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
                "Probability calibration and clinical validity have not been assessed.",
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
                "Explain with correlated measurements",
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
            notes(
                [
                    "This view explains the probability shown above. It starts from the model’s average predicted probability over the background dataset.",
                    "Each measurement adds or subtracts **percentage points**. Together these changes lead to the displayed probability.",
                    "SHAP estimates these changes directly on the probability scale and treats measurements independently.",
                ],
                [
                    "Permutation SHAP explains disease-present predict_proba with independent masking and an identity link.",
                    "The background dataset contains the training rows. The baseline is the mean predicted probability E[P].",
                    "Estimate contributions for 13 original features after imputation using 32 paired permutation cycles (seed 42). Verify the sum against the prediction.",
                    "The contributions are calculated directly in probability space. Applying a sigmoid to individual log-odds contributions would give a different result.",
                ],
            )
        elif method == "standard":
            notes(
                [
                    "Start with the average model score over the background dataset.",
                    "Standard SHAP considers each input separately when sharing credit, even when measurements tend to vary together.",
                    "The score uses **log-odds**. The model converts the final score to the probability shown above.",
                ],
                [
                    "Interventional SHAP uses independent masking with the background dataset.",
                    "For logistic regression, multiply each encoded deviation from its background mean by its coefficient.",
                    "Sum encoded contributions by source feature to explain the log-odds score.",
                ],
            )
        else:
            notes(
                [
                    "Measurements that tend to vary together can share credit for the model score.",
                    "A contribution may change size or direction compared with standard SHAP. The units are still **log-odds**.",
                    "This method approximates relationships in the background dataset. Categories and missing values make that approximation less certain.",
                ],
                [
                    "Correlation-dependent LinearExplainer uses an Impute masker with background means and covariances (2,000 permutations, seed 42).",
                    "Correlated inputs can share log-odds contributions, even for zero coefficients.",
                    "The Gaussian approximation is limited for imputed and one-hot inputs. SHAP handles singular covariance internally.",
                    "Encoded contributions are grouped after estimation, which differs from conditioning directly on the 13 original features.",
                ],
            )
        st.write(t(
            "**The prediction stays the same in all three views.** The arrows explain the model’s answer. They cannot tell us what caused disease.",
            "**The fitted prediction is invariant across methods.** Attribution depends on the output scale and masking assumptions. No causal effect is estimated.",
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
            notes(
                [
                    "**E[f(X)]** is the average prediction over the background dataset. **f(x)** is the prediction for this profile.",
                    "Red arrows add percentage points. Blue arrows subtract them. For example, +5 moves 40% to 45%.",
                ],
                [
                    "The endpoints show probabilities as percentages. Arrows show percentage-point contributions.",
                    "E[P] + ΣSHAP = P(disease present) before rounding. E[P] averages predictions over the background dataset.",
                ],
            )
            st.write(t(
                f"**Starting probability: {result['base']:.1%}** → combined contribution **{contributions.sum() * 100:+.1f} percentage points** → **your prediction: {total:.1%}**.",
                f"E[P] = {result['base']:.6f}; ΣSHAP = {contributions.sum():+.6f}; P = {total:.6f}. Additivity verified before display.",
            ))
        else:
            notes(
                [
                    "Start at **E[f(X)]**, the average score over the background dataset.",
                    "Red arrows raise the score and blue arrows lower it. **f(x)** is the final score in log-odds.",
                    "The probability appears above the chart.",
                ],
                [
                    "E[f(X)] + Σ grouped SHAP = f(x) on the logistic log-odds scale.",
                    "The sigmoid of f(x) gives the disease-present probability. Missing inputs use fitted replacements.",
                ],
            )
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
            "What the model can and cannot tell us",
            "Insights & limitations",
        )
    )
    gap = comparison.iloc[0].roc_auc_mean - comparison.iloc[1].roc_auc_mean
    notes(
        [
            f"**{evidence['selected_model']}** earned the highest average score for ranking records with disease above those without it.",
            f"Its average ranking score was **{gap:.3f} points higher** than the next model’s on a 0–1 scale. The lead could change with new records.",
        ],
        [
            f"**{evidence['selected_model']}** achieved the highest mean validation ROC-AUC.",
            f"The difference of **{gap:.3f} ROC-AUC points** does not establish statistical superiority.",
        ],
    )
    st.subheader(
        t("How measurements influenced individual predictions", "Probability SHAP beeswarm summary")
    )
    st.write(t(
        "This chart shows which measurements mattered most across the test records and how each one contributed to the predicted probability of heart disease.",
        "The beeswarm ranks global feature importance and shows individual probability SHAP contributions on the held-out test set.",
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
    notes(
        [
            "**Top to bottom** · Measurements with the largest average contributions, ignoring direction, appear first.",
            f"**Each dot** · One patient record on that row, drawn from **{len(records)} test records**.",
            "**Horizontal axis** · Distance from zero shows the size of the contribution in percentage points. **Right (+)** raises the predicted probability. **Left (−)** lowers it.",
            "**Pink/red** means a higher value or code. **Blue** means a lower one. **Grey** marks missing values.",
            "Category numbers label choices. A higher code does not imply more severe disease.",
        ],
        [
            f"**Ranking** · Descending mean absolute probability SHAP across {len(records)} held-out observations.",
            "**Dots** · One contribution per observation per original feature, estimated by permutation with independent masking against the background dataset.",
            "**X-axis** · SHAP × 100 in percentage points. Positive values (right) raise predicted probability and negative values (left) lower it.",
            "**Colour** · Blue to pink/red encodes low to high raw values or UCI codes. Grey indicates missingness. Nominal codes have no severity ordering.",
            "Independent masking does not account for dependence between inputs. Contributions describe the fitted model and cannot establish causation.",
        ],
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
    # Use the same contributions and ordering as the beeswarm. All numbers
    # refresh with the saved explanations, including after a model change.
    feature = st.session_state["summary_measurement"]
    index = FEATURES.index(feature)
    rank = ordered_features.index(feature) + 1
    raw = records[feature].to_numpy(dtype=float)
    known = np.isfinite(raw)
    contributions = shap_values[:, index]
    st.subheader(label(feature))
    span = f"{contributions.min():+.2f} to {contributions.max():+.2f}"
    st.markdown(t(
        f"**Ranked {rank} of {len(FEATURES)}** by average contribution size · **Range** {span} percentage points",
        f"**Rank {rank}/{len(FEATURES)}** · Mean absolute SHAP **{importance[index]:.2f}** · Range **{span}** (percentage points)",
    ))

    # Keep named categories separate. In particular, chest pain codes
    # do not describe a progression in severity. Show each vessel count.
    groups = []
    if feature in CATEGORICAL:
        for code, name in OPTIONS[feature].items():
            groups.append((t(name, f"{name} (code {code})"), raw == code))
    elif known.any():
        q1, q3 = np.quantile(raw[known], [0.25, 0.75])
        if feature == "ca" or q1 == q3:
            for value in np.unique(raw[known]):
                name = f"{value:g}"
                if feature == "ca":
                    name += " vessel" if value == 1 else " vessels"
                groups.append((name, raw == value))
        else:
            groups = [
                (t(f"Lower values (≤ {q1:g})", f"≤ Q1 ({q1:g})"), raw <= q1),
                (t(f"Higher values (≥ {q3:g})", f"≥ Q3 ({q3:g})"), raw >= q3),
            ]

    # Choose a meaningful comparison for each measurement. Describe the
    # direction from the saved means, even if a later model reverses it.
    focus = {
        "age": ("Age", "Age"),
        "sex": ("Recorded sex", "Sex"),
        "cp": ("Chest pain type", "Chest pain category"),
        "trestbps": ("Resting blood pressure", "Resting BP"),
        "chol": ("Cholesterol", "Serum cholesterol"),
        "fbs": ("The blood sugar indicator", "Fasting glucose indicator"),
        "restecg": ("The resting heart tracing", "Resting ECG"),
        "thalach": ("Maximum heart rate", "Peak heart rate"),
        "exang": ("Chest pain during exercise", "Exercise-induced angina"),
        "oldpeak": ("The ST change during exercise", "ST depression"),
        "slope": ("The shape of the ST segment", "Peak ST slope"),
        "ca": ("Vessel count", "Fluoroscopic vessel count"),
        "thal": ("The stress-test result", "Thallium test result"),
    }
    subject = t(*focus[feature])
    observed = [(name, float(contributions[mask].mean())) for name, mask in groups if mask.any()]
    if len(observed) >= 2:
        low_name, low_mean = min(observed, key=lambda item: item[1])
        high_name, high_mean = max(observed, key=lambda item: item[1])
        # Compare mean contributions, never disease rates or individual outcomes.
        if high_mean - low_mean < 0.01:
            takeaway = t("The groups shown had nearly identical average contributions.",
                         "Group mean SHAP values differed by less than 0.01 percentage points.")
        elif low_mean < 0 < high_mean:
            takeaway = t(
                f"{subject} raised the prediction on average for **{high_name}** and lowered it for **{low_name}**.",
                f"{subject} had the highest mean SHAP for **{high_name}** ({high_mean:+.2f}) and the lowest for **{low_name}** ({low_mean:+.2f} percentage points).",
            )
        else:
            takeaway = t(
                f"{subject} contributed **{high_mean - low_mean:.2f} percentage points** more on average for **{high_name}** than for **{low_name}**.",
                f"Mean SHAP difference for {subject} (**{high_name}** minus **{low_name}**) = {high_mean - low_mean:+.2f} percentage points.",
            )
        # For the two headline features, check the full pattern before describing it.
        if feature == "ca" and len(observed) > 1 and all(
            later[1] > earlier[1] for earlier, later in zip(observed, observed[1:])
        ):
            takeaway = t(
                "Average contributions rose with each additional visible vessel. "
                f"The shift went from **{low_mean:+.2f}** for **{low_name}** to **{high_mean:+.2f} percentage points** for **{high_name}**.",
                f"Mean SHAP increased monotonically across observed counts, from **{low_mean:+.2f}** to **{high_mean:+.2f} percentage points**.",
            )
        if feature == "cp" and (raw == 4).any() and len(observed) == 4:
            means = {code: contributions[raw == code].mean() for code in OPTIONS[feature]}
            if means[4] > 0 and all(means[k] < 0 for k in (1, 2, 3)):
                takeaway = t(
                    f"The **asymptomatic** category added **{means[4]:.2f} percentage points** on average. "
                    "Each of the other three chest pain types lowered the prediction on average.",
                    f"Mean SHAP was **{means[4]:+.2f} percentage points** for asymptomatic records (code 4) and negative for each of codes 1–3.",
                )
        st.write(takeaway)

    # Explain the particular comparison visible on each row without inferring causes.
    guides = {
        "age": ("Compare the younger and older records here. This pattern cannot tell us how one person’s health changes with age.", "The age contrast is cross-sectional. It cannot estimate a within-person ageing effect."),
        "sex": ("These contributions alone cannot tell us whether the model makes more errors for one sex.", "Sex attributions do not measure subgroup error rates."),
        "cp": ("Asymptomatic means no chest pain was reported. Compare it with each named pain type below.", "Compare asymptomatic (code 4) with each observed symptom category separately."),
        "trestbps": ("The cutoffs below come from this sample. They are not blood pressure targets.", "The resting BP groups use empirical quartiles, without clinical thresholds."),
        "chol": ("The dots show how cholesterol contributed alongside other measurements for each record.", "The cholesterol contrast summarizes contributions across profiles with different covariates."),
        "fbs": ("Yes groups all readings above 120 mg/dL together. The model cannot tell how far above that mark they were.", "The binary threshold discards variation within each glucose group."),
        "restecg": ("Compare each tracing with the normal group. Check how many records support each average.", "ECG findings are nominal categories. Small cell counts limit comparison with normal ECGs."),
        "thalach": ("These groups describe the highest heart rate reached during exercise, separate from the resting measurements.", "The contrast uses observed peak exercise heart rates across test records."),
        "exang": ("Compare records with and without chest pain during exercise. The separate chest pain type row answers a different question.", "Exercise-induced angina is a binary feature distinct from chest pain type."),
        "oldpeak": ("Compare small and large ST changes. The dots show how much the model’s response varied across records.", "Compare the tails of exercise-induced ST depression using the reported quartile cutoffs."),
        "slope": ("Compare the flat slope with both upward and downward slopes. The codes describe shapes.", "Compare flat, upsloping and downsloping categories separately. Codes do not measure slope magnitude."),
        "ca": ("Compare zero visible vessels with each higher count. The averages show how much each count shifted the model’s answer.", "Group by observed vessel count to preserve the contrast between zero and each positive count."),
        "thal": ("Compare the normal result with fixed and reversible defects separately.", "Contrast fixed and reversible defects separately against normal test results."),
    }
    st.write(t(*guides[feature]))
    st.markdown(t("**Average contribution by group**", "**Mean probability SHAP by group**"))
    for name, mask in groups:
        count = int(mask.sum())
        if count:
            mean = float(contributions[mask].mean())
            size = "1 record" if count == 1 else f"{count} records"
            st.markdown(t(
                f"- **{name}** ({size}) · **{mean:+.2f}** percentage points",
                f"- **{name}** (n = {count}) · **{mean:+.3f}** percentage points",
            ))
        else:
            st.write(t(f"{name} has no test records.", f"{name} (n = 0)."))
    if feature in NUMERIC and feature != "ca" and known.any() and q1 != q3:
        st.write(t("These groups cover the lowest and highest quarters, including ties. The range above includes the middle records too.",
                   "Group means include ties at Q1 and Q3. Rank and range use the full test set."))
    if (~known).any():
        missing = int((~known).sum())
        st.write(t(f"Missing values excluded from group averages: {missing}.",
                   f"Missing raw values excluded from subgroup means (n = {missing})."))
    if any(0 < mask.sum() < 5 for _, mask in groups):
        st.write(t("At least one average uses fewer than five records. A single record can heavily influence it.",
                   "At least one subgroup has n < 5. Interpret its mean cautiously."))
    st.write(t("These averages describe the model’s predictions. They cannot explain what caused disease.",
               "Mean contributions are descriptive. They estimate neither prevalence nor causal effects."))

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
    notes(
        [
            "We give every training record the same value for the selected measurement and keep its other values unchanged.",
            "We average the predicted probabilities, then repeat for the next value. The model stays fixed.",
        ],
        [
            "One-way brute-force partial dependence averages disease-present probabilities across training records at each grid value.",
            "The fitted pipeline stays fixed. Categories and vessel counts use discrete grids. Individual curves are hidden.",
        ],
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
    notes(
        [
            "**Horizontal line** · Average prediction across the original training records.",
            "**Vertical line** · Average measurement after filling gaps. Only numbers have this line.",
            "The bars show where values occur in the training data. Some combinations may be unusual, so the curve cannot tell us what changing a measurement would do to a person.",
        ],
        [
            "The horizontal reference gives the mean training prediction. The vertical reference gives the imputed numeric mean and is omitted for categories.",
            "The histogram shows the marginal input distribution. Correlated predictors can produce unrealistic combinations during averaging, limiting causal interpretation.",
        ],
    )
    st.subheader(t("What to keep in mind", "Limitations"))
    st.markdown(
        t(
            """- **303 historical records** from Cleveland may differ from people seen elsewhere or today.
- The final check used a small sample. We have no independent dataset to confirm the results.
- The model estimates recorded disease presence. It cannot predict future disease or provide a diagnosis.
- Some inputs require clinical tests. A replacement value cannot recover an unknown measurement.
- SHAP explains predictions. It cannot identify causes of disease.
- We have yet to check probability accuracy and compare error rates across demographic groups.""",
            """- Historical Cleveland cohort (n = 303) with limited representativeness.
- Small held-out sample and no external validation.
- Binary recorded disease status with no prospective time horizon.
- Clinical input requirements and imputation limit interpretation.
- Independent masking ignores dependence. Correlation-aware SHAP approximates it. Neither establishes causality.
- Calibration, subgroup performance and clinical validity remain unevaluated.""",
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
