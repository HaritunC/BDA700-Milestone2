"""Six-page Cleveland app, adapted from the instructor's two notebooks.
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
# Phase 2 styling. Keep the page settings before all Streamlit widgets.
from html import escape

BLUE, LIGHT_BLUE, ORANGE = "#72ADEA", "#A6CAED", "#FFAC70"
BG, PANEL, TEXT = "#101E26", "#162C35", "#F2F7F7"
st.set_page_config(
    page_title="Heart Disease Explorer", page_icon="🫀", layout="wide",
    initial_sidebar_state="auto",
)

# The logo stays in the project. A local data URI also works on Community Cloud.
image_data = base64.b64encode((ROOT / "Images" / "Logo V2.png").read_bytes()).decode()
st.markdown(
    """
<style>
:root {--sea:#72E1CB; --muted:#B1C7CB; --line:#304952; --rail:#0B151B;
       --body:"Segoe UI",Arial,sans-serif;}
.stApp {background:#101E26;color:#F2F7F7;font-family:var(--body)}
[data-testid="stHeader"] {background:#071016}
.brand {position:fixed;top:0;left:26px;display:flex;align-items:center;gap:12px;
  height:3.75rem;font:700 18px var(--body);color:#F2F7F7;z-index:999999;pointer-events:none}
.brand img {width:38px;height:38px;object-fit:contain}
[data-testid="stMainBlockContainer"] {padding:3.85rem 3.4vw 2rem;max-width:none}
[data-testid="stMarkdownContainer"] :is(p,li), [data-testid="stWidgetLabel"] p,
[data-testid="stExpander"] summary p {font:400 17px/1.55 var(--body);letter-spacing:.012em}
[data-testid="stMarkdownContainer"] :is(ul,ol) {margin-block:0 .35rem}
[data-testid="stMarkdownContainer"] li {margin:.15rem 0}
.stApp :is(input,button,select,textarea,[data-baseweb="select"],th,td) {font-family:var(--body)}
.stApp h2,.stApp h3,.stApp h1 {font-family:var(--body);line-height:1.2;letter-spacing:-.02em;padding:.25em 0}
.stApp h2 {font-size:36px}
.stApp h3 {font-size:28px}
[data-testid="stTable"] :is(td,th) {font-size:16px}
[data-testid="stCaptionContainer"] p {font-size:16px;color:var(--muted)}
.notice {margin-bottom:20px;background:var(--rail);border-left:4px solid var(--sea);padding:12px 17px;
 border-radius:6px;font:16px/1.5 var(--body)}
.kicker,.eyebrow {font:700 13px/1.4 var(--body);letter-spacing:.08em;text-transform:uppercase}
.kicker {color:var(--sea)}
/* The sidebar can scroll independently on shorter displays. */
[data-testid="stSidebar"],[data-testid="stSidebarContent"] {background:var(--rail)}
[data-testid="stSidebarUserContent"] {padding:0 24px 20px}
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {gap:16px}
.heart-title {font:700 36px/1.05 Georgia,"Times New Roman",serif;color:#F2F7F7}
.cad-intro {display:grid;grid-template-columns:1fr 1.05fr;align-items:center;gap:24px;line-height:1.5}
.cad-intro .notice {margin:12px 0 0}
.cad-definition {border-left:1px solid #3c5964;padding-left:24px;color:var(--muted)}
.cad-definition b,.cad-heading {color:#f3f7fa}
.cad-heading {font-size:18px;font-weight:650;margin-bottom:5px}
.cad-definition a {color:var(--sea);white-space:nowrap}
@media(max-width:1000px){.cad-intro{grid-template-columns:1fr;gap:12px}.cad-definition{border:none;padding:0}}
.subtitle {margin:10px 0 17px;font:16px/1.45 var(--body);color:var(--muted)}
.credits,.selected {border-top:1px solid var(--line);padding-top:16px;font:16px/1.41 var(--body)}
.credits strong {display:block;color:var(--sea);font-size:14px;margin-top:9px}
.credits strong:first-child {margin-top:0}
.eyebrow {color:var(--muted)}
.selected b {display:flex;justify-content:space-between;align-items:center;font-size:22px;line-height:1.3;margin:7px 0}
.selected b::after {content:"✓";color:var(--sea)}
.selected {margin-bottom:18px}
.selected a {font-size:15px;color:var(--muted);text-decoration:none}
.selected a:hover {text-decoration:underline}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    font:600 16px/1.4 var(--body);color:var(--muted)
}
/* Keep native radio inputs focusable for keyboard navigation. */
[data-testid="stSidebar"] [role="radiogroup"] {gap:4px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label {margin:0;padding:7px 10px;
 border-radius:6px;gap:0;align-items:center;cursor:pointer}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child {position:absolute;opacity:0;width:1px;height:1px}
[data-testid="stSidebar"] [role="radiogroup"] label>div:last-child {padding:0}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#162c35}
[data-testid="stSidebar"] label:has(input:focus-visible) {outline:2px solid var(--sea)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#143235;border-left:3px solid var(--sea)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {color:var(--sea);font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"]:has(label:nth-of-type(5)) {counter-reset:page}
[data-testid="stSidebar"] [role="radiogroup"]:has(label:nth-of-type(5)) label {width:100%}
[data-testid="stSidebar"] [role="radiogroup"]:has(label:nth-of-type(5)) label::before {
 counter-increment:page;content:counter(page,decimal-leading-zero);font:14px var(--body);color:var(--muted);width:34px}
[data-testid="stSidebar"] [role="radiogroup"]:not(:has(label:nth-of-type(3))) {background:#162C35;padding:3px;border-radius:7px;flex-wrap:nowrap}
[data-testid="stSidebar"] [role="radiogroup"]:not(:has(label:nth-of-type(3))) label {flex:1;justify-content:center;padding:5px}
[data-testid="stSidebar"] [role="radiogroup"]:not(:has(label:nth-of-type(3))) label p {font-size:15px}
[data-testid="stSidebar"] [role="radiogroup"]:not(:has(label:nth-of-type(3))) label:has(input:checked) {background:var(--sea);border:0}
[data-testid="stSidebar"] [role="radiogroup"]:not(:has(label:nth-of-type(3))) label:has(input:checked) p {color:var(--rail)}
[data-testid="stMetric"] {background:#162C35;border-top:3px solid var(--sea);padding:15px 20px;border-radius:8px}
[data-testid="stMetricLabel"] p {font:16px/1.4 var(--body);color:var(--muted);white-space:normal}
[data-testid="stMetricValue"] {font:700 40px/1.3 var(--body)}
[data-testid="stMain"] [data-testid="stColumn"]:nth-child(3) [data-testid="stMetricValue"] {color:var(--sea)}
@media(min-width:769px){
 /* Keep the logo strip flush with the full-width Streamlit header. */
 .brand {left:0;width:324px;box-sizing:border-box;padding-left:24px;background:#071016}
 [data-testid="stSidebar"] {min-width:324px!important;width:324px!important;max-width:324px!important;
   transform:none!important;margin-left:0!important;visibility:visible!important}
 [data-testid="stSidebarContent"] {visibility:visible!important}
 [data-testid="stSidebarCollapseButton"],[data-testid="stSidebarCollapsedControl"],
 [data-testid="stSidebarHeader"],[data-testid="stSidebar"] [data-testid="stSidebarResizer"] {display:none}
 [data-testid="stSidebarUserContent"] {padding-top:4.9rem}
}
@media(max-width:768px){
 .brand {left:50px;font-size:15px;gap:6px}
 .brand img {width:29px;height:29px}
 [data-testid="stMainBlockContainer"] {padding-inline:1rem}
 .stApp h2 {font-size:30px}
 .stApp h3 {font-size:23px}
}
@media(max-width:500px){.brand span {display:none}}
@media(min-width:769px) and (max-height:830px){
 [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {gap:10px}
 [data-testid="stSidebar"] [role="radiogroup"] label {padding-block:4px}
 .credits,.selected {padding-top:9px}
 .credits strong {margin-top:4px}
 .subtitle {margin-bottom:14px}
}
/* Align wrapped bullet text while leaving numbered steps and navigation alone. */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] ul {
    padding-inline-start: 1.85rem;
    margin-inline-start: 0;
    list-style-position: outside;
}
/* Limit only the dataset selector beside the EDA heading. */
[data-testid="stHorizontalBlock"]:has(h2) [data-testid="stSelectbox"] {
    max-width: 250px;
    margin-inline-start: auto;
}
/* Keep the dark header uninterrupted, including above the logo. */
[data-testid="stDecoration"] {display:none!important}

/* Keep the key beside the values wherever there is room for both. */
.corr-wrap {container-type:inline-size;max-width:1250px;margin:4px 0 26px}
.corr-layout {display:grid;grid-template-columns:minmax(0,1.85fr) minmax(280px,1fr);gap:26px}
.corr-scroll {overflow-x:auto}
.stApp .corr-wrap table {border:0;border-collapse:separate;border-spacing:4px;
 width:100%;table-layout:fixed;min-width:505px;margin:0;font-variant-numeric:tabular-nums}
.stApp .corr-wrap :is(td,th) {border:0;padding:4px 1px;text-align:center;
 color:#F2F7F7;font:600 clamp(14px,1.6cqw,18px)/1.2 var(--body)}
.stApp .corr-wrap td {height:clamp(42px,4.8cqw,60px);border-radius:5px}
.stApp .corr-wrap th {font-size:clamp(13px,1.45cqw,16px);color:var(--muted);background:transparent}
.stApp .corr-wrap tbody th {text-align:left}
.corr-key {align-self:start;background:#162C35;padding:18px 20px;border-radius:9px}
.corr-key strong {font:600 20px var(--body)}
.corr-entry {display:grid;grid-template-columns:76px 1fr;gap:8px;align-items:baseline;
 border-top:1px solid #304952;padding:10px 0;font:16px/1.35 var(--body)}
.corr-entry:first-of-type {margin-top:12px}
.corr-entry b {color:var(--sea)}
.corr-scale {margin:16px 4px 0}
.corr-ramp {height:10px;border-radius:6px}
.corr-axis {display:flex;justify-content:space-between;color:var(--muted);margin-top:6px;font:15px var(--body)}
/* Align the key with the first coloured row. Include both 4px table gaps. */
@container (width > 840px) {
 .stApp .corr-wrap thead th {box-sizing:border-box;height:28px;padding-block:0}
 .corr-key {margin-top:36px}
}
@container (max-width:840px) {
 .corr-layout {grid-template-columns:100%;gap:16px}
 .corr-key {padding:14px}
}
@container (max-width:620px) {
 .corr-axis {font-size:13px}
 .stApp .corr-wrap table {border-spacing:2px}
}
/* Live prediction only. Keyed containers isolate these rules from the EDA page. */
.st-key-profile .stVerticalBlock {gap:.7rem}
.st-key-profile [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-measures_"]) {
    background:var(--card,#162C35);border:1px solid #294651;
    border-radius:10px;
}
.st-key-profile .group-title {
    font:650 20px/1.28 var(--body);border-bottom:1px solid var(--line);
    padding-bottom:12px;margin-bottom:16px;
}
.group-title span {font-size:15px;color:var(--sea);margin-right:10px}
.st-key-profile [data-testid="stWidgetLabel"] p {font:600 16px/1.35 var(--body)}
.st-key-profile [data-testid="stCheckbox"] p {font:14px/1.35 var(--body);color:var(--muted)}
.st-key-profile [data-testid="stCheckbox"] {margin-top:-6px}
.st-key-profile [data-baseweb="select"]>div,
.st-key-profile [data-baseweb="input"] {background:#0E2029;border-color:#40616C}
/* Streamlit renders help popovers outside the input cards. Limit them
   only on Live Prediction, leaving room for the card and tooltip padding. */
body:has(.st-key-profile) [data-testid="stTooltipContent"] {
    max-width:min(320px, calc(100vw - 100px));
    white-space:normal;
    overflow-wrap:anywhere;
}
@media(min-width:1151px) {
    body:has(.st-key-profile) [data-testid="stTooltipContent"] {
        max-width:min(320px, calc(31vw - 157px));
    }
}
.st-key-profile [data-testid="stTooltipIcon"] {color:var(--sea)}
.st-key-profile button[kind="primary"] {min-height:54px;background:var(--sea);color:var(--rail);border:none}
.st-key-profile button[kind="primary"]:hover {background:#96F1DF}
.st-key-profile button[kind="primary"] p {font:650 18px var(--body)}
.st-key-profile button[kind="secondary"] {background:transparent;color:var(--muted);border-color:var(--line)}
@media(min-width:769px) and (max-width:1150px){
 .st-key-profile [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
 .st-key-profile [data-testid="stColumn"] {min-width:100%}
}
</style>
""", unsafe_allow_html=True,
)
st.markdown(
    f'<div class="brand"><img src="data:image/png;base64,{image_data}" alt="Group logo">'
    '<span>Data Science &amp; Analytics</span></div>', unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<div class="heart-title">Heart Disease<br>Explorer</div>'
    '<div class="subtitle">Coronary Artery Disease Prediction using SHAP Explanations and Fairness Analysis</div>',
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
        "Language",
        ["Plain language", "Statistical language"],
        key="language", horizontal=True, label_visibility="visible",
        format_func=lambda v: v.split()[0],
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
    "Fairness & bias",
    "Insights & Limitations",
]
NAV_LABELS = ["Explore data", "Preprocessing", "Model & evaluation", "Live prediction", "Fairness & bias", "Insights & limitations"]
page = st.sidebar.radio(
    "Explore the project",
    PAGES,
    format_func=lambda p: NAV_LABELS[PAGES.index(p)],
    key="page", label_visibility="collapsed",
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
# Model name comes from the saved evaluation. Retain the UCI source link.
st.sidebar.markdown(
    '<div class="selected"><div class="eyebrow">Selected model</div>'
    f'<b>{escape(str(evidence["selected_model"]))}</b>'
    '<a href="https://archive.ics.uci.edu/dataset/45/heart+disease" target="_blank" '
    'rel="noopener noreferrer">UCI Cleveland dataset · 13 Variables</a></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<div class="credits"><strong>Project Leads:</strong>Chris Haritun<br>Lester Li'
    '<strong>UI Consult:</strong>Nathan Brasse'
    '<strong>Project Sponsor:</strong>Dr. Mariam Daoud</div>',
    unsafe_allow_html=True,
)


# Shared page introductions. Each pair contains the purpose and the visitor action.
PAGE_INTROS = {
    PAGES[1]: (
        ("Discover how we prepare patient records for machine learning.",
         "Select a measurement to compare its original and processed values, and explore how missing information and categories are handled."),
        ("Examine the preprocessing pipeline applied before model training.",
         "Select a numerical feature to inspect its transformation and review the imputation, encoding and scaling procedures."),
    ),
    PAGES[2]: (
        ("Explore how we selected our model and how accurately it identifies disease.",
         "Compare models, examine prediction errors and adjust the decision cutoff to see how it affects missed cases and false alarms."),
        ("Examine model selection, validation and held-out test performance.",
         "Compare cross-validation metrics, inspect model parameters and adjust the classification threshold to explore changes in sensitivity and specificity."),
    ),
    PAGES[3]: (
        ("Generate a prediction for a fictional patient and discover what influenced the result.",
         "Enter measurements, compare explanation methods, revisit previous predictions or export a detailed PDF report."),
        ("Generate an individual CAD classification and examine its SHAP contributions.",
         "Enter predictor values, compare probability, standard and correlation-aware SHAP explanations, revisit previous predictions or export a detailed PDF report."),
    ),
    PAGES[5]: (
        ("Discover which measurements influence predictions most and where the model’s limitations lie.",
         "Select a measurement beneath the summary chart to explore its influence, or use the dropdown to see how predictions change."),
        ("Examine global feature importance, individual SHAP contributions and model limitations.",
         "Explore the SHAP beeswarm summary, select features for interpretation and use the partial dependence plot to examine average model responses."),
    ),
}


def page_heading(title):
    """Use the same title and educational notice on every page."""
    st.markdown('<div class="kicker">UCI Cleveland / Heart disease</div>', unsafe_allow_html=True)
    st.header(title)
    # Fairness has five changing introductions inside its own navigation.
    if page in PAGE_INTROS:
        purpose, action = t(*PAGE_INTROS[page])
        st.markdown(f"**{purpose}** {action}")
    show_notice()


def show_notice():
    st.markdown(
        '<div class="notice">' + t(
            "For learning only. The model explores recorded heart disease and cannot diagnose disease or predict future risk.",
            "Educational exploration of recorded disease presence. Predictions are not a clinical diagnosis or future-risk estimate.",
        ) + '</div>',
        unsafe_allow_html=True,
    )


def correlation_panel(view):
    """Render the selected rows as a labelled, responsive Pearson matrix."""
    corr = view[NUMERIC].corr(method="pearson")
    short = {
        "age": "Age", "trestbps": "BP", "chol": "Chol.",
        "thalach": "Max HR", "oldpeak": "ST change", "ca": "Vessels",
    }

    def axis(code):
        return escape(t(short[code], code))

    def name(code):
        return escape(t(PLAIN_LABELS[code], LABELS[code]))

    # Seaborn's diverging palette puts neutral values near zero.
    # The scale stays fixed at -1 to +1 across dataset selections.
    corr_cmap = sns.color_palette("vlag", as_cmap=True)

    def palette(position):
        return tuple(round(255 * v) for v in corr_cmap(float(position))[:3])

    # Sample the actual map so the colour key matches the table cells.
    stops = ", ".join(f"rgb{palette(i / 64)}" for i in range(65))

    def cell(row, col):
        r = corr.loc[row, col]
        if pd.isna(r):
            return '<td title="Correlation unavailable">N/A</td>'
        rgb = palette((np.clip(r, -1, 1) + 1) / 2)
        # Use dark or light text according to the background luminance.
        channels = [
            v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
            for v in (component / 255 for component in rgb)
        ]
        luminance = sum(w * v for w, v in zip((.2126, .7152, .0722), channels))
        ink = "#000" if luminance > .179 else "#FFF"
        value = "0.00" if abs(r) < .005 else f"{r:.2f}"
        tip = f"{name(row)} × {name(col)} = {value}"
        return (
            f'<td title="{tip}" aria-label="{tip}" '
            f'style="background:rgb({rgb[0]},{rgb[1]},{rgb[2]});color:{ink}">{value}</td>'
        )

    headers = "".join(f'<th scope="col" title="{name(f)}">{axis(f)}</th>' for f in NUMERIC)
    rows, entries = [], []
    for f in NUMERIC:
        cells = "".join(cell(f, g) for g in NUMERIC)
        rows.append(f'<tr><th scope="row" title="{name(f)}">{axis(f)}</th>{cells}</tr>')
        entries.append(f'<div class="corr-entry"><b>{axis(f)}</b><span>{name(f)}</span></div>')

    left = t("−1 · Opposite", "−1 · Negative")
    right = t("Together · +1", "Positive · +1")
    key = t("Measurement key", "Feature key")
    st.markdown(
        '<div class="corr-wrap"><div class="corr-layout"><div>'
        '<div class="corr-scroll" tabindex="0"><table aria-label="Pearson correlation matrix">'
        f'<thead><tr><th></th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        f'<div class="corr-scale"><div class="corr-ramp" style="background:linear-gradient(90deg,{stops})"></div>'
        f'<div class="corr-axis"><span>{left}</span><span>0</span><span>{right}</span></div></div></div>'
        f'<div class="corr-key"><strong>{key}</strong>{"".join(entries)}</div></div></div>',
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
    st.markdown('<div class="kicker">UCI Cleveland / Heart disease</div>', unsafe_allow_html=True)
    heading, picker = st.columns([2, 1], vertical_alignment="center")
    heading.header(t("Explore data", "Explore the cohort"))
    partition = picker.selectbox(
        t("Which records would you like to explore?", "Rows to explore"),
        ["Training set", "Full cohort", "Held-out test set"],
        index=1, key="partition", label_visibility="collapsed",
        format_func=lambda v: ({
            "Training set": "Training records", "Full cohort": "All records",
            "Held-out test set": "Test records",
        }[v] if plain else v),
    )
    # Keep the definition visible alongside the instructions on wide screens.
    guide = t(
        "<b>Explore how measurements differ between people with and without recorded coronary artery disease.</b> Choose a set of records, then select a measurement to compare the two groups.",
        "<b>Compare feature distributions by coronary artery disease (CAD) status.</b> Select a data partition and feature, then adjust the histogram bins for continuous measurements.",
    )
    warning = t("For learning only. The model cannot diagnose disease or predict future risk.",
                "Educational use only. The classifier estimates recorded CAD status and has no clinical or prognostic validation.")
    question = t("What counts as coronary artery disease (CAD) here?", "How is the CAD target defined?")
    definition = t(
        "The Cleveland dataset records CAD as present when an angiogram shows <b>more than 50% narrowing</b> in the diameter of at least one major artery supplying the heart. The model uses 13 measurements to estimate whether that finding was present.",
        "We use 13 predictors to classify angiographic CAD. We group UCI target codes 1–4 as present and retain 0 as absent. The positive class indicates <b>more than 50% diameter narrowing</b> in at least one major coronary artery.",
    )
    st.markdown(
        f'<div class="cad-intro"><div>{guide}<div class="notice">{warning}</div></div>'
        f'<div class="cad-definition"><div class="cad-heading">{question}</div>{definition} '
        '<a href="https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names" target="_blank" rel="noopener">UCI definition ↗</a></div></div>',
        unsafe_allow_html=True,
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
        t("Records with disease", "Disease-positive records"),
        int(view["target"].eq(1).sum()),
    )
    cols[2].metric(
        t("Disease present", "CAD prevalence"),
        f"{view['target'].mean():.1%}",
    )
    st.write(t(
        "Changing the records shown updates the charts and counts. The model and its evaluation stay the same.",
        "The partition filter affects descriptive summaries only. Model parameters and evaluation metrics remain fixed.",
    ))
    # Both charts use the same filtered records as the metrics above.
    # Send aggregate frequencies only. Shared bin edges let the two groups
    # be compared even when their observed ranges differ.
    from tempfile import TemporaryDirectory
    from streamlit.components.v1 import declare_component

    distributions = []
    for status in (0, 1):
        subset = view.loc[view.target.eq(status)]
        frequencies = {}
        for feature in FEATURES:
            counts = subset[feature].value_counts(dropna=True)
            frequencies[feature] = {
                str(float(value)).removesuffix(".0"): int(count)
                for value, count in counts.items()
            }
        distributions.append({"n": len(subset), "freq": frequencies})

    # Vessel count remains numeric in the model. Show its four possible
    # values separately in this chart, as in the live prediction form.
    display_options = {**OPTIONS, "ca": {v: str(v) for v in range(4)}}
    eda_html = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Explore data · Heart Disease Explorer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101e26;color:#f3f7fa;font:16px/1.45 'Segoe UI',Arial,sans-serif;--mint:#70e1cf;--card:#172e38;--muted:#c3d4de;color-scheme:dark}main{max-width:1480px;margin:auto;padding:32px 4vw}header,nav,.row,.key,label{display:flex;align-items:center;gap:14px;flex-wrap:wrap}header,.row{justify-content:space-between}small{font-size:14px;color:var(--muted)}strong{font-size:13px;letter-spacing:1.2px;color:var(--mint)}h1,h2,p{margin:0}h1{font-size:34px}h2{font-size:21px}select,button{font:inherit;color:inherit;background:#203641;border:1px solid #34505d;padding:9px 14px;border-radius:7px;cursor:pointer;max-width:100%}button{font-size:14px;padding:7px 13px;border:none}button[aria-pressed=true]{background:var(--mint);color:#0c2127;font-weight:bold}nav div{background:#203641;padding:3px;border-radius:8px}#part{min-width:190px}.cards,.plots{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0 12px}.cards div{border-top:3px solid var(--mint);border-radius:8px;padding:14px 19px;background:var(--card);color:var(--muted)}.cards b{display:block;font-size:32px;color:white}.cards div:last-child b{color:var(--mint)}p{color:var(--muted);font-size:15px}.plots{grid-template-columns:31% minmax(0,1fr);gap:3%;margin-top:26px;padding-top:22px;border-top:1px solid #324953}section{min-width:0;display:flex;flex-direction:column}.controls{min-height:78px;display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:10px 0}label{font-size:14px;gap:7px}input{accent-color:var(--mint);width:130px}output{font-weight:bold;color:var(--mint);min-width:20px}.key{font-size:14px}.key i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:3px}.chart{height:304px;position:relative;margin-top:auto}svg{width:100%;height:100%;overflow:visible}text{fill:#c3d4de;font:13px 'Segoe UI',Arial}.num{font-size:18px;font-weight:600;fill:#fff}.tip{position:absolute;background:#08151d;border:1px solid #4b6875;border-radius:7px;padding:9px 13px;pointer-events:none;z-index:1;font-size:14px}.hit:hover,.hit:focus{fill:#ffffff12;outline:none}.hit:focus-visible{stroke:#70e1cf}.caption{text-align:center;font-size:14px;color:var(--muted);margin-top:3px}#feature{max-width:min(100%,360px)}[hidden]{display:none!important}@media(max-width:920px){.plots{display:block}section+section{margin-top:34px}.chart{height:260px}.controls{min-height:50px}.cards{gap:7px}.cards div{padding:10px;font-size:13px}.cards b{font-size:24px}nav{gap:8px}main{padding:20px 4vw}}
body{overflow:hidden}main{max-width:none;padding:0 3px 8px}.plots{margin:0;padding-top:14px}
</style><main><div class=plots><section><h2 id=left></h2><div class=controls><small id=leftnote></small></div><div class=chart><svg role=img aria-label="Disease status counts"></svg><div class=tip hidden></div></div><div class=caption id=status></div></section>
<section><div class=row><h2 id=right></h2><div class=key><span><i style="background:#80bafa"></i>Absent</span><span><i style="background:#efaf76"></i>Present</span></div></div>
<div class=controls><select id=feature aria-label="Measurement to explore"></select><label><span id=binlabel></span><input type=range min=5 max=40 value=15><output></output></label></div>
<div class=chart><svg role=img aria-label="Distribution by recorded disease status"></svg><div class=tip hidden></div></div><div class=caption id=axis></div></section></div></main>
<script>
let labels,options,records,stat
const $=s=>document.querySelector(s),colors=['#80bafa','#efaf76'],t=(a,b)=>stat?b:a,fmt=x=>+x.toFixed(2)

const shortNames={"age": "Age", "sex": "Sex", "cp": "Chest pain", "trestbps": "Blood pressure", "chol": "Cholesterol", "fbs": "Blood sugar >120", "restecg": "Resting ECG", "thalach": "Max heart rate", "exang": "Exercise angina", "oldpeak": "ST depression", "slope": "ST slope", "ca": "Vessel count", "thal": "Stress test"};

function draw(idx,groups,continuous=false){
 const svg=document.querySelectorAll('svg')[idx],tip=svg.nextElementSibling,w=svg.clientWidth,h=svg.clientHeight,L=34,R=w-14,T=34,B=h-(idx&&!continuous?62:35),step=(R-L)/groups.length
 const high=Math.max(...groups.flatMap(g=>g.count)),tick=[1,2,3,4,5,10,15,20,25,30,40,50,60,80,100].find(n=>n*5>=high),max=tick*Math.ceil((high+0.01)/tick),Y=n=>B-(B-T)*n/max
 const txt=(x,y,s,a='middle',c='')=>`<text x="${x}" y="${y}" text-anchor="${a}" class="${c}">${s}</text>`
 let html=txt(L,14,'Number of records','start')
 for(let j=0;j<=max;j+=tick)html+=txt(L-8,Y(j)+4,j,'end')+`<path d="M${L} ${Y(j)} H${R}" stroke="#324852"/>`
 groups.forEach(({count,name,start},i)=>{
 let x=L+i*step,bw=step*(continuous?.93:.65)/count.length
 count.forEach((v,k)=>{html+=`<rect x="${x+(step-bw*count.length)/2+k*bw}" y="${Y(v)}" width="${bw-.6}" height="${B-Y(v)}" rx="${Math.min(4,bw/5)}" fill="${colors[idx?k:i]}"/>`})
 if(!idx)html+=txt(x+step/2,Y(count[0])-9,count[0],'middle','num')
 if(!continuous){
 let split=name.replace('Probable/definite LV hypertrophy','Probable or definite LVH').replace('ST–T abnormality','ST–T changes').split(' '),lines=['']
 for(let word of split){if(lines.at(-1)&&lines.at(-1).length+word.length>step/7-1)lines.push('');lines[lines.length-1]=(lines.at(-1)+' '+word).trim()}
 lines.forEach((v,j)=>html+=txt(x+step/2,B+21+j*16,v))
 }else if(i%Math.ceil(groups.length/(w/64))===0&&x<R-44)html+=txt(x,B+21,fmt(start),i?'middle':'start')
 html+=`<rect class="hit" tabindex="0" data-i="${i}" x="${x}" y="${T-3}" width="${step}" height="${B-T+3}" fill="transparent"/>`
 })
 if(continuous)html+=txt(R,B+21,fmt(groups.at(-1).end),'end')
 svg.innerHTML=html;tip.hidden=true
 svg.querySelectorAll('.hit').forEach((el,i)=>{
 let g=groups[i],v=g.count,desc=idx?'Absent '+v[0]+' · Present '+v[1]:v[0]+' records · '+(v[0]*100/(groups[0].count[0]+groups[1].count[0])).toFixed(1)+'%'
 el.setAttribute('aria-label',g.name.replace('&lt;', 'under')+' '+desc)
 el.onpointerenter=el.onfocus=el.onclick=()=>{tip.innerHTML='<b>'+g.name+'</b><br>'+desc;tip.hidden=false;tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,L+step*(i+.5)-tip.offsetWidth/2))+'px';tip.style.top=Math.max(0,Y(Math.max(...v))-68)+'px'}
 el.onpointerleave=el.onblur=()=>tip.hidden=true
 })
}
function render(){
 const d=records,n=d[0].n+d[1].n,f=$('#feature').value,bins=+$('input').value,cat=options[f],freq=d.map(g=>g.freq[f]),values=freq.flatMap(m=>Object.keys(m).map(Number)),lo=Math.min(...values),hi=Math.max(...values)
 $('#left').textContent=t('Recorded disease status','Class distribution')
 $('#leftnote').textContent='All '+n+' selected records'
 $('#status').textContent='Recorded disease status'
 $('#right').textContent=t('Compare measurements','Distribution by class')
 $('#binlabel').textContent=t('Groups','Histogram bins')
 $('label').hidden=!!cat;$('output').textContent=bins
 draw(0,d.map((g,i)=>({name:i?'Present':'Absent',count:[g.n]})))
 let groups
 if(cat)groups=Object.entries(cat).map(([k,name])=>({name,count:freq.map(m=>m[k]||0)}))
 else{
 const edge=i=>lo+(hi-lo)*i/bins
 groups=Array.from({length:bins},(_,i)=>({start:edge(i),end:edge(i+1),name:fmt(edge(i))+(i===bins-1?' to ':' to &lt; ')+fmt(edge(i+1)),count:[0,0]}))
 freq.forEach((m,k)=>Object.entries(m).forEach(([x,v])=>groups[Math.min(bins-1,Math.floor((+x-lo)*bins/(hi-lo)+1e-10))].count[k]+=v))
 }
 const missing=n-groups.reduce((a,g)=>a+g.count[0]+g.count[1],0)
 $('#axis').textContent=labels[f]+(missing?' · '+missing+' missing excluded':'')
 draw(1,groups,!cat)

}
document.querySelectorAll('select,input').forEach(e=>e.oninput=render)
window.onresize=()=>{if(records)render()}
function send(type,extra){parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')}
function resize(){send('setFrameHeight',{height:Math.ceil($('main').getBoundingClientRect().height)+4})}
window.addEventListener('message',event=>{
 if(event.source!==parent || event.data.type!=='streamlit:render')return
 const args=event.data.args
 labels=args.labels;options=args.options;records=args.records;stat=args.stat
 if(!$('#feature').options.length){
  for(const k of args.features)$('#feature').add(new Option(shortNames[k],k))
 }
 render();resize()
})
new ResizeObserver(resize).observe($('main'))
send('componentReady',{apiVersion:1})
</script></html>"""

    @st.cache_resource
    def eda_folder(html):
        directory = TemporaryDirectory(prefix="cleveland_eda_")
        (Path(directory.name) / "index.html").write_text(html, encoding="utf-8")
        return directory

    directory = eda_folder(eda_html)
    show_distributions = declare_component("cleveland_eda", path=directory.name)
    show_distributions(
        features=FEATURES, labels={f: label(f) for f in FEATURES},
        records=distributions, options=display_options, stat=not plain,
        key="eda_distributions",
    )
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
    correlation_panel(view)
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
    page_heading(t("How we prepare the data", "From raw values to model inputs"))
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
            "The preview applies the saved preparation steps to the first 15 training records.",
            "Choosing another measurement leaves the model unchanged.",
        ],
        [
            "The preview uses the fitted preprocessing pipeline, including any model-specific scaling.",
            "Changing features calls transform without refitting.",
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
    page_heading(t("How we chose and checked the model", "Model selection and evaluation"))
    st.write(
        t(
            "We compared two models across five rounds, each time training on four groups and "
            "checking the fifth, then tested the model with the highest average ranking score "
            "on records we had set aside.",
            "We compared both models on identical five-fold training splits, selected the one "
            "with the highest mean validation ROC-AUC and evaluated it on the held-out test set.",
        )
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
        "**" + t("Model chosen: ", "Selected model: ") + evidence["selected_model"] + "**"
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
            "The **standard deviation (SD)** shows how much the ranking score varied. The other scores are averages across five checks.",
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
        "f1": "Finding cases while limiting false alarms (F1)",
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
    # Keep the official metrics above fixed. Only the two charts below respond
    # to the demonstration slider. The browser receives aggregate counts.
    st.subheader(t("3 · Explore the decision cutoff", "3 · Threshold analysis"))
    st.write(t(
        "The scores above use the original 50% cutoff. Move the slider to see how the number of missed cases and false alarms changes.",
        "The reported metrics use the original decision rule. This sensitivity analysis uses the held-out records for illustration only."
    ))

    @st.cache_data(show_spinner=False)
    def evaluation_points(test, model_hash):
        """Compute TP, FN, FP and TN at every whole percentage cutoff."""
        classifier = load_model(model_hash)
        positive = list(classifier.classes_).index(1)
        scores = classifier.predict_proba(test[FEATURES])[:, positive]
        present = test["target"].to_numpy() == 1
        points = []
        for cutoff in range(101):
            flagged = scores >= cutoff / 100
            points.append([
                int((present & flagged).sum()),
                int((present & ~flagged).sum()),
                int((~present & flagged).sum()),
                int((~present & ~flagged).sum()),
            ])
        return points

    test_records = df.loc[df["partition"].eq("test"), FEATURES + ["target"]]
    points = evaluation_points(test_records, evidence["model_sha256"])
    (tn, fp), (fn, tp) = evidence["confusion_matrix"]
    # Do not display a simulated default that disagrees with saved results.
    if points[50] != [tp, fn, fp, tn]:
        st.error("The model and saved test results disagree at 50%. Check the saved model and evaluation files.")
        st.stop()

    from tempfile import TemporaryDirectory
    from streamlit.components.v1 import declare_component

    evaluation_html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Heart Disease Explorer · Model evaluation</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101e26;color:#f3f7fa;font:16px/1.45 'Segoe UI',Arial,sans-serif;--mint:#70e1cf;--soft:#bed0d8;--edge:#324a55;--card:#172e38;--orange:#ffb980;--blue:#80bafa;color-scheme:dark}main{max-width:1460px;margin:auto;padding:24px 3vw}header,.flex,nav,.control,.key{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header,.flex{justify-content:space-between}nav{background:var(--card);border-radius:7px;padding:4px;gap:3px}button{border:1px solid transparent;background:transparent;font:inherit;color:inherit;cursor:pointer;padding:7px 16px;border-radius:6px}button:hover{border-color:var(--mint)}:focus-visible{outline:3px solid white;outline-offset:2px}nav button[aria-pressed=true]{background:var(--mint);color:#0b2129;font-weight:650}small,.soft,p{color:var(--soft)}small{font-size:14px}h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,2.2vw,33px);margin:5px 0}h2{font-size:22px}h3{font-size:17px}.cap{font-size:13px;color:var(--mint);letter-spacing:1.3px;font-weight:700}.control{background:var(--card);border-radius:8px;padding:14px 20px;margin:20px 0 24px;gap:22px}.control output{font-size:24px;color:var(--mint);font-weight:bold;display:inline-block;min-width:72px;text-align:right}.control label{font-weight:600}.range{flex:1;display:flex;gap:12px;align-items:center;min-width:220px}input{accent-color:var(--mint);width:100%;cursor:pointer}.control button{border-color:#54707e;font-size:14px}.control button:hover{border-color:var(--mint)}#status{font-size:14px;color:var(--mint)}.pair{display:grid;grid-template-columns:1fr 1fr;gap:clamp(32px,4vw,64px)}section{min-width:0}section>p{min-height:50px;margin:5px 0;font-size:15px}.key{font-size:14px;color:var(--soft);gap:16px}.key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}.matrix{display:grid;grid-template-columns:23% 1fr 1fr;grid-template-rows:36px 1fr 1fr;gap:7px;height:325px}.axis{display:grid;place-content:center;text-align:center;font-size:15px;color:var(--soft)}.row{display:flex;flex-direction:column;justify-content:center;font-size:15px}.row small{margin-top:3px}.matrix button{background:#173c40;color:var(--mint);padding:6px;border:2px solid transparent;display:grid;align-content:center;justify-items:center;gap:2px;border-radius:9px}.matrix .err{background:#382f2c;color:var(--orange)}.matrix button:is(:hover,[aria-pressed=true]){border-color:currentColor}.matrix strong{font-size:36px;line-height:1.12}.matrix b{color:#f6f9fb;font-size:15px}.matrix small{font-size:14px}.explain{margin-top:16px;border-radius:8px;background:var(--card);padding:15px 18px;border-left:4px solid var(--mint);font-size:15px}.explain p{margin-top:5px}svg{width:100%;height:100%;display:block;overflow:visible}.plot{height:325px;position:relative}svg text{font:14px 'Segoe UI',Arial;fill:#c3d5df}#auc{color:var(--blue);font-size:17px;font-weight:650}.point{color:var(--mint)}.dash{display:inline-block;width:24px;border-top:2px dashed #95a8b1;vertical-align:middle;margin-right:6px}.footer{border-top:1px solid var(--edge);padding-top:14px;margin-top:22px;font-size:15px}.footer b{color:white}#readout{font-weight:600}.tip{position:absolute;background:#08151d;padding:8px 12px;border-radius:6px;border:1px solid #466578;font-size:14px;pointer-events:none;z-index:2}#status.alt{color:var(--orange)}@media(max-width:980px){.pair{grid-template-columns:1fr}.matrix{height:300px}section>p{min-height:0;margin-bottom:12px}.control{gap:12px}.range{flex-basis:100%}}@media(max-width:550px){main{padding:18px 14px}.matrix{height:280px;gap:4px}.matrix b,.matrix small,.row,.axis{font-size:12px}.matrix strong{font-size:29px}.control{padding:12px}.plot{height:275px}.key{gap:8px}.matrix .row small{font-size:12px}}
body{overflow:hidden}main{max-width:none;padding:0 2px 8px}.control{margin-top:5px}
@media(min-width:981px){section{display:grid;grid-template-rows:auto 1fr auto auto}}
</style><main>
<div class=control><label for=cut>Decision cutoff <output id=percent for=cut></output></label><div class=range><small>0%</small><input id=cut type=range min=0 max=100 step=1 value=50><small>100%</small></div><span id=status></span><button id=reset>↺ &nbsp; Reset to 50%</button></div>
<div class=pair>
<section><div class=flex><h2 id=left></h2><div class=key><span><i style="background:var(--mint)"></i>Correct</span><span><i style="background:var(--orange)"></i>Errors</span></div></div>
<p id=matinfo></p>
<div class=matrix><div class=axis id=axes></div><div class=axis>Predicted present</div><div class=axis>Predicted absent</div>
<div class=row><b>Recorded<br>present</b><small></small></div><button></button><button class=err></button>
<div class=row><b>Recorded<br>absent</b><small></small></div><button class=err></button><button></button></div>
<div class=explain id=detail aria-live=polite></div></section>
<section><div class=flex><h2 id=right></h2><span id=auc></span></div><p id=rocinfo></p>
<div class=plot><svg role=img aria-label="Receiver operating characteristic curve"></svg><div hidden class=tip></div></div>
<div class=explain><div class=flex><h3 class=point id=readout></h3><small><i class=dash></i>Chance</small></div><p id=trade></p></div>
</section></div>
<p class=footer id=foot></p>
</main>
<script>
let pts,roc,auc,pos,neg; const $=s=>document.querySelector(s),buttons=[...document.querySelectorAll('.matrix button')],t=(a,b)=>stat?b:a,rate=(a,n)=>(100*a/n).toFixed(1)+'%'
let stat=false,selected=1,index=50
function detail(i){
 const counts=pts[index],v=counts[i],n=i<2?pos:neg,desc=['The model flagged '+v+' of the '+pos+' records with disease.','The model missed '+v+' of the '+pos+' records with disease.','The model flagged '+v+' of the '+neg+' records without disease.','The model correctly classified '+v+' of the '+neg+' records without disease.']
 const labels=t(['Cases detected','Missed cases','False alarms','Correctly unflagged'],['True positives (TP)','False negatives (FN)','False positives (FP)','True negatives (TN)'])
 const metrics=['Sensitivity','False negative rate','False positive rate','Specificity']
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
 $('#detail').style.borderColor=[1,2].includes(i)?'var(--orange)':'var(--mint)'
 $('#detail').innerHTML='<h3>'+labels[i]+' · '+rate(v,n)+'</h3><p>'+t(desc[i]+' '+(i<2?'The percentage uses only records with disease.':'The percentage uses only records without disease.'),metrics[i]+' = '+v+' / '+n+' = '+rate(v,n)+'. '+desc[i])+'</p>'
}
buttons.forEach((b,i)=>{b.onclick=()=>detail(selected=i);b.onfocus=()=>detail(selected=i)})
function render(){
 index=+$('#cut').value
 const [tp,fn,fp,tn]=pts[index]
 $('#percent').textContent=index+'%';$('#cut').setAttribute('aria-valuetext',index+' percent')
 $('#status').textContent=index===50?'Reported evaluation':'What-if preview'
 $('#status').className=index===50?'':'alt'
 $('#left').textContent=t('Correct predictions and errors','Confusion matrix')
 $('#right').textContent=t('Detection and false alarms','ROC curve')
 $('#matinfo').textContent=t('Read across each row to compare the recorded result with the prediction. Select a cell to see what it means.','Rows show observed classes and columns show predicted classes. Percentages are calculated within each observed class.')
 $('#axes').textContent=t('','Actual ↓')
 $('#rocinfo').textContent=t('The blue line shows the trade-off across cutoffs. The mint dot marks your cutoff. Closer to the top left means more detections and fewer false alarms.','The ROC curve plots sensitivity against the false positive rate across thresholds. The selected point moves along the curve while ROC-AUC stays fixed.')
 $('#auc').textContent='ROC-AUC  '+auc.toFixed(3)
 buttons.forEach((b,i)=>{const v=pts[index][i],n=i<2?pos:neg;b.innerHTML='<strong>'+v+'</strong><b>'+t(['Detected','Missed','False alarms','Correctly unflagged'][i],['True positives (TP)','False negatives (FN)','False positives (FP)','True negatives (TN)'][i])+'</b><small>'+rate(v,n)+' of '+n+'</small>'})
 detail(selected)
 $('#readout').textContent=t(rate(tp,pos)+' detected · '+rate(fp,neg)+' false alarms','TPR '+rate(tp,pos)+' · FPR '+rate(fp,neg))
 const diff=(a,b)=>a===b?'the same number of':Math.abs(a-b)+(a>b?' more':' fewer')
 $('#trade').textContent=index===50?'At 50%, the model missed '+pts[50][1]+' cases and raised '+pts[50][2]+' false alarms. Move the cutoff to see how both counts change.': 'Compared with 50%, this cutoff gives '+diff(fn,pts[50][1])+' missed cases and '+diff(fp,pts[50][2])+' false alarms.'
 $('#foot').innerHTML='<b>'+t('How the cutoff works','Decision rule')+'</b> &nbsp; '+t('The model flags a record when its predicted probability is at least '+index+'%.','Predict disease present when P(Y = 1 | X) ≥ '+(index/100).toFixed(2)+'.')+' The reported results use 50%. Exploring other cutoffs here does not retrain the model or change live predictions.'
 plot()
}
function plot(){
 const svg=$('svg'),W=svg.clientWidth,H=svg.clientHeight,L=W<420?62:79,R=W-24,B=H-51,T=18,x=v=>L+v*(R-L),y=v=>B-v*(B-T),line=(a,b,c,d,col,extra='')=>`<path d="M${a} ${b}L${c} ${d}" fill="none" stroke="${col}" ${extra}/>`,label=(a,b,v,anchor='middle',extra='')=>`<text x="${a}" y="${b}" text-anchor="${anchor}" ${extra}>${v}</text>`
 let s=''
 for(let j=0;j<=5;j++){let v=j/5;s+=line(L,y(v),R,y(v),'#314650')+label(L-10,y(v)+5,j*20+'%','end')+label(x(v),B+21,j*20+'%')}
 let d=roc.map(([a,b],i)=>(i?'L':'M')+x(a)+' '+y(b)).join(' ')
 s+='<path d="'+d+' L'+R+' '+B+' L'+L+' '+B+'Z" fill="#73b4ff" opacity=".07"/>'+line(L,B,R,T,'#9eafbc','stroke-dasharray="6 6" stroke-width="1.6"')+'<path d="'+d+'" fill="none" stroke="#80bafa" stroke-width="3.5" stroke-linejoin="round"/>'
 let [tp,fn,fp]=pts[index],cx=x(fp/neg),cy=y(tp/pos)
 s+=line(cx,B,cx,cy,'#70e1cf99','stroke-dasharray="3 4"')+line(L,cy,cx,cy,'#70e1cf99','stroke-dasharray="3 4"')
 s+=`<circle cx="${cx}" cy="${cy}" r="13" fill="#70e1cf33"/><circle cx="${cx}" cy="${cy}" r="7" stroke="#101e26" stroke-width="2" fill="#70e1cf"/>`
 s+=label((L+R)/2,H-6,t('False alarm rate','False positive rate'))+label(0,0,t('Cases detected (%)','True positive rate'),'middle','transform="translate(15 '+(T+B)/2+') rotate(-90)"')
 svg.innerHTML=s
 const tip=$('.tip');tip.hidden=true
 svg.onpointermove=e=>{let a=e.clientX-svg.getBoundingClientRect().left,b=e.clientY-svg.getBoundingClientRect().top
 let [u,v]=roc.concat([[fp/neg,tp/pos]]).sort((i,j)=>Math.hypot(x(i[0])-a,y(i[1])-b)-Math.hypot(x(j[0])-a,y(j[1])-b))[0]
 tip.hidden=Math.hypot(x(u)-a,y(v)-b)>25;tip.textContent=rate(v,1)+' detected · '+rate(u,1)+' false alarms';tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,a+12))+'px';tip.style.top=b+14+'px'}
 svg.onpointerleave=()=>tip.hidden=true
}
$('#cut').oninput=render;$('#reset').onclick=()=>{$('#cut').value=50;render()};window.onresize=()=>{if(pts)plot()}
function send(type,extra){parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')}
function resize(){send('setFrameHeight',{height:Math.ceil($('main').getBoundingClientRect().height)+4})}
window.addEventListener('message',event=>{
 if(event.source!==parent || event.data.type!=='streamlit:render')return
 ;({pts,roc,auc,stat}=event.data.args)
 pos=pts[50][0]+pts[50][1];neg=pts[50][2]+pts[50][3]
 document.querySelectorAll('.row small').forEach((el,i)=>el.textContent=(i?neg:pos)+' records')
 render();resize()
})
new ResizeObserver(resize).observe($('main'))
send('componentReady',{apiVersion:1})
</script></html>"""

    @st.cache_resource
    def evaluation_folder(html):
        directory = TemporaryDirectory(prefix="cleveland_evaluation_")
        (Path(directory.name) / "index.html").write_text(html, encoding="utf-8")
        return directory

    directory = evaluation_folder(evaluation_html)
    show_evaluation = declare_component("cleveland_evaluation", path=directory.name)
    show_evaluation(
        pts=points, stat=not plain, auc=evidence["metrics"]["roc_auc"],
        roc=list(zip(evidence["roc"]["fpr"], evidence["roc"]["tpr"])),
        key="test_cutoff_preview",
    )

elif page == "Live Prediction":
    page_heading(t("Try a prediction", "Live prediction"))
    notes(
        [
            "The starting values form a fictional example. Some measurements require clinical tests.",
            "Use **?** for help. Input limits reflect this dataset and do not define healthy ranges.",
            "Tick **Measurement unavailable** or choose **Unknown** to use a replacement learned from the training records.",
        ],
        [
            "The 13 defaults combine training medians and modes into a synthetic profile.",
            "Use **?** for feature definitions and codes. Numeric bounds reflect observed cohort ranges and have no clinical interpretation.",
            "**Measurement unavailable** and **Unknown** pass missing values to the fitted imputer.",
        ],
    )

    # Input help uses the same language selector as the other four pages.
    # Each entry contains the plain label, plain explanation and statistical explanation.
    descriptions = {
        "age": (
            "Age (years)",
            "Age at the time of the recorded examination.",
            "Age in completed years at assessment.",
        ),
        "sex": (
            "Sex recorded in dataset",
            "Choose the sex listed in the original record. The dataset provides two recorded categories.",
            "Binary UCI field. The codes identify categories and have no natural ranking.",
        ),
        "trestbps": (
            "Resting blood pressure (mm Hg)",
            "The blood pressure recorded at rest on admission.",
            "Resting blood pressure in mm Hg at hospital admission.",
        ),
        "chol": (
            "Serum cholesterol (mg/dL)",
            "The total cholesterol level recorded in a blood sample.",
            "Serum cholesterol concentration in mg/dL.",
        ),
        "fbs": (
            "Fasting blood sugar > 120 mg/dL",
            "Choose Yes only if the recorded fasting blood sugar was above 120 mg/dL. A reading of exactly 120 belongs to No.",
            "Binary indicator for fasting glucose strictly above 120 mg/dL.",
        ),
        "cp": (
            "Chest pain type",
            "Choose the description recorded for chest pain. Asymptomatic means no chest pain was reported.",
            "Nominal chest pain classification. The four codes do not form a severity scale.",
        ),
        "thalach": (
            "Maximum heart rate (beats/min)",
            "The highest heart rate reached during the exercise test.",
            "Peak heart rate achieved during exercise testing, in beats per minute.",
        ),
        "exang": (
            "Chest pain during exercise",
            "Was angina recorded during the exercise test?",
            "Binary indicator of exercise-induced angina, recorded separately from chest pain type.",
        ),
        "oldpeak": (
            "ST change during exercise",
            "The amount the ST segment on the heart tracing dropped during exercise compared with rest. Use the value in the test record.",
            "Exercise-induced ST depression relative to rest, in the original dataset units.",
        ),
        "slope": (
            "ST segment shape during exercise",
            "Choose the direction of the ST segment on the heart tracing at peak exercise.",
            "Categorical slope of the ST segment at peak exercise.",
        ),
        "restecg": (
            "Resting heart tracing (ECG)",
            "The result of the electrical tracing of the heart taken at rest.",
            "Resting electrocardiographic classification. LV means left ventricular.",
        ),
        "ca": (
            "Number of visible vessels",
            "How many major blood vessels were highlighted by dye during the imaging test? Zero is a recorded count. Choose Unknown if the count is missing.",
            "Number of major vessels coloured by fluoroscopy. The dropdown retains a numeric count for model preprocessing.",
        ),
        "thal": (
            "Stress-test result",
            "Select the finding from the thallium stress-test report.",
            "Thallium test finding. The original UCI category codes are nonconsecutive.",
        ),
    }

    def help_text(f):
        _, simple, technical = descriptions[f]
        text = t(simple, technical)
        if f == "ca":
            extra = t("Choose 0, 1, 2, 3 or Unknown.", "Discrete count 0–3. Unknown is imputed.")
        elif f in CATEGORICAL:
            codes = " · ".join(f"{code} = {name}" for code, name in OPTIONS[f].items())
            extra = t("Choose Unknown if the result is unavailable.", codes)
        else:
            bounds = f"{df[f].min():g}–{df[f].max():g}"
            step = "0.1" if f == "oldpeak" else "1"
            extra = t(f"Dataset range {bounds} · Step {step}", f"Observed range {bounds} · Step {step}")
        return text + "\n\n" + extra

    def example(f):
        # Preserve the original training defaults and rounding.
        if f in CATEGORICAL or f == "ca":
            return int(defaults[f])
        return float(defaults[f]) if f == "oldpeak" else float(round(defaults[f]))

    # Runs belong to this Streamlit session. Store original values, including
    # missing entries, so restoring a run never substitutes imputed inputs.
    state = st.session_state
    if state.get("history_model") != evidence["model_sha256"]:
        state.update(history_model=evidence["model_sha256"], saved_runs=[],
                     run_number=0, prediction=None)
    history = state.saved_runs

    def restore_run(saved, rerun):
        # Callbacks execute before Streamlit constructs the existing form.
        for f, value in zip(FEATURES, saved["profile"]):
            if f in CATEGORICAL or f == "ca":
                state["input_" + f] = "Unknown" if value is None else int(value)
            else:
                state["input_" + f] = value
                state["unknown_" + f] = value is None
                state.pop("remember_" + f, None)
        state.pop("prediction", None)
        state["run_action"] = "again" if rerun else "edit"
        state["editing_run"] = saved["id"]

    def clear_runs(keep):
        state.saved_runs = [run for run in state.saved_runs if run["id"] == keep]

    action = state.pop("run_action", None)
    if action == "edit":
        st.info(f"Editing Run {state.editing_run:02d}. Change the inputs and select Generate prediction. The original run stays saved.")

    def reset_example():
        # This callback runs before the widgets are drawn. Never reuse a stale result.
        for f in FEATURES:
            st.session_state["input_" + f] = example(f)
            if f in NUMERIC and f != "ca":
                st.session_state["unknown_" + f] = False
                st.session_state.pop("remember_" + f, None)
        for key in ("prediction", "pred_signature"):
            st.session_state.pop(key, None)

    def toggle_unknown(f):
        key = "input_" + f
        if st.session_state["unknown_" + f]:
            st.session_state["remember_" + f] = st.session_state.get(key)
            st.session_state[key] = None
        else:
            previous = st.session_state.get("remember_" + f)
            st.session_state[key] = example(f) if previous is None else previous

    # A dropdown for vessels affects only the interface. The pipeline still
    # receives a numeric count. Zero and a missing measurement are distinct.
    vessel_options = {i: f"{i} vessel" if i == 1 else f"{i} vessels" for i in range(4)}
    inputs = {}
    language_changed = st.session_state.get("profile_plain", plain) != plain
    st.session_state["profile_plain"] = plain

    def measurement(f):
        key = "input_" + f
        # Streamlit uses label and help text in widget identity. Carry the
        # selected values forward when either changes with the language.
        if key not in st.session_state:
            st.session_state[key] = example(f)
        elif language_changed:
            st.session_state[key] = st.session_state[key]
        caption = t(descriptions[f][0], LABELS[f])
        if f in CATEGORICAL or f == "ca":
            names = vessel_options if f == "ca" else OPTIONS[f]
            value = st.selectbox(
                caption, list(names) + ["Unknown"], index=0, key=key,
                format_func=lambda v: names.get(v, "Unknown"), help=help_text(f),
            )
            inputs[f] = np.nan if value in (None, "Unknown") else value
            return

        missing = st.session_state.get("unknown_" + f, False)
        value = st.number_input(
            caption, min_value=float(df[f].min()), max_value=float(df[f].max()),
            key=key, value=None, disabled=missing, placeholder="",
            step=0.1 if f == "oldpeak" else 1.0,
            format="%.1f" if f == "oldpeak" else "%.0f", help=help_text(f),
        )
        st.checkbox("Measurement unavailable", key="unknown_" + f,
                    on_change=toggle_unknown, args=(f,))
        inputs[f] = np.nan if missing or value is None else value

    def group(number, title, fields):
        with st.container(key="measures_" + number, border=True):
            st.markdown(
                f'<div class="group-title"><span>{number}</span>{escape(title)}</div>',
                unsafe_allow_html=True,
            )
            for f in fields:
                measurement(f)

    with st.container(key="profile"):
        first, middle, last = st.columns(3)
        with first:
            group("01", "Personal information", ["age", "sex"])
            group("02", "Clinical measurements", ["trestbps", "chol", "fbs"])
        with middle:
            group("03", "Symptoms & exercise", ["cp", "thalach", "exang", "oldpeak", "slope"])
        with last:
            group("04", "Diagnostic tests", ["restecg", "ca", "thal"])
            generate = st.button("Generate prediction →", type="primary", key="predict",
                                 use_container_width=True)
            st.button("Reset example values", key="reset_example", on_click=reset_example,
                      use_container_width=True)

    # Restore training column order independently of how fields appear on screen.
    row = pd.DataFrame([inputs], columns=FEATURES)
    signature = row.to_json()
    # Do not show an old explanation for a newly edited profile.
    if st.session_state.get("pred_signature") != signature:
        st.session_state.pop("prediction", None)
    if generate or action == "again":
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
            # Match profiles by values, regardless of SHAP method or language.
            profile = tuple(None if pd.isna(inputs[f]) else float(inputs[f]) for f in FEATURES)
            saved = next((run for run in history if run["profile"] == profile), None)
            if saved is None:
                state.run_number += 1
                saved = dict(id=state.run_number, profile=profile)
                history.insert(0, saved)
            saved.update(state.prediction)
            state.prediction["id"] = saved["id"]

    result = state.get("prediction")
    active_id = result["id"] if result else None
    if result:
        current = next(run for run in history if run["id"] == active_id)
        answer = "Disease present" if result["class"] else "Disease absent"
        # Style the shared row so both native buttons sit inside the result bar.
        st.markdown("""
        <style>
        .st-key-run_result {container-type:inline-size}
        .st-key-run_result [data-testid="stHorizontalBlock"] {
            display:grid;grid-template-rows:minmax(59px,auto);grid-template-columns:minmax(0,1fr) 160px 170px;
            align-items:center;gap:24px;background:#172e38;
            border-left:4px solid #70e1cf;border-radius:7px;
            padding:12px 20px;box-sizing:border-box;width:100%;
        }
        .st-key-run_result [data-testid="stColumn"] {width:100%!important;min-width:0!important}
        .st-key-run_result .run-stats {display:flex;align-items:center;flex-wrap:wrap;row-gap:10px}
        .st-key-run_result .run-stats>div {font:14px/1.45 "Segoe UI",Arial,sans-serif;color:#d0e0e7}
        .st-key-run_result .run-stats>div+div {border-left:1px solid #344c56;padding-left:24px;margin-left:24px}
        .st-key-run_result .run-stats b {display:block;font-size:18px;color:#f3f7fa}
        .st-key-run_result .run-stats strong {display:block;color:#70e1cf;font-size:33px;line-height:1.1}
        .st-key-run_result button p {font-size:16px!important;line-height:1.3!important;white-space:nowrap}
        .st-key-run_result button {padding:6px 8px!important;background:#203641;border:1px solid #344c56;border-radius:6px;min-height:40px}
        .st-key-run_result .st-key-export_prediction button {background:#70e1cf;border-color:#70e1cf}
        .st-key-run_result .st-key-export_prediction button p {color:#092329!important;font-weight:600}
        .st-key-run_result button:hover {border-color:#70e1cf}
        .st-key-run_result .st-key-export_prediction button:hover {background:#96f1df}
        @container (max-width:910px) {
            .st-key-run_result [data-testid="stHorizontalBlock"] {grid-template-columns:1fr 1fr;gap:18px!important}
            .st-key-run_result [data-testid="stColumn"]:first-child {grid-column:1/-1}
        }
        @container (max-width:560px) {
            .st-key-run_result .run-stats {gap:12px}
            .st-key-run_result .run-stats>div+div {margin:0;padding:0;border:none}
            .st-key-run_result [data-testid="stHorizontalBlock"] {grid-template-columns:1fr}
        }
        </style>""", unsafe_allow_html=True)
        with st.container(key="run_result"):
            info, edit, export_col = st.columns([5, 1.45, 1.55], vertical_alignment="center")
            info.markdown(
                '<div class="run-stats"><div>Disease present<strong>'
                f'{result["probability"]:.1%}</strong></div><div>Model prediction<b>{answer}</b></div>'
                f'<div>Run {active_id:02d}<b>{13-result["missing"]} of 13 provided</b></div></div>',
                unsafe_allow_html=True,
            )
            edit.button("Edit these inputs", on_click=restore_run, args=(current, False),
                        key="edit_current", use_container_width=True)
            export_requested = export_col.button(
                "Export prediction", key="export_prediction", use_container_width=True,
            )
        st.write(t("For learning only. This prediction is not a diagnosis.",
                   "Probability calibration and clinical validity have not been assessed."))

    # Keep previous runs accessible even while the current form is incomplete.
    if history:
        with st.container(key="run_history"):
            with st.expander(t("Review your inputs", "Submitted feature values") +
                             f" · {len(history)} saved this session"):
                st.write("Use fictional examples only. Reloading the page clears this history.")
                for saved in history:
                    number = saved["id"]
                    original = dict(zip(FEATURES, saved["profile"]))

                    def shown(f):
                        v = original[f]
                        return "Unknown" if v is None else OPTIONS.get(f, {}).get(v, f"{v:g}")

                    details_text = " · ".join(f"{label(f)} = {shown(f)}" for f in FEATURES)
                    desc, prob, edit, repeat = st.columns([4, 1, 1.3, 1.3], vertical_alignment="center")
                    desc.markdown(
                        f'**Run {number:02d}{" ✓" if active_id == number else ""}** · '
                        f'Age {shown("age")} · {shown("sex")} · {shown("cp")}  \n'
                        f'Vessels {shown("ca")} · Stress test {shown("thal")} · {saved["missing"]} unknown',
                        help=details_text,
                    )
                    prob.markdown(f'**{saved["probability"]:.1%}**')
                    edit.button("Edit inputs", key=f"edit_run_{number}", use_container_width=True,
                                on_click=restore_run, args=(saved, False))
                    repeat.button("↻ Run again", key=f"repeat_run_{number}", use_container_width=True,
                                  on_click=restore_run, args=(saved, True))
                if len(history) > int(bool(result)):
                    st.button("Clear other runs" if result else "Clear history",
                              on_click=clear_runs, args=(active_id,))

    if result:
        st.markdown(
            """<style>
            [class*="st-key-waterfall_button_"] button[kind="primary"] p {
                color:#0a2028 !important;font-weight:650;
            }
            </style>""", unsafe_allow_html=True,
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
        # The model and the original Python SHAP helpers compute all numbers.
        # Only this profile and its 13 contributions are sent to the chart.
        from explanations import impute_original_features
        from tempfile import TemporaryDirectory
        from streamlit.components.v1 import declare_component

        with st.spinner(t("Preparing the explanation…", "Computing SHAP attributions…")):
            profile = current["profile"]
            values, bases, units = local_explanation(evidence["model_sha256"], method, profile)
        filled = impute_original_features(model, row).iloc[0]

        def formatted(f, value):
            if pd.isna(value):
                return "Unknown"
            return OPTIONS.get(f, {}).get(value, f"{value:g}")

        waterfall_html = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Heart Disease Explorer · Prediction lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101e26;color:#f3f7fa;font:16px/1.42 'Segoe UI',Arial,sans-serif;--mint:#70e1cf;--soft:#c0d2db;--edge:#314953;--card:#172e38;color-scheme:dark}main{max-width:1470px;margin:auto;padding:22px 3vw}header,nav,.flex,.result,.entry,.actions{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.flex{justify-content:space-between}small,.muted,p{color:var(--soft)}small{font-size:14px}.cap,h4{color:var(--mint);font-weight:700}.cap{font-size:13px;letter-spacing:1.3px}button,select,input{font:inherit;color:inherit;border:1px solid var(--edge);border-radius:6px;background:#203641;padding:8px 14px}button,summary{cursor:pointer}button:hover,button:focus-visible,summary:focus-visible{border-color:var(--mint);outline:1px solid var(--mint)}button[aria-pressed=true],.go{background:var(--mint);color:#092329;font-weight:600}nav{gap:4px}nav button,.entry button{font-size:14px;padding:7px 12px}h1,h2,h3,h4,p{margin:0}h1{font-size:28px}h2{font-size:23px}h3{font-size:18px}.result{margin:15px 0 12px;background:var(--card);padding:12px 20px;border-left:4px solid var(--mint);border-radius:7px;gap:24px}.result strong{font-size:33px;color:var(--mint)}.result div+div{border-left:1px solid var(--edge);padding-left:24px}.result b{display:block;font-size:18px}.result button{margin-left:auto}details{border:1px solid var(--edge);border-radius:8px;margin-bottom:18px}summary{padding:10px 15px;font-weight:600}summary span{color:var(--mint);font-size:14px;margin-left:10px}details[open] summary{border-bottom:1px solid var(--edge)}.entry{padding:11px 16px;border-bottom:1px solid var(--edge);gap:16px}.entry.active{background:#163638}.entry>div{flex:1;min-width:210px}.entry small{display:block}.entry>strong{min-width:70px;font-size:19px}.entry button:last-child{color:var(--mint)}.pad{padding:14px 16px}.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0}label{font-size:14px}input,select{width:100%;margin-top:4px;font-size:16px}.tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}.tabs button{font-size:15px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:24px;margin-top:14px}.plot{overflow:auto}.board{min-width:710px}.line{display:grid;grid-template-columns:170px 155px 1fr 100px;align-items:center;gap:10px;padding:0 7px;height:29px;font-size:14px;border-radius:4px}.line[tabindex]{cursor:pointer}.line[tabindex]:hover,.chosen{background:#203944}.line span:nth-child(2){color:var(--soft);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.line b:last-child{text-align:right;font-variant-numeric:tabular-nums}.head{font-size:12px;letter-spacing:1px;color:var(--soft);font-weight:600;border-bottom:1px solid var(--edge)}.track{position:relative;height:100%}.track i{position:absolute;top:6px;height:17px;min-width:2px;clip-path:polygon(0 0,calc(100% - min(7px,35%)) 0,100% 50%,calc(100% - min(7px,35%)) 100%,0 100%)}.track:before,.track:after{content:"";position:absolute;height:100%;left:var(--from);border-left:1px dashed #91a3ad80}.track:after{left:var(--to);border-left:1px solid #71e5d190}.flag{position:absolute;transform:translateX(-50%);white-space:nowrap;top:4px;background:#101e26;padding:0 6px}.end{color:var(--mint)}.up{color:#ff88ad}.down{color:#72bbff}aside{background:var(--card);padding:17px 19px;border-radius:9px;font-size:15px}aside p{margin:6px 0 10px}hr{border:0;border-top:1px solid var(--edge);margin:14px 0}#inspect b{font-size:18px}footer{padding:12px 0;font-size:14px;color:var(--soft)}.note{font-size:15px}.tiny{font-size:14px}#msg{color:var(--mint)}[hidden]{display:none!important}@media(max-width:1090px){.grid{grid-template-columns:1fr}.fields{grid-template-columns:1fr 1fr}}@media(max-width:700px){.fields,.tabs{grid-template-columns:1fr}.result{gap:12px}.result div+div{border:0;padding:0}.result button{margin:0}h1{font-size:23px}}
.track:before{border-left:1.5px dashed #d6e1eabb}.track:after{border-left:2px solid #70e1cfcc}
.line.endpoints{height:75px}.anchors{grid-column:3;position:relative;height:75px}.anchors div{position:absolute;top:18px;transform:translateX(-50%);white-space:nowrap;text-align:center;font-size:14px;font-weight:600}.anchors b{display:block;font-size:21px}.finishpoint{color:var(--mint)}.startpoint{color:#e2eaf1}
.board{min-width:780px}.line{height:28px}.head{height:30px}
body{overflow:hidden}main{max-width:none;padding:0}.grid{margin-top:9px}
</style><main><p id=intro></p>
<div class=grid><div class=plot><div class=board></div></div><aside><h3>How to read the waterfall</h3><p id=guide></p><div style="display:flex;justify-content:space-between;font-weight:600"><span class=down>← Decrease</span><span class=up>Increase →</span></div><p id=hint></p><hr><div class=cap>MEASUREMENT DETAIL</div><div id=inspect></div><hr><small>Hover, tap or focus a row to explore its contribution. Select a row to keep it in view.</small></aside></div>
<footer id=foot></footer></main>
<script>
function render({base,vals,probability,method,score,stat,display,replacements}){
 const mode=method==='correlation'?2:score?1:0
 const r={p:probability},val=(_,i)=>display[i]
 let selected=null
 const $=s=>document.querySelector(s),names=['Age','Sex','Chest pain','Blood pressure','Cholesterol','Blood sugar >120','Resting ECG','Max heart rate','Exercise angina','ST depression','ST slope','Vessel count','Stress test'],sum=a=>a.reduce((s,v)=>s+v,0),sig=x=>1/(1+Math.exp(-x)),pct=x=>(100*x).toFixed(1)+'%',t=(a,b)=>stat?b:a
 const total=base+sum(vals),out=v=>score?v.toFixed(3):pct(v),unit=()=>score?'log-odds':'pp',
 delta=v=>(v<0?'−':'+')+Math.abs(v*(score?1:100)).toFixed(score?3:2)
 $('#intro').textContent=t(['Start at the average prediction across the background dataset, the 242 training records used for comparison. Each step adds or subtracts percentage points.','The model converts its score (log-odds) into a probability. This view credits each measurement independently.','This view shares the model score (log-odds) among related measurements. The steps can change while the final prediction stays the same.'],['Interventional probability SHAP uses 32 paired permutations over 242 background records. Contributions are in percentage points.','Independent linear SHAP sums encoded feature contributions in log-odds relative to the mean background score.','Conditional linear SHAP uses a Gaussian approximation and 2,000 permutations. Encoded contributions are grouped by original feature.'])[mode]
 let rows=vals.map((v,i)=>({v,i})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v)),curr=base,points=[base]
 rows.forEach(o=>{o.from=curr;curr+=o.v;o.to=curr;points.push(curr)})
 let low=Math.min(...points),width=Math.max(.00001,Math.max(...points)-low),pos=x=>13+74*(x-low)/width
 const ends=`<div class="line endpoints"><div class=anchors><svg width="100%" height="18"></svg><div class=startpoint><b>${out(base)}</b>${stat?'E[f(X)]':'Background average'}</div><div class=finishpoint><b>${out(total)}</b>${stat?'f(x)':mode?'Final score':'Final prediction'}</div></div></div>`
 $('.board').style.cssText='--from:'+pos(base)+'%;--to:'+pos(total)+'%'
 $('.board').innerHTML='<div class="line head"><span>MEASUREMENT</span><span>INPUT</span><span>'+(mode?'CHANGE IN MODEL SCORE':'CHANGE IN PROBABILITY')+'</span><b>'+unit().toUpperCase()+'</b></div>'+rows.map(({i,v,from,to})=>`<div class=line role=button tabindex=0 data-i="${i}"><span>${names[i]}</span><span title="${val(r,i)}">${val(r,i)}</span><div class=track><i style="display:${Math.abs(v)<1e-12?'none':'block'};left:${Math.min(pos(from),pos(to))}%;width:${Math.abs(pos(from)-pos(to))}%;background:${v<0?'#72bbff':'#ff739f'};transform:scaleX(${v<0?-1:1})"></i></div><b class="${v<0?'down':'up'}">${Math.abs(v)<1e-12?'':v<0?'← ':'→ '}${delta(v)}</b></div>`).join('') + ends
 function place(){
 const a=$('.anchors'),w=a.clientWidth,x=pos(base)*w/100,y=pos(total)*w/100
 const gap=154,mid=Math.max(85,Math.min(w-85,(x+y)/2)),dir=x<=y?1:-1
 const near=Math.abs(x-y)<gap
 const u=near?mid-dir*gap/2:x,v=near?mid+dir*gap/2:y
 $('.startpoint').style.left=u+'px';$('.finishpoint').style.left=v+'px'
 a.querySelector('svg').innerHTML=[[x,u,'#d6e1ea'],[y,v,'#70e1cf']].map(([k,l,c])=>`<path d="M${k} 0 V4 L${l} 14" stroke="${c}" stroke-width="1.5" fill="none"/><circle cx="${l}" cy="14" r="3" fill="${c}"/>`).join('')
 }
 place();window.onresize=place
 if(selected===null)selected=rows[0].i
 function detail(i){
 let {v,from,to}=rows.find(a=>a.i===i)
 document.querySelectorAll('[data-i]').forEach(el=>el.classList.toggle('chosen',+el.dataset.i===i))
 $('#inspect').innerHTML=`<b>${names[i]} · ${val(r,i)}</b><p>${display[i]==='Unknown'?'The model filled in '+replacements[i]+'. ':''}This step ${v<0?'lowers':'raises'} the ${mode?'score':'estimate'} by <strong class="${v<0?'down':'up'}">${delta(v).slice(1)} ${mode?'log-odds units':'percentage points'}</strong>.</p><b>${out(from)} → ${out(to)}</b>`
 }
 document.querySelectorAll('[data-i]').forEach(el=>{let i=+el.dataset.i;el.onmouseenter=el.onfocus=()=>detail(i);el.onclick=()=>detail(selected=i);el.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el.click()}}})
 $('.board').onmouseleave=()=>detail(selected);detail(selected)
 $('#guide').innerHTML='Start at the <b>dashed line</b> and follow the arrows from top to bottom. The <b style="color:var(--mint)">solid mint line</b> marks the final '+(mode?'score.':'prediction.')
 if(stat) $('#guide').innerHTML='<b>E[f(X)]</b> is the expected model output over the background dataset. <b style="color:var(--mint)">f(x)</b> is the model output for the selected observation. Both use '+(score?'log-odds.':'probability.')
 $('#hint').textContent=mode?'Follow the direction of each step. The final score converts to '+pct(r.p)+'.':'Each arrow starts where the last one ended. Changes are in percentage points (pp).'
 $('#foot').textContent=(stat?'E[f(X)] + Σ SHAP = f(x) · '+out(base)+' + ('+delta(sum(vals))+' '+unit()+') = '+out(total)+' · ':'')+'The steps explain the model’s calculation for this example. They do not show cause and effect. '+(mode===2?'The correlation estimate is approximate, especially for categories.':'Displayed values are rounded.')
}
function send(type,extra){parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')}
function resize(){send('setFrameHeight',{height:Math.ceil(document.querySelector('main').getBoundingClientRect().height)+3})}
window.addEventListener('message',event=>{
 if(event.source===parent && event.data.type==='streamlit:render'){render(event.data.args);resize()}
})
new ResizeObserver(resize).observe(document.querySelector('main'))
send('componentReady',{apiVersion:1})
</script></html>"""

        @st.cache_resource
        def waterfall_folder(html):
            folder = TemporaryDirectory(prefix="cleveland_waterfall_")
            (Path(folder.name) / "index.html").write_text(html, encoding="utf-8")
            return folder

        directory = waterfall_folder(waterfall_html)
        waterfall = declare_component("cleveland_waterfall", path=directory.name)
        waterfall(
            base=float(bases[0]), vals=values[0].tolist(), probability=result["probability"],
            method=method, score=units == "log-odds", stat=not plain,
            display=[formatted(f, row.at[0, f]) for f in FEATURES],
            replacements=[formatted(f, filled[f]) for f in FEATURES],
            key="live_waterfall",
        )

        # Build the preview and the PDF from the same live SHAP values.
        # The browser draws the report locally. No profile is saved to disk.
        if export_requested:
            report_data = {
                "id": active_id, "p": result["probability"], "present": bool(result["class"]),
                "model": evidence["selected_model"], "train": evidence["train_rows"],
                "test": evidence["test_rows"], "stat": not plain,
                "mode": 2 if method == "correlation" else int(units == "log-odds"),
                "base": float(bases[0]), "vals": values[0].tolist(),
                "row": list(profile),
                "used": [formatted(f, filled[f]) for f in FEATURES],
            }

            @st.dialog("Prediction report", width="large")
            def show_report(payload):
                template = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<style>
*{box-sizing:border-box}body{margin:0;background:#101e26;color:#f3f7fa;font:16px 'Segoe UI',Arial,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:6px 6px 12px;gap:5px}
a{background:#70e1cf;color:#102c39;border-radius:6px;padding:11px 16px;font-weight:bold;text-decoration:none}
#pages{height:calc(100vh - 62px);overflow:auto;padding:0 6px}svg{display:block;width:100%;margin-bottom:14px;background:white}
</style>
<header><span id="run"></span><a id="download">Download PDF</a></header><div id="pages"></div>
<script>
const active=REPORT_DATA
const {stat,mode}=active
const names=['Age','Sex','Chest pain','Blood pressure','Cholesterol','Blood sugar >120','Resting ECG','Max heart rate','Exercise angina','ST depression','ST slope','Vessel count','Stress test']
const sum=a=>a.reduce((s,v)=>s+v,0),pct=x=>(100*x).toFixed(1)+'%',t=(a,b)=>stat?b:a
const rid=r=>'Run '+String(r.id).padStart(2,'0'),out=v=>mode?v.toFixed(3):pct(v)
const delta=v=>(v<0?'-':'+')+Math.abs(v*(mode?1:100)).toFixed(mode?3:2)

function report(){
const r=active, {base,vals}=r,total=base+sum(vals),unknown=r.row.filter(v=>v==null).length
const navy='#102c39',ink='#223e4b',teal='#07796e',sub='#486373',light='#e9f5f3',blue='#2367ac',pink='#b63261'
const pages=[],previews=[],ctx=document.createElement('canvas').getContext('2d')
let pdf='',svg=''
const rgb=c=>c.match(/[0-9a-f]{2}/gi).map(h=>(parseInt(h,16)/255).toFixed(3)).join(' ')
function rect(x,y,w,h,c){pdf+=rgb(c)+' rg '+x+' '+(792-y-h)+' '+w+' '+h+' re f\n';svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`}
function measure(s,size,b){ctx.font=(b?'bold ':'')+size+'px Arial';return ctx.measureText(s).width}
function txt(x,y,s,size=11,b=false,c=ink,align=0){
 s=String(s).replace(/[–−]/g,'-').replace(/’/g,"'").replace(/[^ -~]/g,' ')
 x-=measure(s,size,b)*align
 pdf+=`BT /${b?'B':'A'} ${size} Tf ${rgb(c)} rg ${x} ${792-y} Td (${s.replace(/[\\()]/g,'\\$&')}) Tj ET\n`
 svg+=`<text x="${x}" y="${y}" fill="${c}" font-family="Arial,sans-serif" font-weight="${b?700:400}" font-size="${size}">${s.replaceAll('&','&amp;').replaceAll('<','&lt;')}</text>`
}
function para(y,s,size=11,c=ink){let line='';for(let w of s.split(' ')){if(measure(line+w,size,false)>518){txt(44,y,line.trim(),size,false,c);y+=size*1.4;line=''}line+=w+' '}txt(44,y,line.trim(),size,false,c);return y}
// Build both pages with the same timestamp and letter-size coordinates.
const stamp=new Date().toLocaleString('en-CA',{year:'numeric',month:'short',day:'numeric',hour:'numeric',minute:'2-digit',timeZoneName:'short'})
function start(i){
 pdf='';svg='';rect(0,0,612,792,'#ffffff');rect(0,0,612,5,teal)


txt(44,37,'Heart Disease Explorer',16,true,navy);txt(44,54,'Coronary Artery Disease Prediction using SHAP Explanations and Fairness Analysis',9,false,sub)
 txt(375,37,rid(r)+'   /   '+(stat?'Statistical':'Plain language'),10,true,teal,1);txt(568,37,stamp,9,false,sub,1)
 rect(44,69,524,1,'#cadbdf');rect(44,745,524,1,'#cadbdf')
 txt(44,763,'UCI Cleveland Heart Disease   /   Educational use only',9,true,sub)
 txt(568,763,i+'   /   2',10,true,teal,1)
}
function end(){pages.push(pdf);previews.push('<svg viewBox="0 0 612 792" role="img" aria-label="Report page '+(pages.length)+'">'+svg+'</svg>')}
start(1)
txt(44,107,'Prediction summary',25,true,navy)
rect(44,125,524,69,light);rect(44,125,4,69,teal)
for(let [x,title,v] of [[60,'CAD PROBABILITY',pct(r.p)],[216,'PREDICTED CLASS',r.present?'Present':'Absent'],[386,'MODEL',r.model]]){
 txt(x,146,title,9,true,sub);txt(x,177,v,x===60?24:17,true,x===60?teal:navy)
}
let side=r.present?'above':'at or below'
para(219,t('The model estimates a '+pct(r.p)+' probability that coronary artery disease (CAD) was recorded for this example profile. The estimate falls '+side+' the 50% cutoff, so the model classifies the profile as disease '+(r.present?'present':'absent')+'.',r.model+' estimated a probability of '+pct(r.p)+' for the positive class (recorded CAD present). The fitted classifier assigned class '+(r.present?'1 (present)':'0 (absent)')+' using its default 0.50 decision threshold.'))
txt(44,283,'Measurements used',16,true,navy)
para(303,unknown?'Where a measurement was unavailable, the model used the median for numbers or the most common category in the training data. These values are marked as replacements below.':'All 13 measurements were available for this prediction.',10.5,sub)
rect(44,337,524,23,navy)
txt(53,352,'Measurement',10,true,'#ffffff');txt(326,352,'Value used by the model',10,true,'#ffffff')
const labels=['Age (years)','Sex recorded in the dataset','Chest pain type','Resting blood pressure (mm Hg)','Serum cholesterol (mg/dL)','Fasting blood sugar above 120 mg/dL','Resting ECG','Maximum heart rate (beats/min)','Exercise-induced angina','ST depression during exercise','ST segment slope at peak exercise','Vessels visible on fluoroscopy','Thallium stress-test result']
const display=i=>String(r.used[i]).replace('Probable/definite LV hypertrophy','Probable/definite LVH')
for(let i=0;i<13;i++){
 let y=360+i*20,miss=r.row[i]==null
 if(miss||i%2===0)rect(44,y,524,20,miss?light:'#f1f5f7')
txt(53,y+14,labels[i],10);txt(326,y+14,miss?String(r.used[i])+'  (replacement for missing input)':display(i),10,miss,miss?teal:ink)

}
txt(44,653,'What the result means',15,true,navy)
para(675,'The model learned from '+r.train+' historical Cleveland records. It estimates disease status at the time of the original assessment. It cannot diagnose heart disease, rule it out or predict whether someone will develop it in the future.')
end()
start(2)
txt(44,107,'How the model reached its prediction',23,true,navy)
const method=['Probability SHAP','Standard SHAP','Correlation-aware SHAP'][mode]
txt(44,131,method+'   /   '+(mode?t('Model score (log-odds)','Log-odds'):'Percentage points'),11,true,teal)
let intro=mode?('The model converts a final score of '+out(total)+' to a probability of '+pct(r.p)+'. '+(mode===1?'Standard SHAP treats the inputs independently when assigning each part of the score.':'This method estimates how related inputs share credit. The adjustment is approximate, particularly for categories.')):'The average prediction across the '+r.train+' background records was '+out(base)+'. The measurements together '+(total<base?'lowered':'raised')+' this estimate by '+Math.abs(100*(total-base)).toFixed(1)+' percentage points, giving a final probability of '+pct(r.p)+'.'
para(152,(stat||mode)?intro:'The model starts at '+out(base)+', its average prediction across the '+r.train+' training records used for comparison. Each step adds or subtracts percentage points to reach '+pct(r.p)+'.',10.5)
let cur=base,ordered=vals.map((v,i)=>({i,v})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v)),pts=[cur]
for(let o of ordered){o.a=cur;cur+=o.v;o.b=cur;pts.push(cur)}
let min=Math.min(...pts),x=v=>232+239*(v-min)/Math.max(1e-9,Math.max(...pts)-min)
rect(44,199,524,23,navy);txt(53,214,'Measurement',10,true,'#ffffff');txt(351,214,'Contribution',10,true,'#ffffff',.5);txt(559,214,mode?'Change (log-odds)':'Change (pp)',10,true,'#ffffff',1)
rect(425,123,9,9,blue);txt(440,131,'Decrease',10,true,ink);rect(504,123,9,9,pink);txt(519,131,'Increase',10,true,ink)
for(let a=227;a<448;a+=6)rect(x(base),a,1,3,sub);rect(x(total),227,1.4,221,teal)
ordered.forEach(({i,v,a,b},j)=>{
 let y=227+j*17,c=v<0?blue:pink,l=x(a),u=x(b),dir=Math.sign(v),back=u-dir*Math.min(5,Math.abs(l-u)*.45)
 txt(52,y+12,names[i],10);txt(559,y+12,delta(v),10,true,c,1)
 let points=[[l,y+4],[back,y+4],[u,y+9],[back,y+14],[l,y+14]]
 pdf+=rgb(c)+' rg '+points.map(([xx,yy],i)=>xx+' '+(792-yy)+(i?' l':' m')).join(' ')+' h f\n'
 svg+='<polygon fill="'+c+'" points="'+points.map(p=>p.join(',')).join(' ')+'"/>'
})
const orig=x(base),finish=x(total),mid=(orig+finish)/2,sign=finish>=orig?1:-1
function endpoint(x0,x1,value,label,color){
 pdf+=rgb(color)+' RG 0.9 w '+x0+' 344 m '+x1+' 335 l S\n'
 svg+='<line x1="'+x0+'" y1="448" x2="'+x1+'" y2="457" stroke="'+color+'"/>'
 rect(x1-1.5,455,3,3,color)
 txt(x1,472,out(value),13,true,color,.5);txt(x1,485,label,9.5,true,color,.5)
}
let close=Math.abs(orig-finish)<121
endpoint(orig,close?mid-sign*60:orig,base,stat?'E[f(X)]':'Background average',sub)
endpoint(finish,close?mid+sign*60:finish,total,stat?'f(x)':mode?'Final score':'Final prediction',teal)
 
txt(44,513,'Which measurements mattered most?',15,true,navy)
let y=534
for(let direction of [-1,1]){
 let top=ordered.filter(o=>o.v*direction>1e-9).slice(0,3)
 if(!top.length)continue
 let first=top[0],i=first.i
 const field=k=>names[k].toLowerCase().replace(/^st /,'ST ').replace('ecg','ECG').replace('blood sugar >120','fasting blood sugar status')
 const entered=r.row[i]==null?'model replacement: '+(r.used[i]):display(i)
 const change=direction<0?'decrease':'increase'
 let sentence='The largest '+change+' came from '+field(i)+' ('+entered+'), which '+(direction<0?'lowered':'raised')+' the '+(mode?'score':'estimate')+' by '+delta(first.v).slice(1)+(mode?' log-odds units.':' percentage points.')
 if(top.length>1)sentence+=' Smaller contributions in the same direction came from '+top.slice(1).map(o=>field(o.i)+' ('+delta(o.v)+')').join(' and ')+'.'
 y=para(y,sentence,10.1)+20
}
txt(44,645,'Scope and limitations',15,true,navy)
para(665,'These contributions describe how the model used this profile. They do not show that a measurement caused disease or that changing it would change someone’s health. The model was evaluated on '+r.test+' held-out records and has not been validated for clinical use.',10.5)
txt(44,727,'Source: UCI Machine Learning Repository, Heart Disease (Cleveland).  doi:10.24432/C52P4X',9,false,sub)
end()
// Write the two vector pages with embedded drawing instructions and selectable text.
let stream=s=>'<< /Length '+s.length+' >>\nstream\n'+s+'endstream'
let objects=['<< /Type /Catalog /Pages 2 0 R >>','<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>',...['Helvetica','Helvetica-Bold'].map(font=>'<< /Type /Font /Subtype /Type1 /BaseFont /'+font+' >>')]
pages.forEach((s,i)=>objects.push('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /A 3 0 R /B 4 0 R >> >> /Contents '+(6+i*2)+' 0 R >>',stream(s)))
let file='%PDF-1.4\n',offset=[]
objects.forEach((s,i)=>{offset.push(file.length);file+=(i+1)+' 0 obj\n'+s+'\nendobj\n'})
let startX=file.length
file+='xref\n0 9\n0000000000 65535 f \n'+offset.map(v=>String(v).padStart(10,'0')+' 00000 n \n').join('')+'trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n'+startX+'\n%%EOF'
return [new Blob([Uint8Array.from(file,c=>c.charCodeAt(0))],{type:'application/pdf'}),previews]
}

const [blob,preview]=report()
document.querySelector('#run').textContent=rid(active)+' · 2 pages'
document.querySelector('#pages').innerHTML=preview.join('')
const link=document.querySelector('#download')
link.href=URL.createObjectURL(blob)
link.download='Heart_Disease_Run_'+String(active.id).padStart(2,'0')+'.pdf'
window.addEventListener('pagehide',()=>URL.revokeObjectURL(link.href))
</script></html>"""
                data = json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
                st.components.v1.html(template.replace("REPORT_DATA", data), height=610)

            show_report(report_data)

    # Scroll only after an explicit action. Method and language switches
    # leave the user's position intact.
    if action or generate:
        target = "profile" if action == "edit" or not result else "run_result"
        st.components.v1.html(
            """<script>
            const doc = window.parent.document;
            const target = doc.querySelector('.st-key-TARGET');
            const details = doc.querySelector('.st-key-run_history details');
            if (details) details.open = false;
            if (target) {
              target.style.scrollMarginTop = '78px';
              target.scrollIntoView({block:'start'});
            }
            </script>""".replace("TARGET", target), height=0,
        )

elif page == "Fairness & bias":
    # Reuse the existing title, notice and sidebar. All five views share one component.
    from tempfile import TemporaryDirectory
    from streamlit.components.v1 import declare_component

    page_heading("Fairness & bias")
    report_path = ROOT / "results" / "fairness.json"
    if not report_path.exists():
        st.error("Missing results/fairness.json. Restore the saved report or run fairness_analysis.py locally.")
        st.stop()
    audit = json.loads(report_path.read_text(encoding="utf-8"))
    # Prevent accidental reuse of the audit after retraining or changing the split.
    data_text = (ROOT / "data" / "cleveland.csv").read_text(encoding="utf-8")
    if (audit["fingerprint"] != evidence["model_sha256"]
            or audit["data_hash"] != hashlib.sha256(data_text.encode()).hexdigest()):
        st.error("The fairness results belong to another model or dataset. Regenerate and review the audit.")
        st.stop()

    # All calculations were saved offline. No model training or row-level data in this view.
    fairness_html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name=viewport content="width=device-width, initial-scale=1"><title>Fairness &amp; bias | Heart Disease Explorer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101e26;color:#f2f7fa;font:16px/1.48 'Segoe UI',Arial,sans-serif;--mint:#70e1cf;--blue:#83bcfa;--orange:#f6b57e;--muted:#c1d2da;--edge:#304954;--card:#172e38;--rail:#0b161c;color-scheme:dark}button,input,select{font:inherit;color:inherit;cursor:pointer}button,select{border:1px solid transparent;border-radius:6px;background:#203642;padding:8px 14px}button:hover,select:hover{border-color:var(--mint)}:focus-visible{outline:3px solid #e9f6ff;outline-offset:2px}button[aria-pressed=true]{background:var(--mint);color:#08212b;font-weight:650}a{color:var(--mint);text-underline-offset:3px}header{height:54px;background:#071116;display:flex;align-items:center;gap:12px;padding:0 22px;position:sticky;top:0;z-index:10;font-size:17px}header img{width:35px;height:35px}header small{margin-left:auto}aside{width:274px;position:fixed;top:54px;bottom:0;overflow:auto;padding:24px 18px;background:var(--rail)}aside h2{font: bold 32px/1.05 Georgia,serif;margin:0 0 12px}aside p{font-size:15px}aside a{display:block;text-decoration:none;color:#eaf5fa;padding:8px 12px;border-left:3px solid transparent;font-size:15px}aside a:hover,aside a.on{border-color:var(--mint);background:#163539;color:var(--mint);border-radius:4px}aside .over{margin:22px 0 8px}aside hr{border:0;border-top:1px solid var(--edge);margin:20px 0}main{margin-left:274px;padding:32px clamp(22px,3.2vw,65px) 50px;max-width:1700px}h1,h2,h3,h4,p{margin:0}h1{font-size:clamp(27px,2.3vw,36px);line-height:1.22;margin:7px 0}h2{font-size:22px;line-height:1.25}h3{font-size:18px}p{color:var(--muted);margin:6px 0 12px}small,.sub{font-size:14px;color:var(--muted)}.over{font-size:13px;text-transform:uppercase;font-weight:bold;letter-spacing:1px;color:var(--mint)}.seg,.row,.flex,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.row{justify-content:space-between}.seg{background:var(--card);padding:4px;gap:4px;border-radius:8px;flex-wrap:nowrap}.seg button{flex:1;white-space:nowrap;background:transparent;padding:7px 15px;font-size:15px}.seg button[aria-pressed=true]{background:var(--mint)}aside .seg button{padding:7px 10px}.strip{border-left:4px solid var(--mint);background:var(--rail);border-radius:6px;padding:13px 17px;margin:16px 0 20px}.strip b{color:var(--mint)}.overview{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-bottom:20px}.tile,.card{background:var(--card);border-radius:8px;padding:17px 20px}.tile{border-top:3px solid var(--mint)}.tile strong{display:block;font-size:30px;line-height:1.3;margin:4px 0}.tile small{display:block}.tile:nth-child(2) strong,.blue{color:var(--blue)}.tile:nth-child(3) strong,.orange{color:var(--orange)}.mint{color:var(--mint)}.scope{scroll-margin-top:65px;position:sticky;top:54px;background:#101e26;z-index:4;padding:10px 0;border-bottom:1px solid var(--edge)}section{padding:23px 0 26px;border-bottom:1px solid var(--edge);scroll-margin-top:142px}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:15px}.legend{font-size:14px;color:var(--muted)}input{accent-color:var(--mint);width:16px;height:16px;vertical-align:middle}.barrow{display:grid;grid-template-columns:78px 1fr 66px;align-items:center;gap:10px;margin:14px 0 7px}.track{height:12px;border-radius:3px;position:relative;background:#304a56}.bar{background:var(--tint);height:100%;border-radius:3px;min-width:0}.ci{height:2px;background:white;position:absolute;top:5px;box-shadow:0 0 2px #10202b}.ci:before,.ci:after{content:"";width:2px;height:10px;top:-4px;background:white;position:absolute}.ci:after{right:0}.marker{position:absolute;height:10px;width:10px;border-radius:50%;background:var(--tint);border:2px solid white;top:1px;transform:translateX(-50%)}.barrow b{text-align:right;color:var(--tint)}.barrow span small{display:block;font-size:13px}.ax{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin:0 76px 12px 88px}.ciText{font-size:13px;color:var(--muted);margin:-4px 0 6px 88px}.card p{font-size:15px;margin:5px 0}.note{border-left:3px solid var(--orange);padding:9px 14px;margin-top:16px;background:#242c2e;color:#f5e4d2;border-radius:3px;font-size:15px}.insight{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin:15px 0 0}.insight p{margin-bottom:0}.matrices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.matrix{display:grid;grid-template-columns:25% 1fr 1fr;gap:6px;margin-top:12px;align-items:stretch}.axis{display:grid;align-content:center;text-align:center;font-size:14px;color:var(--muted)}.side{text-align:left}.matrix button{display:grid;align-content:center;gap:0;padding:7px 4px;background:#1d4445;color:var(--mint);font-size:14px}.matrix button.bad{background:#3a302c;color:var(--orange)}.matrix button b{font-size:24px}.matrix button span{color:white}.matrix button.active{border-color:currentColor;box-shadow:inset 0 0 0 1px currentColor}.read{margin-top:12px;padding:12px 15px;border-radius:6px;background:#0a161b}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;font-size:15px;font-variant-numeric:tabular-nums}th,td{padding:10px 14px;border-bottom:1px solid var(--edge);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:var(--card);color:var(--mint);font-size:14px}td:last-child{color:var(--mint);font-weight:600}tr:hover{background:#142933}td small{font-size:12px;margin-left:6px}tr.hi{background:#163339}.gap{font-size:30px;color:var(--mint);font-weight:bold}.odds{display:grid;grid-template-columns:minmax(200px,1fr) 2.6fr;align-items:center;gap:22px}.odds p{margin:4px 0}.odds .card{text-align:center}.limits{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:18px 0 0}.limits p{font-size:15px}.limits h3{color:var(--mint)}details{border:1px solid var(--edge);padding:12px 16px;border-radius:6px;margin-top:14px}summary{cursor:pointer;font-weight:bold}footer{margin-top:16px;font-size:14px;color:var(--muted)}.tag{padding:4px 9px;background:#213d45;color:var(--mint);border-radius:4px;font-size:13px}.meta{font-size:14px;color:var(--muted)}#modeNote{font-size:14px}.onlymobile{display:none}
@media(max-width:1200px){aside{width:228px}aside h2{font-size:28px}main{margin-left:228px;padding:24px 20px}.card,.tile{padding:14px}.barrow{font-size:14px}.matrix button{font-size:13px}.row{gap:7px}.meta{font-size:13px}}
@media(max-width:1000px){aside{position:static;width:auto;padding:8px 16px}aside>*:not(.lang):not(.seg){display:none}aside .lang{display:none}aside .seg{max-width:280px;margin:auto}main{margin:0}header{height:45px;font-size:15px}header small{display:none}.scope{top:45px}.limits{grid-template-columns:1fr;gap:2px}}
@media(max-width:760px){.twocol,.insight,.matrices,.odds{grid-template-columns:1fr;gap:12px}.overview{gap:6px}.tile{padding:10px}.tile strong{font-size:22px}.tile small{font-size:12px}.tile span{font-size:14px}.scope .meta{display:none}main{padding:18px 12px}.seg button{padding:7px 10px}.scope{gap:4px}.scope .seg{width:100%}.scope h3{font-size:15px}h2{font-size:20px}.card{padding:12px}.matrix button span{font-size:12px}.matrix .axis{font-size:12px}.matrix{grid-template-columns:22% 1fr 1fr}.ax{font-size:11px}.barrow{grid-template-columns:71px 1fr 57px}.ax{margin:0 67px 12px 81px}.tile{overflow-wrap:anywhere}section{scroll-margin-top:160px}th,td{padding:8px}th:first-child,td:first-child{position:sticky;left:0;background:#172e38;white-space:normal;min-width:125px}#modeNote{display:none}}
[hidden]{display:none!important}body{scroll-behavior:smooth}main{padding-top:27px}.scope{position:static;padding-top:0}section{padding:17px 0;border:0}.seg button{font-size:14px}.over{margin-bottom:6px}aside a{margin:4px 0;padding:10px 8px}aside a span{font-size:12px;margin-right:12px;color:var(--mint)}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.comparison-row{display:grid;grid-template-columns:68px minmax(0,1fr) 65px;gap:8px;align-items:center;margin:10px 0}.comparison-row i{display:block;height:12px;background:#314b57;border-radius:3px}.comparison-row i span{display:block;height:100%;border-radius:3px}.comparison-row b{text-align:right}.chosen{background:#214147}.heat{display:grid;grid-template-columns:85px repeat(4,minmax(0,1fr));gap:7px;align-items:center;text-align:center;margin:14px 0}.heat button{padding:13px 4px;min-height:83px;display:grid;align-content:center;justify-items:center;border:2px solid transparent;color:white}.heat button[aria-pressed=true],.heat button:hover{border-color:white}.heat b{font-size:26px;line-height:1.2}.heat small{color:inherit;font-size:13px;font-weight:400}.heat .female{text-align:left;font-weight:600}.heat .zero{background:#372929;color:#ffc0a4}.heat .one{background:#483729;color:#ffca91}.heat .many{background:var(--tone)}.project{display:grid;grid-template-columns:minmax(0,2.4fr) minmax(232px,1fr);gap:26px;align-items:start;margin:20px 0}.big{font-size:34px;color:var(--mint);font-weight:bold;display:block;margin-top:6px}.kicker{font-size:13px;color:var(--mint);font-weight:650;text-transform:uppercase;letter-spacing:1px}.mini{font-size:14px;margin:0}.footnav{margin-top:20px;border-top:1px solid var(--edge);padding-top:16px}.footnav button{background:var(--mint);color:#0d2029;font-weight:650}.heatnote{background:var(--card);border-radius:7px;padding:13px 17px}.heatnote p{margin:3px 0}.few{color:var(--orange)}.bars{display:grid;grid-template-columns:85px 1fr;gap:8px;margin:18px 0;align-items:center}.bars i{display:block;height:14px;margin:5px 0;border-radius:2px}.bars>div>div{display:flex;gap:9px;align-items:center;font-size:14px}.bars b{font-size:14px}.sidepanel{border-top:3px solid var(--mint)}#mobile{display:none}#partsel{justify-content:space-between}.seg{flex-wrap:wrap}.strip{margin-bottom:12px}.matrix button[aria-pressed=true]{background:#1d4445}.matrix button.bad[aria-pressed=true]{background:#3a302c}.scroll td:last-child{color:#e1f4f1}#tab3 .scroll td:last-child{color:var(--mint)}#tab4 section{padding-bottom:6px}.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}.row h2{margin-bottom:4px}select{max-width:100%}
@media(max-width:920px){.project{grid-template-columns:1fr}.heat button{min-height:75px}}
@media(max-width:1000px){#mobile{display:block;margin:6px auto;max-width:100%}aside{display:flex;gap:6px;align-items:center;flex-wrap:wrap}aside .seg{flex-wrap:nowrap}}
@media(max-width:700px){.grid{grid-template-columns:1fr}.heat{grid-template-columns:54px repeat(4,1fr);gap:3px;font-size:12px}.heat button{padding:8px 0;min-height:66px}.heat b{font-size:20px}.heat small{font-size:11px}.seg button{padding:7px 8px;font-size:13px}.project{gap:12px}.heatnote{padding:10px}#parts{width:100%}#parts button{flex:1}#tab4 select{font-size:14px}header{padding:0 12px}}

#fnav{display:grid;grid-template-columns:repeat(5,1fr);gap:7px;margin:18px 0 22px}
#fnav button{padding:10px 4px;font-size:15px;line-height:1.25;background:#1e3641;border:1px solid #304a56;border-radius:5px}
#fnav button:hover{border-color:var(--mint)}
#fnav button[aria-pressed=true]{background:var(--mint);color:#071a22;font-weight:650}
#heading{font-size:25px;margin:0 0 5px}
.appmenu{margin-top:15px}.item{display:flex;gap:18px;align-items:center;padding:8px;border-left:3px solid transparent;margin:3px 0}.item span{font-size:13px}.active{color:var(--mint);font-weight:bold;background:#153437;border-radius:5px;border-color:var(--mint)}
.credits{font-size:15px}.credits strong{display:block;font-size:13px;color:var(--mint);margin-top:10px}
aside hr{margin:15px 0}aside .over{margin:12px 0 6px}
@media(min-width:1201px){aside{width:307px}main{margin-left:307px}}
@media(max-width:1200px){.item{font-size:14px;gap:9px}#fnav button{font-size:14px}}
@media(max-width:1000px){aside .lang{display:block;margin:0}aside .seg{margin:0}aside{justify-content:center}}
@media(max-width:750px){#fnav{display:flex;flex-wrap:wrap;gap:5px}#fnav button{flex:1 1 29%;font-size:13px}#heading{font-size:21px}.seg{max-width:100%}header small{display:none}}

main#top{margin:0;padding:0 1px 8px;max-width:none;display:flow-root}
#lead{color:var(--muted);max-width:100%;margin:6px 0 17px;font-size:16px}#lead b{color:white;font-weight:600}
#tab4 th,#tab4 td:first-child,#parity td:first-child{white-space:normal;text-wrap:balance;line-height:1.32}
#experiments th,#experiments td,#extra th,#extra td{padding:12px 9px}
#experiments td:first-child,#extra td:first-child{width:23%}
#experiments th{vertical-align:bottom}#tab4 select{max-width:100%}
#tab4 .comparison-row{grid-template-columns:65px minmax(0,1fr) 58px}
#tab4 .card{min-width:0}#tab4 .comparison-row i{display:block}
#tab3 .sub{line-height:1.5}#tab3 .note,#tab4 .note{line-height:1.5}
@media(max-width:1090px){#experiments{min-width:700px}#extra{min-width:570px}#tab4 .grid{grid-template-columns:1fr}}
@media(max-width:650px){#parity td,#parity th{padding:8px 5px;font-size:13px}.bars{grid-template-columns:60px 1fr}.bars>div>div{white-space:nowrap;font-size:12px}.bars i{max-width:48%}#tab4 select{width:100%}}
#tab4 .scroll + small {display:block;white-space:normal;overflow-wrap:anywhere;line-height:1.45;margin:9px 0 14px;height:auto}

body{overflow:hidden}#fnav{margin-top:0}
</style><main id=top><nav aria-label="Fairness sections" id=fnav><button data-j="1" aria-controls="tab1">Representation</button><button data-j="2" aria-controls="tab2">Group performance</button><button data-j="3" aria-controls="tab3">Fairness measures</button><button data-j="4" aria-controls="tab4">Bias mitigation</button><button data-j="5" aria-controls="tab5">Interpretation</button></nav><h2 id=heading></h2><p id=lead></p>
<div id=tab1>
<div class="row" id=partsel><h2 id=crosshead></h2><div class=seg id=parts><button>Training · 242</button><button>Test · 61</button><button>All · 303</button></div></div>
<div class=project><div>
<div class=row><b>Records with disease</b><small>Choose a cell to explore the counts</small></div>
<div class=heat id=heat></div><div class=legend><span><i class=swatch style="background:#d48776"></i>Zero cases</span><span><i class=swatch style="background:#edb27c"></i>One case</span><span><i class=swatch style="background:linear-gradient(90deg,#255973,#49afa6);width:48px"></i>More cases</span></div>
<div class=read aria-live=polite id=cellnote></div></div><div class="card sidepanel" id=concentration></div></div>
<div id=story class=heatnote></div>
<details><summary>View all counts by sex and age</summary><div class=scroll><table id=cross></table></div></details>
<details><summary>Show separate sex and age totals</summary><div class=scroll><table id=totals></table></div></details><div class=note><b>Why this matters for training.</b> Upweighting a record can give it more influence. It cannot supply an example of a woman under 45 with recorded disease when there are none in the training set.</div></div>
<div id=shared><div class="row scope"><h3>Compare by</h3><div class=seg id=groups><button>Recorded sex</button><button>Age group</button></div><span class=meta>Held-out test set &nbsp; · &nbsp; 50% cutoff</span></div></div>
<div id=tab2><div class=strip id=summary></div><div class=overview id=overview></div><section id=errors><div class=row><h2 id=errtitle></h2><label class=legend><input type=checkbox id=ci><span id=cilabel></span></label></div><div class=twocol id=charts></div><p hidden id=cinote></p><div class=insight id=insights></div><div class=note id=caution></div></section><section id=matrices><h2 id=mattitle></h2><p id=matintro></p><div id=matrixlist class=matrices></div><div class=read id=explain aria-live=polite></div></section><section id=metrics><div class=row><h2 id=mettitle></h2><label class=legend><input type=checkbox id=fractions checked>Show counts</label></div><p id=metintro></p><div class=scroll><table id=table></table></div><p id=modeNote></p><details><summary>How are these measures calculated?</summary><div id=definitions></div></details></section></div>
<div id=tab3><section><h2 id=dp></h2><p id=dptext></p><div class=legend><span class=blue>■ Recorded disease</span><span class=mint>■ Predicted disease</span></div><div id=rates class=bars></div><div class=scroll><table id=parity></table></div><p class=sub>Gaps use percentage points (pp). A gap of 0 and a ratio of 1 mean equal rates. Figures use unrounded values.</p><div id=rule class=note></div></section><section id=odds><h2 id=odtitle></h2><p id=odintro></p><div class=odds><div class=card id=gap></div><div id=odbody></div></div></section><div class=card id=opportunity></div></div>
<div id=tab4><div class=strip><b>Training experiment only.</b> Each comparison uses 242 training records, with 10 repeats of five-fold cross-validation. The deployed model and the 61 test predictions are unchanged.<br>Only 2 of 18 female disease cases in training fell outside ages 55–64. A smaller overall recall gap cannot tell us whether women across all ages benefited.</div><p id="ageScope"></p><section><div class=row><h2>Compare training approaches</h2><small style="color:var(--mint);font-weight:600">Average of 10 repeats</small></div><p>Each method used the same folds. Each record received one prediction from a model that had not trained on it in each repeat. All results below use the 242 training records, with the same folds for every method.</p><div class=scroll><table id=experiments></table></div><small>Recall gap = absolute difference in recall by sex, in percentage points (pp).</small></section><section><div class=row><h2>How did the gap change?</h2><select id=method aria-label="Comparison method"></select></div><p><span style="color:#84bbf8">■ Baseline</span> &nbsp; <span class=mint id=legend></span></p><div class=grid id=expcharts></div><p id=delta></p><div class=grid><div class=card><h3>Across all 10 repeats</h3><p id=wins></p></div><div class=card><h3>What about age?</h3><p id=age></p></div></div><details><summary>Show the fairness measures</summary><div class=scroll><table id=extra></table></div><p>Selection ratio divides the lowest positive prediction rate by the highest. Equalized odds difference is the larger of the true positive and false positive rate gaps. Ratios closer to one and gaps closer to zero indicate closer agreement. The four-fifths reference for selection rates cannot establish why groups differ.</p></details></section><details><summary>Methods and limitations</summary><p>The baseline reproduces the project’s median and mode imputation, numeric scaling, one-hot encoding and logistic regression. The two weighting approaches give equal total weight to each sex or each combination of sex and outcome, respectively. Weights are calculated inside each training fold.</p><p>Fairlearn 0.13.0 GridSearch used TruePositiveRateParity by recorded sex with 11 grid candidates, grid limit 2 and constraint weight 0.5. It balances classification error and disparity during training. It does not guarantee equal recall on new records. Age was monitored separately.</p><p>Five folds were stratified by sex and outcome for seeds 42–51. Predictions were pooled within each repeat. Gaps were calculated per repeat before averaging. These repeats reuse the same people and are not independent replications. The results describe this sample and cannot establish systematic bias or clinical suitability.</p></details></section><div class=note><b>What the experiment cannot tell us.</b> The constraint compared female and male recall across all ages. It cannot establish whether detection improved for younger women. There were no positive female training cases under 45 to evaluate.</div></div>
<div id=tab5><div class=strip><b>Recommendation</b> &nbsp; Retain the original classifier for this educational demonstration. The equal-opportunity experiment reduced the average recall gap but increased the average number of missed cases.</div>
<div class=grid><div class=card><h3>What changed?</h3><p>The gap narrowed in 9 of 10 repeats. Female recall improved in four and stayed the same in six. Male recall declined in nine. The average number of misses increased from 25.3 to 28.4 per 242 training records.</p></div><div class=card><h3>Who remains difficult to assess?</h3><p>The test set had just one female disease case below age 45, none at 45–54 and one at 65+. A single outcome can give a group a detection rate of 0% or 100%. With no cases, recall is undefined.</p></div></div><section id=limits><h2>Limits of the evidence</h2><div class=limits id=limitations></div><details><summary>Data, model and Fairlearn methods</summary><div id=methods></div></details></section><div class=note><b>Before changing the model</b> &nbsp; Decide which errors matter most and how much change is acceptable. Seek independent data with more women with recorded disease outside ages 55–64. Recheck both kinds of errors within the combined groups.</div></div>
<div class="row footnav"><small id=pagecount></small><button id=next></button></div><footer>Educational analysis only. This model cannot diagnose disease or estimate future risk. &nbsp; <a href="https://archive.ics.uci.edu/dataset/45/heart+disease" target="_blank" rel="noopener">UCI dataset</a></footer></main><script>const D=__REPORT__,$=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s)),t=(a,b)=>stat?b:a
let stat=false,age=false,sel=[0,1]
const pct=x=>x==null?'Unavailable':(100*x).toFixed(1)+'%',pp=x=>x==null?'Unavailable':(100*x).toFixed(1)+' pp',fmt=(k,x)=>x==null?'Unavailable':k==='f1'?x.toFixed(3):pct(x)
const source=()=>age?D.age:D.sex
function toggle(s,value){all(s+' button').forEach((b,i)=>b.setAttribute('aria-pressed',i===+value))}
function render(){
toggle('#groups',age)
 refresh()
 $('#summary').innerHTML=age?'<b>Age groups</b> &nbsp; Both missed cases were in the 55–64 group. This group also contained 18 of the 28 recorded disease cases.':'<b>Recorded sex</b> &nbsp; The model missed one case in each group. All six false alarms occurred in male records.'
 $('#overview').innerHTML=[['Test records','61','28 with disease · 33 without'],[t('Cases missed','False negatives'),'2 of 28',t('7.1% of recorded cases','False negative rate · 7.1%')],[t('False alarms','False positives'),'6 of 33',t('18.2% of records without disease','False positive rate · 18.2%')]].map(a=>'<div class=tile><span>'+a[0]+'</span><strong>'+a[1]+'</strong><small>'+a[2]+'</small></div>').join('')
 $('#errtitle').textContent=t('Where did the model make mistakes?','Group error rates')
 $('#cilabel').textContent=t('Show uncertainty','95% Wilson intervals')
 charts()
 $('#insights').innerHTML=age?`<div><b class=blue>Both misses were among ages 55–64</b><p>Of the 18 cases in this group, the model detected 16 and missed 2. The other groups each had only 3 or 4 cases.</p></div><div><b class=orange>Two false alarms among three records</b><p>Only three people aged 65+ had no recorded disease. The model flagged two of them. That gives the highest observed false alarm rate, 66.7%.</p></div>`:`<div><b class=blue>Same number missed, different rates</b><p>One miss among 7 female cases is 14.3%. One among 21 male cases is 4.8%. The gap is 9.5 percentage points.</p></div><div><b class=orange>False alarms differed by 30 percentage points</b><p>The model flagged 6 of 20 male records without disease and 0 of 13 female records without disease. Zero observed errors here does not guarantee zero future errors.</p></div>`
 $('#caution').innerHTML=age?'<b>Why sample size matters.</b> One fewer false alarm in the 65+ group would move its rate from 66.7% to 33.3%. A single record accounts for one third of that comparison.':'<b>Why sample size matters.</b> One additional missed female case would move the missed-case rate from 14.3% to 28.6%. The same change in the male group would move it from 4.8% to 9.5%.'
 $('#mattitle').textContent=t('What happened in each group?','Confusion matrices by '+(age?'age group':'recorded sex'))
 $('#matintro').textContent='Rows show the recorded outcome. Columns show the prediction. Select any cell for its count and share of that row.'
 matrices();table()
 $('#mettitle').textContent=t('Compare performance','Fairlearn MetricFrame by group')
 $('#metintro').textContent='The gap is the highest group value minus the lowest. Rate gaps are in percentage points (pp). The F1 gap uses the original 0–1 scale.'
 $('#modeNote').textContent='Each fraction shows the count and the number of relevant records. Unavailable means the denominator is zero. Gaps use unrounded values.'
 $('#definitions').innerHTML='<p><b>Accuracy</b> is the share of all predictions that were correct. <b>Precision</b> is the share of positive predictions confirmed by the recorded outcome. <b>Recall</b> is the share of recorded cases detected. <b>Specificity</b> is the share of records without disease correctly classified as absent.</p><p><b>F1</b> combines precision and recall as their harmonic mean, 2TP / (2TP + FP + FN). The <b>false negative rate</b> is the share of recorded cases missed. The <b>false positive rate</b> is the share of records without disease flagged by the model.</p>'
 $('#odtitle').textContent=t('Are the two error rates similar across groups?','Equalized odds')
 $('#odintro').textContent=t('Equalized odds asks whether groups have the same chance of a missed case when disease is present and the same chance of a false alarm when it is absent. Both comparisons matter.','Equalized odds requires equal true positive and false positive rates conditional on the recorded outcome. Comparing false negative rates is equivalent to comparing true positive rates because FNR = 1 − TPR.')
 const d=source()
 $('#gap').innerHTML='<div class=gap>'+pp(d.eo)+'</div><b>'+t('Largest error-rate gap','Equalized odds difference')+'</b>'
 $('#odbody').innerHTML='<p><b class=blue>Missed cases &nbsp; '+pp(d.gaps.fnr)+'</b> &nbsp; · &nbsp; <b class=orange>False alarms &nbsp; '+pp(d.gaps.fpr)+'</b></p><p>The larger gap comes from false alarms '+(age?'between ages 65+ and under 45.':'between male and female records.')+' '+t('The observed rates differ in this test set. More records would help establish whether the pattern persists.','Fairlearn’s worst-case difference is '+d.eo.toFixed(3)+' on the 0–1 scale. Zero would mean both observed gaps are zero. This statistic does not test significance.')+'</p>'
 $('#limitations').innerHTML='<div><h3>Evidence from one split</h3><p>These differences warrant investigation. They do not establish systematic bias or prove that the model is fair. A feature’s SHAP importance alone cannot answer either question.</p></div><div><h3>Missing perspectives</h3><p>The data record sex as male or female. Race, income and other socioeconomic circumstances are unavailable. We cannot assess differences along those dimensions.</p></div><div><h3>What to check next</h3><p>Repeat the evaluation on a larger independent sample with enough cases and non-cases in each group. Check whether the same patterns persist before considering changes to the model.</p></div>'
 $('#methods').innerHTML='<p>The saved logistic regression model learned from 242 of 303 Cleveland records. Its preprocessing and decision rule stayed fixed. The 61 test predictions reproduce 26 true positives, 2 false negatives, 6 false positives and 27 true negatives.</p><p>Fairlearn '+D.version+' MetricFrame calculated results separately for recorded sex and age. Each record appears once in each analysis. Age groups use boundaries at 45, 55 and 65 years. The age and sex results describe the same records and must not be added together.</p><p>The optional 95% Wilson intervals describe individual binomial rates under independent sampling. They do not measure uncertainty in the group gaps or account for the training split, selection or representation. This page uses the original 50% cutoff regardless of slider changes in Model Evaluation.</p><p>Source snapshot · <a href="https://github.com/HaritunC/BDA700-Milestone2/tree/b357c9a540ab72e4e99caab260a24e36cfd61cf7">GitHub b357c9a</a> · data/cleveland.csv · classification_model.joblib · results/evaluation.json</p>'
 labelsB()
}
function charts(){
 const intervals=$('#ci').checked
 $('#charts').innerHTML=['fnr','fpr'].map((k,j)=>{
 const den=j?'absent':'cases',num=j?'fp':'fn',d=source()
 return `<div class=card style="--tint:var(--${j?'orange':'blue'})"><div class=row><h3>${j?t('False alarms','False positive rate'):t('Missed cases','False negative rate')}</h3><span class=tag>Gap ${pp(d.gaps[k])}</span></div><p>${j?'Among records without disease':'Among records with disease'}</p>`+d.rows.map(r=>{
 const ci=r[k+'_ci']
 return `<div class=barrow><span>${r.group}<small>${r[num]} of ${r[den]}</small></span><div class=track><div class=bar style="width:${100*(r[k]??0)}%"></div>${intervals&&ci?'<div class=ci style="left:'+100*ci[0]+'%;width:'+100*(ci[1]-ci[0])+'%"></div><div class=marker style="left:'+100*r[k]+'%"></div>':''}</div><b>${pct(r[k])}</b></div>`+(intervals&&ci?'<div class=ciText>95% interval &nbsp; '+pct(ci[0])+' to '+pct(ci[1])+'</div>':'')
 }).join('')+'<div class=ax><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>'
 }).join('')
 $('#cinote').hidden=!intervals
 $('#cinote').textContent='The dot marks the observed rate. The white line shows a 95% Wilson interval for that rate. Wider intervals reflect less precision. These intervals do not test whether groups differ.'
}
function matrices(){
 const labels=t(['Detected','Missed','False alarm','Correct absence'],['True positives','False negatives','False positives','True negatives'])
 $('#matrixlist').innerHTML=source().rows.map((r,i)=>{
 function cell(j){let k=['tp','fn','fp','tn'][j];return `<button class="${j===1||j===2?'bad':''}" aria-label="${r.group}, ${labels[j]}, ${r[k]}" onclick="selectCell(${i},${j})"><b>${r[k]}</b><span>${labels[j]}</span></button>`}
 return `<div class=card><div class=row><h3>${r.group}</h3><small>${r.n} records · ${r.cases} with disease</small></div><div class=matrix><div></div><div class=axis>Predicted present</div><div class=axis>Predicted absent</div><div class="axis side">Recorded present</div>${cell(0)}${cell(1)}<div class="axis side">Recorded absent</div>${cell(2)}${cell(3)}</div></div>`
 }).join('');selectCell(...sel)
}
function selectCell(i,j){
 sel=[i,j];let r=source().rows[i],n=j<2?r.cases:r.absent,val=r[['tp','fn','fp','tn'][j]]
 all('.matrix button').forEach((b,k)=>{b.classList.toggle('active',i*4+j===k);b.setAttribute('aria-pressed',i*4+j===k)})
 $('#explain').innerHTML='<b>'+r.group+' · '+['True positives','False negatives','False positives','True negatives'][j]+'</b> &nbsp; '+val+' of '+n+' records '+(j<2?'with':'without')+' disease '+(n?'('+pct(val/n)+')':'(unavailable)')+' were classified as '+(j%2?'absent':'present')+'.'
}
function table(){
 let d=source(),show=$('#fractions').checked
 let defs=[['n','Records'],['cases','Disease present'],['absent','Disease absent'],['accuracy',t('Correct overall','Accuracy'),'n'],['precision',t('Positive predictions confirmed','Precision'),'pos'],['recall',t('Cases detected','Recall / sensitivity'),'cases'],['specificity',t('Absences correctly identified','Specificity'),'absent'],['f1','F1 score'],['fpr',t('False alarm rate','False positive rate'),'absent'],['fnr',t('Missed case rate','False negative rate'),'cases']]
 $('#table').innerHTML='<thead><tr><th>Measure</th>'+d.rows.map(r=>'<th>'+r.group+'</th>').join('')+'<th>Gap</th></tr></thead><tbody>'+defs.map(([k,name,den],i)=>{
 let gap=d.gaps[k]
 return '<tr class="'+(i>=8?'hi':'')+'"><td>'+name+'</td>'+d.rows.map(r=>{
 let total=den==='pos'?r.tp+r.fp:r[den],a={accuracy:r.tp+r.tn,precision:r.tp,recall:r.tp,specificity:r.tn,fpr:r.fp,fnr:r.fn}
 return '<td>'+(i<3?r[k]:fmt(k,r[k]))+(show&&den?'<small>'+a[k]+'/'+total+'</small>':'')+'</td>'
 }).join('')+'<td>'+(i<3?gap:k==='f1'?fmt(k,gap):pp(gap))+'</td></tr>'
 }).join('')+'</tbody>'
}

all('#groups button').forEach((b,i)=>b.onclick=()=>{age=!!i;sel=age?[2,1]:[0,1];render()})
$('#ci').onchange=charts;$('#fractions').onchange=table
const {rep,means,runs}=D.experiment,makeTable=(heads,rows)=>'<thead><tr>'+heads.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>'
function cohort(i){part=i;heatmap()
 document.querySelectorAll('#parts button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
 let data=rep.filter(r=>r.partition===['train','test','all'][i]),names=data.filter(r=>r.breakdown==='Age').map(r=>r.group)
 $('#story').textContent=['The training set contains 77 female and 165 male records. Disease was recorded in 18 female and 93 male records.','The test set contains 20 female and 41 male records. Only seven female records have disease, including one under age 45.','The full dataset contains 97 female and 206 male records. Disease was recorded in 25 female and 114 male records.'][i]
 $('#cross').innerHTML=makeTable(['Age','Female · absent','Female · present','Male · absent','Male · present','Total'],names.map(n=>{let a=data.filter(r=>r.group.endsWith('/ '+n)),[f,m]=a;return [n,f.absent,f.present,m.absent,m.present,f.n+m.n]}))
 document.querySelectorAll('#cross tbody tr').forEach(r=>[2,4].forEach(k=>{if(+r.cells[k].textContent<=1)r.cells[k].className='few'}))
 $('#totals').innerHTML=makeTable(['Group','Absent','Present','Total','Recorded prevalence'],data.filter(r=>r.breakdown!=='Sex and age').map(r=>[r.group,r.absent,r.present,r.n,pct(r.prevalence)]))
}
means.slice(1).forEach((r,i)=>$('#method').add(new Option(r.method,i+1)));$('#method').value='3'
function drawExperiment(){
 let avg=true,data=means,j=+$('#method').value,b=data[0],c=data[j]
 $('#experiments').innerHTML=makeTable(['Method','Accuracy','Female recall','Male recall','Recall gap','Misses','False alarms'],data.map(r=>[r.method,pct(r.accuracy),pct(r.female_recall),pct(r.male_recall),pp(r.recall_gap),r.misses.toFixed(+avg),r.false_alarms.toFixed(+avg)]))
 $('#experiments tbody').rows[j].className='chosen'
 $('#legend').textContent='■ '+c.method
 $('#expcharts').innerHTML=['recall','fpr'].map((k,i)=>'<div class=card><h3>'+['Cases detected','False alarms'][i]+'</h3><small>'+['Among 18 female and 93 male records with disease','Among 59 female and 72 male records without disease'][i]+'</small>'+['Female','Male'].map(g=>[b,c].map((row,z)=>{let v=row[g.toLowerCase()+'_'+k];return '<div class=comparison-row title="'+row.method+'"><span>'+(z?'':g)+'</span><i><span style="background:'+(z?'#70e1cf':'#84bbf8')+';width:'+pct(v)+'"></span></i><b>'+pct(v)+'</b></div>'}).join('')).join('')+'</div>').join('')
 const change=x=>Math.abs(x)<.00001?'unchanged':Math.abs(x).toFixed(1)+(x>0?' more':' fewer')
 $('#delta').textContent='Compared with baseline, missed cases were '+change(c.misses-b.misses)+' and false alarms were '+change(c.false_alarms-b.false_alarms)+' per 242 records.'
 const times=(key,sign)=>runs.filter(r=>r.method===c.method&&sign*(r[key]-runs.find(a=>a.method===b.method&&a.seed===r.seed)[key])>1e-8).length
 $('#wins').textContent='The recall gap narrowed in '+times('recall_gap',-1)+' repeats. Female recall rose in '+times('female_recall',1)+', fell in '+times('female_recall',-1)+' and was unchanged in '+(10-times('female_recall',1)-times('female_recall',-1))+'. Male recall fell in '+times('male_recall',-1)+' repeats.'
 $('#age').textContent='The age-group equalized odds gap moved from '+pp(b.age_eo_gap)+' to '+pp(c.age_eo_gap)+'. The experiment targeted recorded sex. Improvement for age groups is a separate question.'
 $('#extra').innerHTML=makeTable(['Method','Sex selection ratio','Sex odds gap','Age selection ratio','Age odds gap'],data.map(r=>[r.method,r.sex_selection_ratio.toFixed(3),pp(r.sex_eo_gap),r.age_selection_ratio.toFixed(3),pp(r.age_eo_gap)]))
}
document.querySelectorAll('#parts button').forEach((b,i)=>b.onclick=()=>cohort(i));$('#method').onchange=show
let page=1,part=0,focusCell=2
const navs=['Representation','Group performance','Fairness measures','Bias mitigation','Interpretation']
function heatmap(){
 const rows=rep.filter(r=>r.partition===['train','test','all'][part]&&r.breakdown==='Sex and age')
 const max=Math.max(...rows.map(r=>r.present))
 $('#heat').innerHTML='<span></span>'+rows.slice(0,4).map(r=>'<strong>'+r.group.split('/ ')[1]+'</strong>').join('')+rows.map((r,i)=>(i%4?'':'<span class=female>'+r.group.split(' /')[0]+'</span>')+'<button aria-label="'+r.group+', '+r.present+' of '+r.n+' with disease" class="'+(r.present===0?'zero':r.present===1?'one':'many')+'" style="--tone:rgb(30,'+Math.round(72+58*r.present/max)+',118)"><b>'+r.present+'</b><small>of '+r.n+'</small></button>').join('')
 function pick(i){
 focusCell=i
 all('#heat button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
 const r=rows[i]
 $('#cellnote').innerHTML='<strong>'+r.group+'</strong> &nbsp; · &nbsp; '+r.n+' records &nbsp; · &nbsp; '+r.present+' with disease &nbsp; · &nbsp; '+r.absent+' without disease'
 }
 all('#heat button').forEach((b,i)=>b.onclick=()=>pick(i));pick(focusCell)
 let total=rows.slice(0,4).reduce((s,r)=>s+r.present,0),n=rows[2].present
 const cohortName=['the training set','the test set','the full dataset'][part]
 const outside=total-n
 $('#concentration').innerHTML='<strong>Key finding · Limited age representation</strong><span class=big>'+n+' of '+total+'</span><p>Of the women with recorded disease in '+cohortName+', <b>'+pct(n/total)+'</b> were aged <b>55–64</b>.</p><p>With only '+outside+' cases among women outside this age range, '+t('we cannot tell whether better detection overall extends to younger and older women.','we cannot reliably assess changes in recall for younger and older women separately.')+'</p>'
}
function refresh(){
 $('#heading').textContent=[t('Who is represented in the data?','Dataset representation'),t('Who did the model miss?','Performance by group'),t('How do the groups compare?','Group fairness metrics'),t('Can we reduce the gap in missed cases?','In-processing and equal opportunity'),t('What can we conclude?','Interpretation and limitations')][page-1]
 $('#lead').textContent=[t('An overall count for women can hide differences across age groups. Explore where the disease cases appear in each split.','Compare observed case counts by recorded sex and age within each partition.'),'Explore the 61 test records by recorded sex or age group.','Compare how often the model predicts disease with how often disease was recorded in the test set.','We tested whether changing how the model learns could improve detection for women while preserving performance for men.','Check who benefited, who experienced more errors and where the evidence is thin.'][page-1]
 $('#crosshead').textContent=t('Sex and age together','Intersectionality by sex and age')
 heatmap()
 const rows=source().rows,s=rows.map(r=>(r.tp+r.fp)/r.n),a=rows.map(r=>r.recall),b=rows.map(r=>r.fpr),gap=x=>Math.max(...x)-Math.min(...x),ratio=x=>Math.min(...x)/Math.max(...x)
 $('#dp').textContent=t('How often does the model predict disease?','Demographic parity and selection rates')
 $('#dptext').textContent='Selection rate counts every prediction of disease, including false alarms. Differences in recorded disease rates help put those predictions in context.'
 $('#rates').innerHTML=rows.map((r,i)=>'<b>'+r.group+'</b><div>'+[r.cases,r.tp+r.fp].map((v,j)=>'<div><i style="background:'+(j?'#66dfce':'#86baf4')+';width:'+pct(v/r.n*.65)+'"></i>'+pct(v/r.n)+' ('+v+'/'+r.n+')</div>').join('')+'</div>').join('')
 $('#parity').innerHTML=makeTable(['Measure','Gap','Ratio'],[['Demographic parity · selection',pp(gap(s)),ratio(s).toFixed(3)],['Equal opportunity · recall',pp(gap(a)),ratio(a).toFixed(3)],['Equalized odds · recall and false alarms',pp(Math.max(gap(a),gap(b))),Math.min(ratio(a),ratio(b)).toFixed(3)]])
 $('#rule').innerHTML='<b>Four-fifths reference.</b> The lowest selection rate divided by the highest is '+ratio(s).toFixed(3)+', below 0.80. This screening rule alone cannot establish bias or tell us whether to rebalance the data. The equalized odds ratio is zero because at least one group had zero false alarms and another had some.'
 $('#opportunity').innerHTML='<b>Disease cases detected</b> &nbsp; '+rows.map(r=>r.group+' '+r.tp+' of '+r.cases).join(' · ')+'. The recall gap is '+pp(gap(a))+'.'
}
function go(n){
 page=n
 navs.forEach((v,i)=>$('#tab'+(i+1)).hidden=i+1!==n)
 $('#shared').hidden=n!==2&&n!==3
 all('#fnav button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.j===n))
 
 $('#pagecount').textContent=n+' of 5'
 $('#next').textContent=(n===5?'Back to ':'Next · ')+navs[n%5]+' →'
 render()
}
all('#fnav button').forEach(b=>b.onclick=e=>{e.preventDefault();go(+b.dataset.j)})

$('#next').onclick=()=>{
 go(page%5+1)
 $('#fnav button[aria-pressed=true]').focus({preventScroll:true})
 try {window.frameElement.style.scrollMarginTop='75px';window.frameElement.scrollIntoView({block:'start'})} catch(e){}
}

const intros=[
['See how many people in each group had recorded disease.','Switch between training, test and all records, then select a cell to see the counts for that age group and sex.','Examine the distribution of CAD by recorded sex and age.','Choose a partition and select a sex and age combination to inspect its class counts.'],
['Find out which groups had more missed cases or false alarms.','Choose recorded sex or age group, then select a square in a table to see what the count means.','Compare classification errors on the 61 held-out records.','Group by sex or age, inspect the confusion matrices and turn on confidence intervals to assess uncertainty.'],
['Compare how often the model predicts disease and how often it makes mistakes.','Choose sex or age, then compare the groups’ prediction rates with their recorded disease rates.','Assess demographic parity, equal opportunity and equalized odds.','Choose a sensitive attribute and compare between-group differences and ratios at the fixed 0.50 threshold.'],
['We tested ways to narrow the difference in detection rates between women and men.','Choose a training approach below the table to compare it with the Baseline across ten repeats.','Compare weighting and equal opportunity by recorded sex against the Baseline.','Select a method and compare mean results over ten repeats of five-fold cross-validation.'],
['Decide whether a smaller difference between groups is worth more missed cases.','Compare what changed for women and men, then open the methods below to review the evidence.','Interpret the trade-off between the recall gap and total false negatives.','Review subgroup support and expand the methods to check what the test split can establish.']]
const names=['Baseline','Balance by sex','Balance by sex and disease status','Equal Opportunity']
const nameOf=r=>stat?r.method.replace('Equal opportunity','Equal Opportunity'):names[means.findIndex(m=>m.method===r.method)]

const changes=[
['#tab4 .strip','<b>Training records only.</b> We divided 242 records into five groups. Each group took a turn as the check while the model learned from the other four. We repeated this 10 times with different splits. The live model stayed the same.'],
['#tab4 section>p','The Baseline uses our usual training method. Each alternative used the same groups of records so we could compare them fairly.'],
['#tab4 .scroll + small','Recall measures the share of cases detected. We averaged the gap between women and men in percentage points (pp).'],
['#tab4 details:first-of-type p','The prediction ratio compares the lowest and highest rates of predicting disease. The error gap is the larger difference in missed case rates or false alarm rates. A ratio closer to 1 or a gap closer to 0 means more similar rates.'],
['#tab4 details:last-of-type p:nth-of-type(1)','The Baseline uses the same preparation and model as the app. The next two methods give groups equal total weight during training, first by sex alone and then by sex and disease status together.'],
['#tab4 details:last-of-type p:nth-of-type(2)','Equal Opportunity tries to find similar shares of actual cases among women and men (equal opportunity). It can still miss more cases overall. We also checked age groups separately.'],
['#tab4 details:last-of-type p:nth-of-type(3)','Each repeat reuses the same people. It shows how changing the split affects results. We need independent records to see whether the pattern holds elsewhere.'],
['#tab4 .note','<b>What about younger women?</b> Only 2 of 18 women with recorded disease in training were outside ages 55–64. None were under 45. An improvement for women overall tells us little about younger women.'],
['#tab5 .strip','<b>Keep the Baseline for this demonstration.</b> Trying to bring detection rates closer together led to more missed cases overall.'],
['#tab5 .grid .card:first-child p','The difference narrowed in 9 of 10 repeats. Detection improved for women in four and stayed the same in six. It fell for men in nine. Average misses rose from 25.3 to 28.4 per 242 records.'],
['#tab5 .grid .card:last-child p','Among women in the test set, there was one case under 45, none at 45–54 and one at 65+. A single case gives a detection rate of either 0% or 100%. With no cases, we cannot measure detection.'],
['#tab3 .sub','The gap is the highest rate minus the lowest, in percentage points. The ratio divides the lowest rate by the highest. Equal rates give a gap of 0 and a ratio of 1 when both rates are above zero.']
].map(([q,v])=>[$(q),v,$(q)?.innerHTML])
function labelsB(){
 $('#ageScope').textContent=t('We also checked whether these changes widened or narrowed differences in errors across four age groups.', 'Mitigation targeted recorded sex. We monitored age-group selection ratios and equalized odds differences without age-based constraints.')
 const [p,u,s,v]=intros[page-1]
 $('#lead').innerHTML='<b>'+t(p,s)+'</b> '+t(u,v)
 changes.forEach(([el,words,orig])=>{if(el)el.innerHTML=t(words,orig)})
 const rows=source().rows,rate=r=>(r.tp+r.fp)/r.n
 const extremes=fn=>[...rows].sort((x,y)=>fn(y)-fn(x))
 const order=extremes(r=>r.recall),hi=order[0],lo=order.at(-1),sr=extremes(rate)
 if(!stat){
 $('#dptext').textContent='The prediction rate (selection rate) counts every record the model flags, including false alarms. Compare it with the share that actually had recorded disease.'
 all('#parity tbody tr').forEach((tr,i)=>tr.cells[0].textContent=['How often the model predicts disease (demographic parity)','Share of actual cases detected (equal opportunity)','Detection and false alarm rates together (equalized odds)'][i])
 $('#rule').innerHTML='<b>Why is the first ratio below 0.80?</b> The model flagged '+pct(rate(sr.at(-1)))+' of records in the lowest group and '+pct(rate(sr[0]))+' in the highest. Their ratio is '+(rate(sr.at(-1))/rate(sr[0])).toFixed(3)+'. The four-fifths rule flags a difference worth checking. It cannot tell us why the rates differ or whether to rebalance the data.'
 $('#odintro').textContent='We compare how often the model misses disease when it is present and how often it raises a false alarm when it is absent. The table reports the larger gap and the smaller ratio for detection and false alarms.'
 $('#odbody').insertAdjacentHTML('beforeend','<p><b>Why is the ratio zero?</b> At least one group had no false alarms while another had some. Dividing zero by a positive rate gives zero. The model still detected cases in every group.</p>')
 $('#opportunity').innerHTML='<b>How many cases did the model find?</b><p>'+rows.map(r=>r.group+' · '+r.tp+' of '+r.cases+' ('+pct(r.recall)+')').join(' &nbsp; / &nbsp; ')+'</p>The highest and lowest detection rates differ by <b>'+((hi.recall-lo.recall)*100).toFixed(1)+' percentage points</b>.'
 $('#modeNote').textContent='The counts show how many records each rate is based on. If there are no relevant records, the rate is unavailable.'
 }
 show()
}
function show(){
 drawExperiment()
 $('#tab4 .scroll + small').textContent=t('Recall is the share of cases detected. The gap is the difference by sex in percentage points (pp).','Recall gap = absolute difference in recall by sex, in percentage points (pp).')
 Array.from($('#method').options).forEach((o,i)=>o.textContent=nameOf(means[i+1]))
 const j=+$('#method').value
 $('#legend').textContent='■ '+nameOf(means[j])
 if(stat){
  for(const q of ['#experiments','#extra'])all(q+' tbody tr').forEach((tr,i)=>tr.cells[0].textContent=nameOf(means[i]))
  return
 }
 for(const [q,heads] of [['#experiments',['Training approach','Correct overall','Cases detected · Women','Cases detected · Men','Detection rate gap','Cases missed','False alarms']],['#extra',['Training approach','Prediction ratio by sex','Error gap by sex','Prediction ratio by age','Error gap by age']]]){
 all(q+' th').forEach((el,i)=>el.textContent=heads[i])
 all(q+' tbody tr').forEach((tr,i)=>tr.cells[0].textContent=names[i])
 }
 $('#wins').textContent=$('#wins').textContent.replace('recall gap','difference in detection rates').replace('Female recall','The detection rate for women').replace('Male recall','The detection rate for men')
 $('#age').textContent=$('#age').textContent.replace('age-group equalized odds gap','largest difference in error rates across age groups').replaceAll(' pp',' percentage points')
 $('#delta').textContent=$('#delta').textContent.replace('baseline','the Baseline')
}
$("#method").onchange=show

// Keep the selected section and group when the sidebar language changes.
function send(type,extra){parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')}
function resize(){send('setFrameHeight',{height:Math.ceil($('main').getBoundingClientRect().height)+3})}
let ready=false
window.addEventListener('message',event=>{
 if(event.source!==parent || event.data.type!=='streamlit:render') return
 stat=event.data.args.stat
 if(!ready){cohort(0);go(1);ready=true}
 else render()
 resize()
})
new ResizeObserver(resize).observe($('main'))
send('componentReady',{apiVersion:1})
</script></html>"""

    @st.cache_resource
    def fairness_folder(html):
        directory = TemporaryDirectory(prefix="cleveland_fairness_")
        (Path(directory.name) / "index.html").write_text(html, encoding="utf-8")
        return directory

    payload = json.dumps(audit, allow_nan=False).replace("<", r"\u003c")
    directory = fairness_folder(fairness_html.replace("__REPORT__", payload))
    show_fairness = declare_component("cleveland_fairness", path=directory.name)
    show_fairness(stat=not plain, key="fairness_sections")

else:
    page_heading(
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

    # Build an interactive version of the SHAP plot. Keep the source inside
    # this cell so deployment still needs only classification_app.py.
    from tempfile import TemporaryDirectory
    from matplotlib.colors import to_hex
    from streamlit.components.v1 import declare_component

    @st.cache_data(show_spinner=False)
    def swarm_rows(records, shap_values):
        """Use SHAP's dot positions and colours with the original feature order."""
        short = {
            "age": "Age", "sex": "Sex", "cp": "Chest pain",
            "trestbps": "Blood pressure", "chol": "Cholesterol",
            "fbs": "Blood sugar >120", "restecg": "Resting ECG",
            "thalach": "Max heart rate", "exang": "Exercise angina",
            "oldpeak": "ST depression", "slope": "ST slope",
            "ca": "Vessel count", "thal": "Stress test",
        }
        # SHAP uses the raw measurements to colour the beeswarm. Save only
        # the plotted coordinates and colours, without individual record IDs.
        fig = plt.figure(figsize=(10, 6))
        try:
            shap.summary_plot(
                shap_values, records[FEATURES].astype(float), show=False,
                plot_type="dot", max_display=len(FEATURES), plot_size=(10, 6),
            )
            fig.canvas.draw()
            ax = fig.axes[0]
            order = [tick.get_text() for tick in ax.get_yticklabels()][::-1]
            dots = {f: [] for f in FEATURES}
            for collection in ax.collections:
                colours = collection.get_facecolors()
                for j, (x, y) in enumerate(collection.get_offsets()):
                    level = int(round(y))
                    f = order[len(order) - 1 - level]
                    dots[f].append([float(x), float(y - level), to_hex(colours[j % len(colours)])])
        finally:
            plt.close(fig)

        rows = []
        for feature in order:
            raw = records[feature].to_numpy(dtype=float)
            values = shap_values[:, FEATURES.index(feature)]
            # Check all plotted values against the saved contributions.
            np.testing.assert_allclose(
                sorted(dot[0] for dot in dots[feature]), np.sort(values), atol=1e-7
            )
            known = np.isfinite(raw)
            continuous = feature in NUMERIC and feature != "ca"
            if continuous:
                q1, q3 = np.nanquantile(raw, [.25, .75])
                groups = [(f"≤ {q1:g}", raw <= q1), (f"≥ {q3:g}", raw >= q3)]
            else:
                names = OPTIONS.get(feature, {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"})
                groups = [(name, raw == code) for code, name in names.items()]
            rows.append(dict(
                key=feature, name=short[feature], full=LABELS[feature],
                dots=dots[feature], continuous=continuous, missing=int((~known).sum()),
                avg=float(np.abs(values).mean()), lo=float(values.min()), hi=float(values.max()),
                groups=[[name, int(mask.sum()), float(values[mask].mean()) if mask.any() else None]
                        for name, mask in groups],
            ))
        return rows

    # The following wording was reviewed against the current model's saved
    # probability SHAP results. If the results change, use computed summaries
    # until the feature-specific interpretations have been reviewed again.
    reviewed = probability_meta["values_sha256"] == "9f5e270358c959d08dfac0555c449599ae69f72c25885aad3f0b35aef9ddba1c"
    summary_html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
body{margin:0;background:#101e26;color:#f2f7f7;font:16px/1.45 "Segoe UI",Arial,sans-serif;--mint:#72e1cb;--soft:#b1c7cb;--line:#31515c;--card:#162c35;--blue:#008bfc;--pink:#ff0051}
button{cursor:pointer;font:inherit}button:focus-visible{outline:2px solid #72e1cb}
h3,h4,p{margin:0}h3{font-size:20px;border-bottom:1px solid var(--line);padding-bottom:12px}
small{color:var(--soft);font-size:14px}
.plotrow{display:grid;grid-template-columns:minmax(0,7fr) minmax(275px,3fr);align-items:start;gap:22px}
#help{padding:20px;background:var(--card);border-radius:10px}#help h3{font-size:20px}#help p{font-size:15px;color:#d3e2e6;line-height:1.42;margin:12px 0 0}#help b{color:white}#help .rule{border-top:1px solid var(--line);padding-top:12px;color:var(--soft);font-size:14px}.swatch{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 0}
#chart{min-width:0;overflow-x:auto}svg{display:block;width:100%;min-width:600px;max-height:530px;margin:auto}svg text{font-family:"Segoe UI",Arial,sans-serif;fill:#ecf5f6;font-size:15px}svg .muted{fill:var(--soft);font-size:14px}svg .stroke{stroke:#304952;stroke-dasharray:2 4}svg g[data-i]{cursor:pointer}svg g[data-i]:hover rect,svg g[data-i]:focus rect{fill:#26424b}svg g.activeRow text{fill:var(--mint);font-weight:700}svg g.activeRow rect{fill:#18353c}svg circle:hover{stroke:white;stroke-width:1.6px}
.bottom{margin-top:17px}.bottom h3{border:0;padding:0;font-size:21px;margin-bottom:12px}
#buttons{display:grid;gap:7px;grid-template-columns:repeat(7,minmax(0,1fr))}#buttons button{border:1px solid #41606a;border-radius:6px;padding:8px 5px;font-size:14px;background:#162c35;color:white;min-height:39px}#buttons button[aria-pressed=true]{color:#0b151b;background:var(--mint);border-color:transparent}#buttons button:hover{border-color:var(--mint)}#buttons span{font-size:12px;opacity:.82;margin-right:7px;font-variant-numeric:tabular-nums}#detail{margin-top:16px;padding:20px;background:var(--card);border-radius:9px;border-left:3px solid var(--mint)}#detail h3{margin:0 0 4px}#detail p{margin:10px 0}.chips{display:flex;gap:10px;flex-wrap:wrap}.chips div{flex:1;padding:10px 14px;min-width:148px;background:#0d2029;border-radius:6px;font-size:15px}.chips strong{display:block;font-size:19px;margin:3px 0}.chips small{display:block}#detail>small{display:block;margin-top:12px}.fine{margin-top:16px;color:var(--soft);font-size:14px}
@media(max-width:1260px){.plotrow{grid-template-columns:minmax(0,1fr) 256px;gap:12px}main{padding:18px}#help{padding:14px}#help p{font-size:14px}svg{min-width:535px}}
@media(max-width:850px){.plotrow{grid-template-columns:1fr}#help{display:grid;grid-template-columns:1fr 1fr;gap:0 18px}#help h3,.rule{grid-column:1/-1}}
@media(max-width:750px){#help{grid-template-columns:1fr}header .flex:last-child{flex-wrap:wrap}main{padding:14px}#metrics strong{font-size:20px}#metrics div{display:flex;align-items:center;justify-content:space-between}#metrics{gap:5px}#buttons button{padding:6px 8px}h2{font-size:25px}svg{min-width:570px}}
.analysis{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin:16px 0 20px;line-height:1.5;color:#dbe9eb}
.analysis b{display:block;color:var(--mint);font-size:14px;margin-bottom:6px}
.analysis h4{font-size:17px;color:white;margin:0 0 4px}
@media(max-width:800px){.analysis{grid-template-columns:1fr;gap:13px}}

@media(min-width:851px){.plotrow{max-width:1450px}#buttons button{overflow-wrap:anywhere}}
@media(max-width:1100px){#buttons button{font-size:13px;padding:6px 3px}#buttons span{margin-right:4px}}
#content{display:flow-root;padding-bottom:6px}
</style>
<div id="content"><div class=plotrow><div id=chart></div><article id=help></article></div>
<section class=bottom><h3 id=choose></h3><div id=buttons></div>
<div id=detail aria-live=polite></div></section>
</div>
<script>
// Each feature has a key finding and an interpretation in both languages.
const insights={
ca:['Vessel count had the greatest influence overall.',
'Blue dots for zero vessels sit to the left of zero. As the count rose from one to three, the average contribution grew more positive.',
'The model gave more weight to vessel count than any other measurement. With three visible vessels, this single measurement added an average of 34.33 percentage points to the predicted probability of recorded disease. With none visible, it lowered it by 10.36 points.',
'Vessel count ranked first by mean absolute SHAP.',
'Mean contributions increased at every observed count, from −10.36 pp at zero vessels to +34.33 pp at three.',
'The largest contributions came from higher counts. The 44.69 pp difference between the two endpoint means describes the model’s attribution across groups. It does not estimate the effect of changing a patient’s vessel count.'],
cp:['Chest pain type ranked second overall.',
'The pink dots for the asymptomatic category tend to the right. Each of the other three chest pain types had a negative average contribution.',
'For the 27 records with no reported chest pain, the model raised its predicted probability by 9.55 percentage points on average. The model treated this category differently from all three reported pain types. The codes do not rank pain severity.',
'Chest pain type ranked second by mean absolute SHAP.',
'Only the asymptomatic category (code 4) had a positive mean contribution (+9.55 pp). Codes 1, 2 and 3 averaged −12.33, −2.17 and −10.21 pp.',
'The main contrast is asymptomatic versus symptomatic records. The means do not increase consistently across codes 1–3, so a linear interpretation of the codes would be misleading.'],
thal:['The type of stress-test finding mattered.',
'Reversible defects pushed predictions up on average. Both normal results and fixed defects pushed them down.',
'The model distinguished between the two types of defect. Combining them as “abnormal” would hide their opposite average contributions.',
'Stress-test categories had opposing mean attributions.',
'Reversible defects averaged +11.77 pp, fixed defects −2.16 pp and normal findings −7.59 pp.',
'Pooling the two defect categories would conceal heterogeneity in the attribution direction. Group means exclude the missing test result.'],
sex:['Recorded sex influenced the model’s predictions.',
'The average contribution was positive for male records and negative for female records.',
'This difference tells us how the model used recorded sex. To find out whether it missed more cases in either group, we would need to compare its predictions with the recorded outcomes.',
'Sex showed a difference in mean attribution.',
'Mean SHAP was +5.86 pp for male records and −12.47 pp for female records.',
'This attribution contrast motivates subgroup evaluation. It cannot establish a difference in error rates or demonstrate bias on its own.'],
slope:['A flat ST segment stood out.',
'The model generally moved the prediction up for a flat slope and down for an upward or downward slope.',
'The model responded to the shape of the tracing. A downward slope did not push the prediction higher than a flat one, even though it has a higher code.',
'Flat ST slope had the highest mean contribution.',
'Flat slopes averaged +7.42 pp, versus −6.79 pp for upsloping and −2.11 pp for downsloping.',
'The relationship is non-monotonic across codes. The downsloping mean relies on five observations.'],
thalach:['Lower peak heart rates tended to raise predictions.',
'The average contribution was positive at 132 beats per minute or below and negative at 165 or above.',
'The model tended to assign a higher probability of recorded disease when the peak heart rate was lower. These groups describe this sample and do not set exercise targets.',
'Peak exercise heart rate showed an inverse pattern.',
'Mean SHAP changed from +6.71 pp in the lower quartile to −5.29 pp in the upper quartile.',
'The tail-group contrast describes cross-sectional attributions. It does not define a clinical threshold or an individual response to exercise.'],
exang:['Chest pain during exercise shifted the prediction upward.',
'Records with exercise-induced angina had a positive average contribution. Those without it had a negative one.',
'The model used whether pain occurred during exercise separately from the recorded type of chest pain. The two rows can therefore point in different directions for one record.',
'Exercise-induced angina had a positive mean contribution when present.',
'The mean was +5.36 pp for presence and −2.42 pp for absence.',
'This binary input is distinct from chest pain type. Its attribution reflects the exercise-specific indicator within the fitted model.'],
trestbps:['Higher resting blood pressure tended to raise predictions.',
'Readings of 140 mm Hg or above added to the prediction on average. Readings of 125 or below reduced it.',
'The model gave a larger average push upward in the higher group than the push downward in the lower group. The cutoffs divide the test records into groups for comparison.',
'Resting blood pressure showed a positive tail contrast.',
'The lower quartile averaged −3.29 pp and the upper quartile +6.51 pp.',
'The upper-quartile attribution was larger in absolute terms. These empirical quartiles do not identify decision thresholds.'],
oldpeak:['Larger ST changes tended to raise predictions.',
'The dots for larger drops in the ST segment tend to sit on the positive side. Records with no drop averaged a negative contribution.',
'The size of the change and the shape of the tracing give the model different information. Look at the ST slope row separately to see how shape contributed.',
'Greater ST depression had a positive mean contribution.',
'Mean SHAP increased from −2.08 pp at zero to +4.69 pp at 2.2 or above.',
'The lower quartile includes all ties at zero. ST depression measures magnitude, while the separate slope feature describes morphology.'],
restecg:['Resting ECG findings had a modest average influence.',
'The category for possible or definite thickening of the left ventricle raised predictions on average. Normal tracings lowered them.',
'The model responded differently to different ECG findings. Only three records had an ST–T abnormality, so that group’s average could change considerably with more records.',
'Mean contributions varied across ECG categories.',
'Probable or definite LV hypertrophy averaged +2.43 pp, normal ECG −2.34 pp and ST–T abnormality −1.27 pp.',
'The ST–T subgroup has only three observations, limiting precision. Category codes should be compared individually.'],
chol:['Cholesterol had a relatively small influence.',
'Lower readings tended to move the prediction down and higher readings tended to move it up.',
'Even though the groups point in opposite directions, the model generally gave cholesterol less weight than most other measurements. This ranking applies to these predictions.',
'Cholesterol ranked eleventh by mean absolute SHAP.',
'The lower and upper quartiles averaged −2.92 and +1.95 pp, respectively.',
'The direction differs between tails, but global attribution magnitude is modest. This ranking is specific to the fitted model and test sample.'],
age:['Age made little difference to most predictions.',
'Younger records had a small upward contribution on average. Older records had a small downward contribution.',
'This can look surprising. The chart shows the part of each prediction attributed to age alongside the other measurements. It cannot tell us whether a person’s chance of disease falls as they get older.',
'Age ranked twelfth by mean absolute SHAP.',
'Age ≤45 averaged +1.59 pp and age ≥60 averaged −1.06 pp.',
'This small inverse attribution pattern is model-specific. It is neither a marginal age–prevalence estimate nor a longitudinal ageing effect.'],
fbs:['The fasting blood sugar flag had the smallest overall influence.',
'Most records were at or below 120 mg/dL and had contributions close to zero. The smaller group above 120 had a negative average contribution.',
'The model only sees whether the reading crossed 120, so it cannot distinguish a reading just above that mark from a much higher one. The downward shift does not imply a protective effect.',
'The fasting glucose indicator ranked last by mean absolute SHAP.',
'The 51 observations at or below 120 mg/dL averaged +0.46 pp. The ten above averaged −2.66 pp.',
'The binary indicator discards within-group variation. The observed sign cannot establish a protective effect or a continuous glucose relationship.']
}
function alignGuide(){
 const guide=$('#help'),chart=$('#chart')
 guide.style.marginTop=innerWidth<=850?'0px':($('#chart g rect').getBoundingClientRect().top-chart.getBoundingClientRect().top)+'px'
}
window.addEventListener('resize',alignGuide)

const $=s=>document.querySelector(s)
let D=[],plain=true,selected=0,reviewed=false
const t=(p,s)=>plain?p:s, fmt=x=>(x>0?'+':'')+x.toFixed(2).replace('-','−'), num=i=>String(i+1).padStart(2,'0')
function plot(){
 const start=Math.min(-10,10*Math.floor(Math.min(...D.map(d=>d.lo))/10))
 const end=Math.max(10,10*Math.ceil(Math.max(...D.map(d=>d.hi))/10))
 const X=x=>164+532*(x-start)/(end-start)
 let s='<svg viewBox="0 0 780 501" role="group" aria-label="SHAP beeswarm, contributions in percentage points"><defs><linearGradient id="bar" x1="0" x2="0" y1="1" y2="0"><stop offset="0%" stop-color="#008bfb"/><stop offset="5%" stop-color="#0084f9"/><stop offset="10%" stop-color="#007df5"/><stop offset="15%" stop-color="#0075f0"/><stop offset="20%" stop-color="#236cea"/><stop offset="25%" stop-color="#4b63e3"/><stop offset="30%" stop-color="#625adb"/><stop offset="35%" stop-color="#754fd1"/><stop offset="40%" stop-color="#8443c6"/><stop offset="45%" stop-color="#9134b9"/><stop offset="50%" stop-color="#9c23ad"/><stop offset="55%" stop-color="#ab16a7"/><stop offset="60%" stop-color="#bb00a0"/><stop offset="65%" stop-color="#c90097"/><stop offset="70%" stop-color="#d5008f"/><stop offset="75%" stop-color="#e00085"/><stop offset="80%" stop-color="#e9007c"/><stop offset="85%" stop-color="#f20071"/><stop offset="90%" stop-color="#f90067"/><stop offset="95%" stop-color="#fe005c"/><stop offset="100%" stop-color="#ff0051"/></linearGradient></defs>'
 s+='<text x="164" y="19" class="muted">← '+t('Lowers probability','Negative contribution')+'</text><text x="696" y="19" class="muted" text-anchor="end">'+t('Raises probability','Positive contribution')+' →</text>'
 D.forEach((d,i)=>{
 let y=48+i*30
 s+='<g data-i="'+i+'" role="button" aria-label="'+d.name+'" class="'+(i===selected?'activeRow':'')+'"><rect width="705" height="29" y="'+(y-14.5)+'" rx="5" fill="transparent"/><text x="151" y="'+(y+5)+'" text-anchor="end">'+d.name+'</text><path class="stroke" d="M164 '+y+'H696"/>'
 s+='<path d="M'+X(0)+' '+(y-15)+'v30" stroke="#c3d9da" opacity=".72" stroke-width="1.4"/>'
 for(let [x,j,c] of d.dots)s+='<circle cx="'+X(x).toFixed(3)+'" cy="'+(y-30*j).toFixed(3)+'" r="2.40" fill="'+c+'"><title>'+d.name+' · '+fmt(x)+' '+t('percentage points','pp')+'</title></circle>'
 s+='</g>'})
 s+='<path d="M164 428H696" stroke="#83a0ac"/>'
 for(let i=start;i<=end;i+=(end-start>90?20:10))s+='<text text-anchor="middle" x="'+X(i)+'" y="450" class="muted">'+(i>0?'+':'')+i+'</text>'
 s+='<rect fill="url(#bar)" x="723" y="48" width="9" height="360" rx="4"/><text class="muted" x="728" y="37" text-anchor="middle">High</text><text class="muted" x="728" y="427" text-anchor="middle">Low</text><text transform="translate(756 228) rotate(-90)" text-anchor="middle">'+t('Measurement value','Feature value / category code')+'</text><text x="430" y="479" text-anchor="middle">'+t('Contribution to predicted probability (percentage points)','Probability SHAP value (percentage points)')+'</text></svg>'
 $('#chart').innerHTML=s
 $('#chart').querySelectorAll('g[data-i]').forEach(g=>g.onclick=()=>pick(+g.dataset.i))
}
function pick(i){
 selected=i
 document.querySelectorAll('g[data-i]').forEach((g,j)=>g.classList.toggle('activeRow',j===i))
 document.querySelectorAll('#buttons button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i))
 const d=D[i],G=d.groups.filter(g=>g[1]).sort((a,b)=>a[2]-b[2]),lo=G[0],hi=G[G.length-1]
 const [title,pattern,reading]=reviewed ? insights[d.key].slice(plain?0:3) : [
  t('Average contribution size','Mean absolute SHAP')+' · '+d.avg.toFixed(2)+' pp',
  hi ? hi[0]+' averaged '+fmt(hi[2])+' pp. '+lo[0]+' averaged '+fmt(lo[2])+' pp.' : 'No observed groups.',
  t('Positive values raise the prediction and negative values lower it. Group averages can hide differences between records.',
    'These subgroup contributions describe the fitted model. They do not estimate disease prevalence or causal effects.')
 ]
 const text='<div class="analysis"><div><b>'+t('Key insight','Key finding')+'</b><h4>'+title+'</h4>'+pattern+'</div><div><b>Interpretation</b>'+reading+'</div></div>'
 $('#detail').innerHTML='<h3>'+t(({ca:'Number of vessels visible in the imaging test',thal:'Stress-test result',oldpeak:'ST change during exercise',restecg:'Resting heart tracing (ECG)',slope:'Shape of the ST segment during exercise'})[d.key]||d.full,d.full)+'</h3><small>Rank '+(i+1)+' of '+D.length+' &nbsp; · &nbsp; '+t('Contribution range','SHAP range')+' '+fmt(d.lo)+' to '+fmt(d.hi)+' percentage points · '+t("Average contribution size","Mean absolute SHAP")+' '+d.avg.toFixed(2)+' pp</small>'+text+'<div class=chips>'+d.groups.map(([g,n,v])=>'<div>'+g+'<strong>'+(n?fmt(v)+' pp':'N/A')+'</strong><small>'+n+(n===1?' record':' records')+'</small></div>').join('')+'</div><small>pp = percentage points. '+(d.continuous?'Groups show the lowest and highest quarters, including ties. ':'')+(d.missing?d.missing+' missing values excluded from group averages. ':'')+(G.some(g=>g[1]<5)?'Fewer than five records support at least one average. Interpret it cautiously.':'')+'</small>'
}
function buttons(){
 $('#buttons').innerHTML=D.map((d,i)=>'<button aria-pressed="'+(selected===i)+'" title="'+t(({ca:'Number of vessels visible in the imaging test',thal:'Stress-test result',oldpeak:'ST change during exercise',restecg:'Resting heart tracing (ECG)',slope:'Shape of the ST segment during exercise'})[d.key]||d.full,d.full)+'">'+('<span>'+num(i)+'</span>')+d.name+'</button>').join('')
 $('#buttons').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>pick(i))
}
function render(){
 $('#help').innerHTML='<h3>'+t('How to read this chart','Interpreting the beeswarm')+'</h3><p><b>'+t('Read from the top.','Ranking.')+'</b> '+t('The measurements with the largest average influence in either direction come first.','Rows descend by mean absolute SHAP value.')+'</p><p><b>'+t('Each dot','Each point')+'</b> '+t('represents one patient record on that row. Dots can overlap.','is one observation’s contribution for that feature. Vertical spread separates overlapping points.')+'</p><p><b>'+t('Start at zero.','Horizontal axis.')+'</b> '+t('Left lowers the prediction. Right raises it. A dot at +5 adds five percentage points.','Negative values reduce P(disease present). Positive values increase it. Units are percentage points.')+'</p><p><b>'+t('Colour shows the input.','Feature value or code.')+'</b><br><i class=swatch style="background:var(--pink)"></i> Higher value or code<br><i class=swatch style="background:var(--blue)"></i> Lower value or code<br><i class=swatch style="background:#999"></i> Missing value</p><p class=rule>'+t('A higher category code does not mean more severe disease. Read left or right to see the direction of the contribution.','Nominal category codes have no inherent severity order. Independent masking does not capture feature dependence.')+'</p>'
 $('#choose').textContent=t('Select a measurement to explore','Explore a feature’s SHAP contributions')
 plot();buttons();pick(selected);alignGuide()
}

// Keep row highlighting and the cards in sync without a Python rerun.
function send(type,extra){
 parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')
}
function resize(){
 send('setFrameHeight',{height:Math.ceil($('#content').getBoundingClientRect().height)+2})
}
window.addEventListener('message',event=>{
 if(event.source!==parent || event.data.type!=='streamlit:render')return
 const args=event.data.args
 const previous=D[selected]?.key
 D=args.rows;plain=args.plain;reviewed=args.reviewed
 selected=Math.max(0,D.findIndex(d=>d.key===previous))
 render();resize()
})
new ResizeObserver(resize).observe($('#content'))
send('componentReady',{apiVersion:1})
</script></html>"""

    @st.cache_resource
    def summary_folder(html):
        # Streamlit serves the component from a temporary folder. No extra
        # project file, external JavaScript library or network call is needed.
        folder = TemporaryDirectory(prefix="cleveland_summary_")
        (Path(folder.name) / "index.html").write_text(html, encoding="utf-8")
        return folder

    folder = summary_folder(summary_html)
    show_beeswarm = declare_component("cleveland_beeswarm", path=folder.name)
    # Share the chart order only. Each control keeps its own selection.
    summary_rows = swarm_rows(records, shap_values)
    pdp_labels = {
        row["key"]: f"{rank:02d} {row['name']}"
        for rank, row in enumerate(summary_rows, start=1)
    }
    show_beeswarm(
        rows=summary_rows, plain=plain, reviewed=reviewed,
        key="probability_beeswarm",
    )

    st.markdown(
        '<div style="height: 20px;"></div>',
        unsafe_allow_html=True,
    )
    # Partial dependence uses the training partition and the fitted pipeline.
    title_col, picker_col = st.columns([2, 1], vertical_alignment="center")
    with title_col:
        st.subheader(t("How predictions change with a measurement", "Partial dependence plot (PDP)"))
    with picker_col:
        feat = st.selectbox(
            "Measurement", list(pdp_labels), format_func=pdp_labels.get, key="shap_feature",
            label_visibility="collapsed",
        )

    X = df.loc[df["partition"].eq("train"), FEATURES].copy()
    st.write(t(
        f"For each value shown, we set this measurement to the same value across all {len(X)} training records, keep other measurements unchanged and average the predictions.",
        f"One-way partial dependence of the fitted pipeline’s disease-present probability, averaged over {len(X)} training records.",
    ))

    @st.cache_data(show_spinner=False)
    def pdp_values(training, feature, model_hash, _pipeline):
        # Cache by model fingerprint, training data and selected feature.
        # Exclude missing values from the observed histogram only.
        observed = training[feature].dropna()
        discrete = feature in CATEGORICAL or feature == "ca"
        if discrete:
            grid = np.sort(observed.unique())
            counts = [int((observed == value).sum()) for value in grid]
        else:
            grid = np.linspace(observed.min(), observed.max(), 50)
            counts = np.histogram(observed, bins=20)[0].tolist()

        positive = list(_pipeline.classes_).index(1)

        def average_probability(rows):
            return float(_pipeline.predict_proba(rows)[:, positive].mean() * 100)

        # Change one column at a time. The pipeline still handles missing
        # values in every other column. All outputs use the 0–100 scale.
        predictions = [
            average_probability(training.assign(**{feature: value}))
            for value in grid
        ]
        series = {
            "disc": discrete,
            "x": grid.tolist(),
            "y": predictions,
            "counts": counts,
            "mean": float(observed.mean()),
            "labels": [
                OPTIONS.get(feature, {}).get(value, str(int(value))) for value in grid
            ] if discrete else [],
        }
        return average_probability(training), series

    baseline, series = pdp_values(X, feat, evidence["model_sha256"], model)
    series["name"] = label(feat)

    # Render aggregate values only. The chart and histogram share an x-axis.
    pdp_html = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Heart Disease Explorer | Partial dependence</title>
<style>
*{box-sizing:border-box}body{background:#101e26;color:#f1f6fa;font:16px/1.5 'Segoe UI',Arial;margin:0}main{max-width:1350px;margin:auto;padding:3vw}header,nav{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}small,h4{font-weight:700;color:#70e1cf}small{letter-spacing:1px}button,select{font:inherit;background:#203642;color:white;border:0;border-radius:6px;padding:9px 15px;cursor:pointer}button{font-size:14px}button.active{background:#70e1cf;color:#07171e;font-weight:bold}select{width:min(360px,100%)}h1{font-size:clamp(23px,2.2vw,32px);margin:18px 0}p{color:#cbdbe1;margin:6px 0 18px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 305px;gap:28px;align-items:start}aside,footer{background:#172e38;padding:21px;border-radius:9px}aside{font-size:15px}h3,h4{margin:0 0 8px}aside p:last-child{margin:0}footer{border-left:4px solid #70e1cf;margin-top:22px}footer p{margin-bottom:0}svg{display:block;width:100%;touch-action:pan-y}text{fill:#cbdbe1;font:14px 'Segoe UI',Arial}#read{color:#74e2d1;font-weight:600;font-size:15px;min-height:26px}b{color:white}hr{border:0;border-top:1px solid #38505a;margin:16px 0}@media(max-width:940px){.grid{grid-template-columns:1fr}aside{margin-top:8px}}article{overflow:auto}#plot{min-width:640px}
main{padding:0;max-width:none}body{overflow:hidden}article{min-width:0}footer{margin-bottom:6px}/* Keep the plot compact on wide displays without scaling down the guide. */
main{max-width:1500px;margin:auto}
footer{margin-top:12px;padding:13px 19px;line-height:1.4}
footer h4{margin-bottom:4px}
footer p{margin-top:4px}
aside{padding:18px}
aside p{margin:5px 0 13px}
hr{margin:12px 0}
#read{padding-top:3px}
</style><main><div class=grid><article><div id=plot></div><div id=read aria-live=polite></div></article><aside></aside></div><footer></footer></main>
<script>

const $=s=>document.querySelector(s)
const pct=n=>n.toFixed(1)+"%",fmt=n=>Number(n.toFixed(1))
function draw({base,series,stat}){
const t=(a,b)=>stat?b:a
let {name,disc,x,y,counts,labels,mean}=series,n=x.length,L=58,W=730,X=i=>L+W*(disc?(i+.5)/n:i/(n-1)),Y=v=>211-v*1.7,lab=i=>disc?labels[i]:fmt(x[i]),lo=y.indexOf(Math.min(...y)),hi=y.indexOf(Math.max(...y))
let line=(a,b,c,d,col='#304550',dash='')=>`<path d="M${a} ${b}L${c} ${d}" stroke="${col}" stroke-dasharray="${dash}"/>`,txt=(a,b,s,anchor='middle')=>`<text x="${a}" y="${b}" text-anchor="${anchor}">${s}</text>`
let s=txt(L,18,t('Average predicted probability of recorded heart disease','Mean predicted probability · disease present'),'start')
for(let v=0;v<=100;v+=20)s+=txt(47,Y(v)+5,v+'%','end')+line(L,Y(v),L+W,Y(v))
s+=line(L,Y(base),L+W,Y(base),'#73dfcc','6 5')
if(!disc){
let a=X((mean-x[0])/(x[n-1]-x[0])*(n-1))
s+=line(a,41,a,211,'#afc2cc','3 5')+txt(a,34,'Mean '+fmt(mean))
s+='<polyline fill="none" stroke="#79baf5" stroke-width="3.5" points="'+y.map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'
}else y.forEach((v,i)=>s+=`<circle cx="${X(i)}" cy="${Y(v)}" r="6" fill="#79baf5"/>`+txt(X(i),Y(v)-14,pct(v)))
s+=txt(L,235,t('Records with each value','Observed frequency')+' · n = '+counts.reduce((a,b)=>a+b),'start')
counts.forEach((c,i)=>{let w=W/counts.length,h=40*c/Math.max(...counts),bw=disc?w*.46:w-3;s+=`<rect x="${L+w*(i+.5)-bw/2}" y="${290-h}" height="${h}" width="${bw}" rx="2" fill="#e9aa74" opacity=".88"><title>${c} records</title></rect>`;if(disc)s+=txt(X(i),284-h,c)})
if(disc)labels.forEach((l,i)=>s+=txt(X(i),311,l))
else for(let i=0;i<=5;i++)s+=txt(L+W*i/5,311,fmt(x[0]+(x[n-1]-x[0])*i/5))
s+=txt(L+W/2,334,name)
$('#plot').innerHTML='<svg tabindex="0" aria-label="Explore values with left and right arrows" viewBox="0 0 840 344">'+s+'<g id="focus" pointer-events="none"></g></svg>'
let svg=$('svg'),idx
function show(i){idx=Math.max(0,Math.min(n-1,i));let v=y[idx],a=X(idx),b=Y(v);$('#focus').innerHTML=line(a,b,a,291,'#82baf5','2 4')+`<circle cx="${a}" cy="${b}" r="7" stroke="#fff" stroke-width="2" fill="#397bbc"/>`;$('#read').textContent=lab(idx)+'  ·  '+pct(v)+' average prediction  ·  '+Math.abs(v-base).toFixed(1)+' percentage points '+(v>=base?'above':'below')+' the model average'}
show(disc?0:Math.round((mean-x[0])/(x[n-1]-x[0])*(n-1)))
svg.onpointermove=svg.onpointerdown=e=>{let pos=(new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).x-L)/W;show(disc?Math.floor(pos*n):Math.round(pos*(n-1)))}
svg.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(idx+(e.key=='ArrowLeft'?-1:1))}}
$('aside').innerHTML='<h3>How to read the chart</h3><p><b style="color:#79baf5">'+(disc?'Blue dots':'Blue line')+'</b><br>'+t('The average prediction when everyone is assigned the value below.','Partial dependence at each grid value.')+'</p><p><b style="color:#70e1cf">Dashed line · '+pct(base)+'</b><br>Average prediction using the original training records.</p><p><b style="color:#efb07c">Orange bars</b><br>How often each '+(disc?'value':'range')+' appears in the training data. Missing values are excluded here.</p><hr><p>Hover, tap or use the arrow keys to explore the '+(disc?'dots.':'curve.')+'</p>'
$('footer').innerHTML='<h4>'+t('Key insight','Partial dependence range')+' · '+name+'</h4><b>The lowest average prediction was '+pct(y[lo])+' at '+lab(lo)+'. The highest was '+pct(y[hi])+' at '+lab(hi)+'.</b><p>That’s a difference of '+(y[hi]-y[lo]).toFixed(1)+' percentage points. '+t('This describes how the model responds. It cannot tell us what would happen if a person’s measurement changed.','Correlated inputs can produce uncommon combinations. The contrast has no causal interpretation.')+'</p>'
}
function send(type,extra){parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*')}
function size(){send('setFrameHeight',{height:Math.ceil($('main').getBoundingClientRect().height)+3})}
window.addEventListener('message',e=>{
 if(e.source===parent && e.data.type==='streamlit:render'){draw(e.data.args);size()}
})
new ResizeObserver(size).observe($('main'))
send('componentReady',{apiVersion:1})
</script></html>"""
    pdp_folder = summary_folder(pdp_html)
    show_pdp = declare_component("cleveland_pdp", path=pdp_folder.name)
    show_pdp(base=baseline, series=series, stat=not plain, key="pdp_chart")

    st.subheader(t("What to keep in mind", "Limitations"))
    st.markdown(
        t(
            """- **303 historical records** from Cleveland may differ from people seen elsewhere or today.
- The final check used a small sample. We have no independent dataset to confirm the results.
- The model estimates recorded disease presence. It cannot predict future disease or provide a diagnosis.
- Some inputs require clinical tests. A replacement value cannot recover an unknown measurement.
- SHAP explains predictions. It cannot identify causes of disease.
- We compared errors by sex and age, but some groups had very few cases. We have yet to check how closely predicted probabilities match observed rates.""",
            """- Historical Cleveland cohort (n = 303) with limited representativeness.
- Small held-out sample and no external validation.
- Binary recorded disease status with no prospective time horizon.
- Clinical input requirements and imputation limit interpretation.
- Independent masking ignores dependence. Correlation-aware SHAP approximates it. Neither establishes causality.
- Small subgroup counts limit comparisons by sex and age. Calibration and clinical validity remain unevaluated.""",
        )
    )
    st.markdown(
        "[UCI dataset and attribution](https://archive.ics.uci.edu/dataset/45/heart+disease) · [Dataset DOI](https://doi.org/10.24432/C52P4X)"
    )
