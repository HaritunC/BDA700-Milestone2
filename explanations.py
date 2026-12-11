"""SHAP helpers shared by the teaching notebook and Streamlit.
We explain transformed model inputs, then SUM category contributions back to
13 original features. Additivity is checked before any explanation is displayed.
The background contains training records only. Independence-based masking does
not model feature correlations. The optional correlation-aware linear method
uses a Gaussian covariance approximation; neither method establishes causation.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import shap
import joblib
from threading import Lock

_CORRELATION_LOCK = Lock()
from feature_schema import FEATURES, NUMERIC, CATEGORICAL


def make_explainer(model, background, method="standard"):
    """Build an attribution method, never fit or alter the predictive model."""
    if method not in {"standard", "correlation"}:
        raise ValueError(f"Unknown SHAP method: {method}")
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        if method == "correlation":
            # Use the full training background's mean and covariance. Impute
            # requests conditional linear SHAP, under a Gaussian approximation.
            # One-hot inputs are not Gaussian; SHAP handles singular covariance
            # internally. Grouping below sums encoded contributions, not a new
            # conditional game defined directly over the 13 original features.
            masker = shap.maskers.Impute(background)
            # SHAP 0.49 uses NumPy's legacy RNG for permutation sampling.
            # Cache construction in the app; restore RNG state after seeding.
            with _CORRELATION_LOCK:
                state = np.random.get_state()
                try:
                    np.random.seed(42)
                    explainer = shap.LinearExplainer(classifier, masker, nsamples=2000)
                finally:
                    np.random.set_state(state)
            return explainer, "log-odds"
        # Keep ALL supplied background rows rather than SHAP's default 100-row sample.
        masker = shap.maskers.Independent(background, max_samples=len(background))
        return shap.LinearExplainer(classifier, masker), "log-odds"
    if method == "correlation":
        raise ValueError("Correlation-aware SHAP currently requires a linear classifier.")
    # Optional support if a future training run selects the Random Forest.
    return (
        shap.TreeExplainer(
            classifier,
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        ),
        "probability",
    )


def feature_groups(model):
    """Map transformed columns back to original features using fitted encoder widths."""
    groups = list(NUMERIC)
    encoder = (
        model.named_steps["preprocess"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )
    for name, categories in zip(CATEGORICAL, encoder.categories_):
        groups.extend([name] * len(categories))
    return groups


def explain_rows(model, explainer, units, rows):
    transformed = model.named_steps["preprocess"].transform(rows[FEATURES])
    result = explainer(transformed)
    values = np.asarray(result.values)
    bases = np.asarray(result.base_values)
    if values.ndim == 3:
        positive = list(model.classes_).index(1)
        values = values[:, :, positive]
        bases = bases[:, positive]
    bases = np.broadcast_to(bases, (len(rows),)).copy()
    groups = feature_groups(model)
    grouped = np.column_stack(
        [values[:, np.array(groups) == f].sum(axis=1) for f in FEATURES]
    )
    predicted = (
        model.decision_function(rows[FEATURES])
        if units == "log-odds"
        else model.predict_proba(rows[FEATURES])[:, list(model.classes_).index(1)]
    )
    # SHAP sums must reconstruct the model output in the documented units.
    np.testing.assert_allclose(bases + grouped.sum(axis=1), predicted, atol=1e-6)
    return grouped, bases


def export_explanations(root):
    """Create global evidence without fitting/replacing the already evaluated model."""
    root = Path(root)
    model_path = root / "classification_model.joblib"
    model = joblib.load(model_path)
    df = pd.read_csv(root / "data/cleveland.csv")
    training = df.loc[df.partition == "train", FEATURES]
    test = df.loc[df.partition == "test", FEATURES]
    background = model.named_steps["preprocess"].transform(training)
    explainer, units = make_explainer(model, background)
    values, bases = explain_rows(model, explainer, units, test)
    np.savez_compressed(root / "results/shap_background.npz", data=background)
    table = pd.DataFrame(values, columns=FEATURES)
    table.insert(0, "row_index", test.index)
    table.to_csv(root / "results/shap_values.csv", index=False)
    pd.DataFrame(
        {"feature": FEATURES, "mean_absolute_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_absolute_shap", ascending=False).to_csv(
        root / "results/shap_global.csv", index=False
    )
    meta = {
        "units": units,
        "background_rows": len(training),
        "explained_rows": len(test),
        "base_value": float(bases[0]),
        "shap_version": shap.__version__,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "method": "Independent/interventional transformed-feature SHAP; category columns summed by source feature",
        "limitation": "Does not account for correlated features or establish causation. Grouped values sum transformed-column attributions, not a separately refitted grouped-feature game.",
    }
    (root / "results/shap_metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Saved SHAP explanations for {len(test)} held-out records; units: {units}. Additivity verified."
    )
    return meta


def impute_original_features(model, rows):
    """Apply saved imputers only; retain the 13 raw fields and category codes.

    Using finite values lets the independent masker compare entries reliably.
    This is equivalent to the model's fitted preprocessing, not a new fit.
    """
    result = rows[FEATURES].copy().astype(float)
    preprocess = model.named_steps["preprocess"]
    for group, fields in [("numeric", NUMERIC), ("categorical", CATEGORICAL)]:
        imputer = preprocess.named_transformers_[group].named_steps["imputer"]
        result[fields] = imputer.transform(result[fields])
    return result


def explain_probability_rows(model, training_rows, rows):
    """Approximate SHAP of P(disease present), over 13 original measurements.

    All training rows are the independent background. Original categories are
    masked as whole features, so one-hot combinations remain valid. This is a
    different output scale/game from summing transformed log-odds attributions;
    the probability baseline is mean(predict_proba(training)), not sigmoid of
    mean log-odds. Never apply sigmoid separately to SHAP contributions.
    """
    background = impute_original_features(model, training_rows)
    observed = impute_original_features(model, rows)
    positive = list(model.classes_).index(1)

    def probability(values):
        frame = pd.DataFrame(values, columns=FEATURES)
        return model.predict_proba(frame)[:, positive]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    # Paired forward/reverse permutations preserve additivity. 32 cycles is an
    # approximation budget, not a statistical confidence statement. Seeding
    # each computation makes repeat requests reproducible; restore global RNG.
    with _CORRELATION_LOCK:
        state = np.random.get_state()
        try:
            explainer = shap.PermutationExplainer(probability, masker, seed=42)
            explanation = explainer(
                observed, max_evals=32 * (2 * len(FEATURES) + 1),
                batch_size=256, silent=True,
            )
        finally:
            np.random.set_state(state)
    values = np.asarray(explanation.values)
    bases = np.asarray(explanation.base_values).reshape(-1)
    target = model.predict_proba(rows[FEATURES])[:, positive]
    np.testing.assert_allclose(bases + values.sum(axis=1), target, atol=1e-8)
    np.testing.assert_allclose(bases, probability(background).mean(), atol=1e-8)
    return values, bases


def export_probability_explanations(root):
    """Save probability SHAP for test rows without fitting/changing the model.

    Explain rows separately with the same seed as the live app so an identical
    profile produces the same approximate attribution in both views.
    """
    root = Path(root)
    model_path = root / "classification_model.joblib"
    data_path = root / "data/cleveland.csv"
    model = joblib.load(model_path)
    data = pd.read_csv(data_path)
    training = data.loc[data.partition == "train", FEATURES]
    test = data.loc[data.partition == "test", FEATURES]
    all_values, all_bases = [], []
    for position in range(len(test)):
        values, bases = explain_probability_rows(model, training, test.iloc[[position]])
        all_values.append(values[0])
        all_bases.append(float(bases[0]))
        if (position + 1) % 10 == 0 or position + 1 == len(test):
            print(f"Probability SHAP: {position + 1}/{len(test)} records", flush=True)
    values = np.asarray(all_values)
    bases = np.asarray(all_bases)
    probabilities = model.predict_proba(test)[:, list(model.classes_).index(1)]
    np.testing.assert_allclose(bases + values.sum(axis=1), probabilities, atol=1e-8)
    result_dir = root / "results"
    result_dir.mkdir(exist_ok=True)
    table = pd.DataFrame(values, columns=FEATURES)
    table.insert(0, "row_index", test.index)
    table["base_value"] = bases
    table["predicted_probability"] = probabilities
    values_path = result_dir / "shap_probability_values.csv"
    table.to_csv(values_path, index=False)
    pd.DataFrame({"feature": FEATURES, "mean_absolute_shap": np.abs(values).mean(axis=0)}).sort_values(
        "mean_absolute_shap", ascending=False
    ).to_csv(result_dir / "shap_probability_global.csv", index=False)
    metadata = {
        "units": "probability", "display_units": "percentage points",
        "features": FEATURES, "background_rows": len(training),
        "explained_rows": len(test), "base_value": float(bases[0]),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        # Normalize text newlines so Windows/Git line endings do not invalidate evidence.
        "data_sha256": hashlib.sha256(data_path.read_text().encode("utf-8")).hexdigest(),
        "values_sha256": hashlib.sha256(values_path.read_text().encode("utf-8")).hexdigest(),
        "shap_version": shap.__version__, "seed": 42, "permutation_cycles": 32,
        "method": "Independent original-feature probability Permutation SHAP; identity link; full fitted-imputed training background",
        "limitation": "Approximate attributions; no correlation adjustment or causal interpretation. Numeric values saved as probability fractions, multiplied by 100 only for display.",
    }
    (result_dir / "shap_probability_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata
