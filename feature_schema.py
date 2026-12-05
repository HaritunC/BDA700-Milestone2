"""Shared feature labels and ORIGINAL UCI codes for training and the interface.
These mappings are not interchangeable with recoded Kaggle versions.
"""

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
LABELS = {
    "age": "Age (years)",
    "sex": "Sex recorded in dataset",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar > 120 mg/dL",
    "restecg": "Resting ECG",
    "thalach": "Maximum heart rate achieved (beats/min)",
    "exang": "Exercise-induced angina",
    "oldpeak": "Exercise-induced ST depression (dataset units)",
    "slope": "Peak exercise ST slope",
    "ca": "Major vessels coloured by fluoroscopy",
    "thal": "Thallium stress-test result",
}
OPTIONS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {
        1: "Typical angina",
        2: "Atypical angina",
        3: "Non-anginal pain",
        4: "Asymptomatic",
    },
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {
        0: "Normal",
        1: "ST–T abnormality",
        2: "Probable/definite LV hypertrophy",
    },
    "exang": {0: "No", 1: "Yes"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
