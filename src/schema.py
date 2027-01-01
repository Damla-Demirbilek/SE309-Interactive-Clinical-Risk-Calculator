"""The 13 input variables of the risk calculator.

One place for names, labels, units and allowed values. The form, the input
validation and the model all read from here, so nothing is written twice.

Numeric variables have two ranges:
- min / max: what the form accepts (typical adult values).
- possible_min / possible_max: anything outside this cannot be a real
  measurement (e.g. cholesterol 0). data_prep.py treats such values as
  missing. Unusual but real values (e.g. cholesterol 603) are kept.

Codes and units follow the UCI Heart Disease documentation:
https://archive.ics.uci.edu/dataset/45/heart+disease
"""

# One entry per input, in the order of the UCI columns. Numeric inputs have a
# unit and two ranges; categorical inputs map each UCI code to the text the app shows.
FEATURES = {
    "age": {
        "label": "Age",
        "type": "numeric",
        "unit": "years",
        "min": 18,
        "max": 100,
        "possible_min": 1,
        "possible_max": 120,
    },
    "sex": {
        "label": "Sex",
        "type": "categorical",
        "unit": None,
        "options": {0: "Female", 1: "Male"},
    },
    "cp": {
        "label": "Chest pain type",
        "type": "categorical",
        "unit": None,
        "options": {
            1: "Typical angina",
            2: "Atypical angina",
            3: "Non-anginal pain",
            4: "Asymptomatic",
        },
    },
    "trestbps": {
        "label": "Resting blood pressure",
        "type": "numeric",
        "unit": "mm Hg",
        "min": 80,
        "max": 220,
        "possible_min": 40,
        "possible_max": 300,
    },
    "chol": {
        "label": "Serum cholesterol",
        "type": "numeric",
        "unit": "mg/dl",
        "min": 100,
        "max": 600,
        "possible_min": 50,
        "possible_max": 1000,
    },
    "fbs": {
        "label": "Fasting blood sugar > 120 mg/dl",
        "type": "categorical",
        "unit": None,
        "options": {0: "No", 1: "Yes"},
    },
    "restecg": {
        "label": "Resting ECG result",
        "type": "categorical",
        "unit": None,
        "options": {
            0: "Normal",
            1: "ST-T wave abnormality",
            2: "Left ventricular hypertrophy",
        },
    },
    "thalach": {
        "label": "Maximum heart rate during exercise",
        "type": "numeric",
        "unit": "bpm",
        "min": 60,
        "max": 220,
        "possible_min": 30,
        "possible_max": 250,
    },
    "exang": {
        "label": "Chest pain during exercise",
        "type": "categorical",
        "unit": None,
        "options": {0: "No", 1: "Yes"},
    },
    "oldpeak": {
        # negative values are real: ST elevation instead of depression
        "label": "ST depression during exercise",
        "type": "numeric",
        "unit": "mm",
        "min": -3.0,
        "max": 7.0,
        "possible_min": -5.0,
        "possible_max": 10.0,
    },
    "slope": {
        "label": "Slope of the peak exercise ST segment",
        "type": "categorical",
        "unit": None,
        "options": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    },
    "ca": {
        "label": "Major vessels coloured by fluoroscopy",
        "type": "categorical",
        "unit": None,
        "options": {0: "0", 1: "1", 2: "2", 3: "3"},
    },
    "thal": {
        "label": "Thallium stress test result",
        "type": "categorical",
        "unit": None,
        # UCI uses the codes 3, 6 and 7 (not 1, 2, 3) for the thallium result
        "options": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    },
}

# Lists built from FEATURES, so a new or renamed input only has to be changed above.
FEATURE_NAMES = list(FEATURES)
NUMERIC_FEATURES = [name for name, info in FEATURES.items() if info["type"] == "numeric"]
CATEGORICAL_FEATURES = [name for name, info in FEATURES.items() if info["type"] == "categorical"]

TARGET = "target"  # 1 = heart disease (UCI num > 0), 0 = no heart disease
