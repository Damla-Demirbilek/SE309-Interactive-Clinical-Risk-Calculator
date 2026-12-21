# Scenario cards (fictional patients)

These patients are **made up** for the usability test. They are not real people and
not taken from the data set. Participants enter only these values.

Values use the units of the app's form (`src/schema.py`).

## Card A

| Variable | Value |
|---|---|
| Age | 42 years |
| Sex | Female |
| Chest pain type | Non-anginal pain |
| Resting blood pressure | 118 mm Hg |
| Serum cholesterol | 195 mg/dl |
| Fasting blood sugar > 120 mg/dl | No |
| Resting ECG result | Normal |
| Maximum heart rate during exercise | 172 bpm |
| Chest pain during exercise | No |
| ST depression during exercise | 0.0 mm |
| Slope of the peak exercise ST segment | Upsloping |
| Major vessels coloured by fluoroscopy | 0 |
| Thallium stress test result | Normal |

## Card B

| Variable | Value |
|---|---|
| Age | 63 years |
| Sex | Male |
| Chest pain type | Asymptomatic |
| Resting blood pressure | 150 mm Hg |
| Serum cholesterol | 268 mg/dl |
| Fasting blood sugar > 120 mg/dl | Yes |
| Resting ECG result | Left ventricular hypertrophy |
| Maximum heart rate during exercise | 118 bpm |
| Chest pain during exercise | Yes |
| ST depression during exercise | 2.6 mm |
| Slope of the peak exercise ST segment | Flat |
| Major vessels coloured by fluoroscopy | 2 |
| Thallium stress test result | Reversible defect |

## Card C

| Variable | Value |
|---|---|
| Age | 56 years |
| Sex | Male |
| Chest pain type | Atypical angina |
| Resting blood pressure | 135 mm Hg |
| Serum cholesterol | 240 mg/dl |
| Fasting blood sugar > 120 mg/dl | No |
| Resting ECG result | Normal |
| Maximum heart rate during exercise | 148 bpm |
| Chest pain during exercise | No |
| ST depression during exercise | 1.0 mm |
| Slope of the peak exercise ST segment | Flat |
| Major vessels coloured by fluoroscopy | 0 |
| Thallium stress test result | Normal |

*Design of the cards:* A is a clearly low-risk patient, B a clearly high-risk patient
and C is in between, so that a small change (task T5) moves the risk visibly. With
the draft model of 13 Dec, A ≈ 1%, B ≈ 99% and C ≈ 23% (33% with chest pain during
exercise). The facilitator checks the values again in the final app.
