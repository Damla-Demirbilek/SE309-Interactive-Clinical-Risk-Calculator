"""Input validation for the patient form.

validate(patient) -> (is_valid, errors)

Ranges and allowed options come from src/schema.py, so they are not
written again here.

Checks, in this order for each field:
1. missing  - the field is not there, or it is empty (None / NaN)
2. type     - numeric fields must be numbers
3. possible - outside possible_min / possible_max cannot be a real
              measurement (e.g. cholesterol 0), usually a typing error
4. range    - outside min / max is not accepted by the form
"""

import math
import numbers
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.schema import FEATURES  # noqa: E402


def _is_number(value):
    # bool is a subclass of int, but True/False is not a valid number here
    if isinstance(value, bool):
        return False
    # numbers.Real also accepts numpy numbers (e.g. np.int64 from a DataFrame row)
    return isinstance(value, numbers.Real)


def _is_missing(value):
    # an empty form field gives None, an empty DataFrame cell gives NaN
    if value is None:
        return True
    return _is_number(value) and math.isnan(value)


def _format(value):
    # 100.0 -> "100", 6.5 -> "6.5"
    return f"{value:g}"


def check_numeric(value, info):
    label = info["label"]
    unit = f" {info['unit']}" if info["unit"] else ""

    if not _is_number(value):
        return f"{label} must be a number."
    if value < info["possible_min"] or value > info["possible_max"]:
        return (
            f"{label} of {_format(value)}{unit} is not a possible value. "
            f"Please check for a typing error."
        )
    if value < info["min"] or value > info["max"]:
        return (
            f"{label} must be between {_format(info['min'])} "
            f"and {_format(info['max'])}{unit}."
        )
    return None


def check_categorical(value, info):
    label = info["label"]
    if isinstance(value, bool) or value not in info["options"]:
        allowed = ", ".join(info["options"].values())
        return f"{label} must be one of: {allowed}."
    return None


def validate(patient):
    """Check one patient's input.

    patient: dict with the keys in FEATURE_NAMES, e.g. {"age": 54, "sex": 1, ...}
    Returns (is_valid, errors). errors is an empty list when the input is valid.
    Errors follow the order of the form, one message per field at most.
    """
    errors = []

    for name, info in FEATURES.items():
        value = patient.get(name)

        if _is_missing(value):
            errors.append(f"{info['label']} is required.")
            continue

        if info["type"] == "numeric":
            error = check_numeric(value, info)
        else:
            error = check_categorical(value, info)

        if error:
            errors.append(error)

    unknown = [key for key in patient if key not in FEATURES]
    for key in unknown:
        errors.append(f"Unknown field: {key}.")

    return len(errors) == 0, errors
