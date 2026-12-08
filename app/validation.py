"""Input validation for the patient form.

validate(patient) -> (is_valid, errors)

Ranges and allowed options come from src/schema.py, so they are not
written again here.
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
    return isinstance(value, numbers.Real) and not math.isnan(value)


def _format(value):
    # 100.0 -> "100", 6.5 -> "6.5"
    return f"{value:g}"


def check_numeric(value, info):
    label = info["label"]
    unit = f" {info['unit']}" if info["unit"] else ""

    if not _is_number(value):
        return f"{label} must be a number."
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
    """
    errors = []

    for name, info in FEATURES.items():
        if name not in patient:
            # missing fields get their own check later (Dec 9)
            continue

        value = patient[name]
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
