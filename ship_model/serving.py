"""Request validation and batched inference."""

import math
import numbers

import numpy as np

from .model import predict_proba

REQUEST_SPEC = [
    ("distance_km", 0, 100, False),
    ("items", 1, 50, True),
    ("hour", 0, 23, True),
    ("driver_rating", 1, 5, False),
    ("traffic_index", 0, 2, False),
    ("rain", 0, 1, True),
]


def validate_request(payload):
    """(row, []) for a valid request, (None, errors) otherwise."""
    errors, row = [], []
    for field, low, high, whole in REQUEST_SPEC:
        value = payload.get(field)
        if value is None:
            errors.append(f"missing: {field}")
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            errors.append(f"not a number: {field}")
        else:
            is_int = isinstance(value, numbers.Integral)
            if not is_int and not math.isfinite(value):
                errors.append(f"out of range: {field}")
            elif whole and not is_int and not float(value).is_integer():
                errors.append(f"not a whole number: {field}")
            elif not (low <= value <= high):
                errors.append(f"out of range: {field}")
            else:
                row.append(float(value))
    known = {field for field, *_ in REQUEST_SPEC}
    errors += [f"unknown field: {k}" for k in sorted((k for k in payload if k not in known), key=str)]
    return (None, errors) if errors else (row, [])


def batch_predict(model, rows, max_batch=32):
    """(probs in request order, number of forward passes), chunks of at most max_batch."""
    if max_batch < 1:
        raise ValueError("max_batch must be at least 1")
    probs, calls = [], 0
    for start in range(0, len(rows), max_batch):
        chunk = rows[start:start + max_batch]
        probs.extend(predict_proba(model, chunk).tolist())
        calls += 1
    return probs, calls
