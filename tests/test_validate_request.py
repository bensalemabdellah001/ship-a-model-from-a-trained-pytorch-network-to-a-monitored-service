"""Tests for validate_request — error types, ordering, edge cases."""

import math

from ship_model import validate_request

VALID = {
    "distance_km": 4.2,
    "items": 3,
    "hour": 18,
    "driver_rating": 4.8,
    "traffic_index": 0.7,
    "rain": 1,
}


def _errors(payload):
    _, errs = validate_request(payload)
    return errs


def _row(payload):
    row, _ = validate_request(payload)
    return row


class TestValidPayload:
    def test_valid_returns_row_and_empty_errors(self):
        row, errors = validate_request(VALID)
        assert errors == []
        assert row == [4.2, 3.0, 18.0, 4.8, 0.7, 1.0]

    def test_row_is_floats(self):
        row, _ = validate_request(VALID)
        assert all(isinstance(v, float) for v in row)

    def test_boundary_values(self):
        payload = {**VALID, "distance_km": 0, "items": 1, "hour": 0,
                   "driver_rating": 1, "traffic_index": 0, "rain": 0}
        row, errors = validate_request(payload)
        assert errors == []
        payload2 = {**VALID, "distance_km": 100, "items": 50, "hour": 23,
                    "driver_rating": 5, "traffic_index": 2, "rain": 1}
        row2, errors2 = validate_request(payload2)
        assert errors2 == []


class TestMissingFields:
    def test_single_missing(self):
        p = {k: v for k, v in VALID.items() if k != "rain"}
        errs = _errors(p)
        assert any("missing: rain" in e for e in errs)

    def test_all_missing(self):
        errs = _errors({})
        assert len(errs) == 6
        assert all("missing:" in e for e in errs)

    def test_missing_error_prefix(self):
        errs = _errors({"distance_km": 5})
        for e in errs:
            assert e.startswith("missing:") or e.startswith("not a") or e.startswith("out of") or e.startswith("unknown")


class TestNotANumber:
    def test_string_value(self):
        errs = _errors({**VALID, "driver_rating": "high"})
        assert any("not a number: driver_rating" in e for e in errs)

    def test_bool_true_rejected(self):
        errs = _errors({**VALID, "rain": True})
        assert any("not a number: rain" in e for e in errs)

    def test_bool_false_rejected(self):
        errs = _errors({**VALID, "hour": False})
        assert any("not a number: hour" in e for e in errs)

    def test_none_value_is_missing_not_type_error(self):
        errs = _errors({**VALID, "items": None})
        assert any("missing: items" in e for e in errs)

    def test_list_rejected(self):
        errs = _errors({**VALID, "distance_km": [1, 2]})
        assert any("not a number: distance_km" in e for e in errs)


class TestOutOfRange:
    def test_negative_distance(self):
        errs = _errors({**VALID, "distance_km": -0.001})
        assert any("out of range: distance_km" in e for e in errs)

    def test_distance_too_large(self):
        errs = _errors({**VALID, "distance_km": 100.001})
        assert any("out of range: distance_km" in e for e in errs)

    def test_hour_too_large(self):
        errs = _errors({**VALID, "hour": 24})
        assert any("out of range: hour" in e for e in errs)

    def test_rating_below_one(self):
        errs = _errors({**VALID, "driver_rating": 0.9})
        assert any("out of range: driver_rating" in e for e in errs)

    def test_nan_distance(self):
        errs = _errors({**VALID, "distance_km": float("nan")})
        assert any("out of range: distance_km" in e for e in errs)

    def test_inf_distance(self):
        errs = _errors({**VALID, "distance_km": math.inf})
        assert any("out of range: distance_km" in e for e in errs)

    def test_neg_inf(self):
        errs = _errors({**VALID, "traffic_index": -math.inf})
        assert any("out of range: traffic_index" in e for e in errs)


class TestWholeNumber:
    def test_float_items_rejected(self):
        errs = _errors({**VALID, "items": 2.5})
        assert any("not a whole number: items" in e for e in errs)

    def test_float_hour_rejected(self):
        errs = _errors({**VALID, "hour": 18.5})
        assert any("not a whole number: hour" in e for e in errs)

    def test_float_rain_rejected(self):
        errs = _errors({**VALID, "rain": 0.5})
        assert any("not a whole number: rain" in e for e in errs)

    def test_float_that_is_integer_accepted(self):
        # 3.0 is a float but is_integer() == True — still not whole for items
        # because items requires Integral type (is_int check)
        # Actually validate_request uses: whole and not is_int and not float(value).is_integer()
        # So 3.0 (float) with is_integer() True should pass the whole check
        row, errors = validate_request({**VALID, "items": 3.0})
        assert errors == []

    def test_non_whole_distance_accepted(self):
        # distance_km is not a whole field, floats are fine
        row, errors = validate_request({**VALID, "distance_km": 4.567})
        assert errors == []


class TestUnknownFields:
    def test_unknown_field_added(self):
        errs = _errors({**VALID, "tip": 2})
        assert any("unknown field: tip" in e for e in errs)

    def test_multiple_unknown_fields_sorted(self):
        errs = _errors({**VALID, "zzz": 1, "aaa": 2})
        unknown = [e for e in errs if e.startswith("unknown field:")]
        assert unknown == ["unknown field: aaa", "unknown field: zzz"]

    def test_unknown_errors_come_after_field_errors(self):
        # unknown fields must appear after per-field errors
        errs = _errors({**VALID, "distance_km": -1, "bogus": 99})
        field_idx = next(i for i, e in enumerate(errs) if "distance_km" in e)
        unknown_idx = next(i for i, e in enumerate(errs) if "bogus" in e)
        assert field_idx < unknown_idx


class TestErrorOrdering:
    def test_errors_follow_spec_order(self):
        # Remove all required fields and check error order matches FEATURES order
        errs = _errors({"unknown_x": 1})
        field_errors = [e for e in errs if "missing:" in e]
        fields = [e.split(": ")[1] for e in field_errors]
        expected = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]
        assert fields == expected
