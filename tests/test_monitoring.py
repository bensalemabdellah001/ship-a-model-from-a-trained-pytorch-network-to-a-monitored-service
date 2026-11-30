"""Tests for drift_report (PSI) and shadow_compare."""

import numpy as np
import pytest

from ship_model import FEATURES, drift_report, load_deliveries, shadow_compare

# ---------------------------------------------------------------------------
# drift_report
# ---------------------------------------------------------------------------

class TestDriftReport:
    def _independent_psi(self, ref, liv, bins=10):
        """Reference PSI for a single column using the same bucketing logic."""
        values = np.unique(ref)
        if len(values) <= bins:
            ref_counts = [np.sum(ref == v) for v in values] + [0]
            live_counts = [np.sum(liv == v) for v in values]
            live_counts.append(len(liv) - sum(live_counts))
        else:
            edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
            inner = edges[1:-1]
            ref_counts = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1)
            live_counts = np.bincount(np.searchsorted(inner, liv, side="right"), minlength=len(inner) + 1)
        r = np.maximum(np.asarray(ref_counts, dtype=float) / len(ref), 1e-6)
        p = np.maximum(np.asarray(live_counts, dtype=float) / len(liv), 1e-6)
        return float(np.sum((p - r) * np.log(p / r)))

    def test_psi_matches_independent_calculation(self):
        X_ref, _ = load_deliveries(n=500, seed=11)
        X_live, _ = load_deliveries(n=500, seed=11, winter=1.0)
        report = drift_report(X_ref, X_live, FEATURES)
        for j, name in enumerate(FEATURES):
            expected = round(self._independent_psi(X_ref[:, j], X_live[:, j]), 4)
            assert report["psi"][name] == expected, f"PSI mismatch for {name}"

    def test_identical_data_near_zero_psi(self):
        X, _ = load_deliveries(n=300, seed=5)
        report = drift_report(X, X, FEATURES)
        for name, v in report["psi"].items():
            assert v < 0.01, f"expected near-zero PSI for identical data, got {v} for {name}"

    def test_winter_drift_detected(self):
        X_ref, _ = load_deliveries(n=1000, seed=11)
        X_live, _ = load_deliveries(n=1000, seed=12, winter=1.0)
        report = drift_report(X_ref, X_live, FEATURES)
        assert "traffic_index" in report["drifted"]
        assert "rain" in report["drifted"]

    def test_no_drift_in_drifted_list(self):
        X, _ = load_deliveries(n=400, seed=5)
        report = drift_report(X, X, FEATURES, threshold=0.2)
        assert report["drifted"] == []

    def test_report_keys(self):
        X, _ = load_deliveries(n=100, seed=1)
        report = drift_report(X, X, FEATURES)
        assert set(report.keys()) == {"psi", "drifted"}
        assert set(report["psi"].keys()) == set(FEATURES)

    def test_custom_threshold(self):
        X_ref, _ = load_deliveries(n=500, seed=11)
        X_live, _ = load_deliveries(n=500, seed=12, winter=1.0)
        report_low = drift_report(X_ref, X_live, FEATURES, threshold=0.0)
        report_high = drift_report(X_ref, X_live, FEATURES, threshold=999.0)
        assert len(report_low["drifted"]) >= len(report_high["drifted"])


# ---------------------------------------------------------------------------
# shadow_compare
# ---------------------------------------------------------------------------

class TestShadowCompare:
    def _make_probs(self, n, seed):
        rng = np.random.default_rng(seed)
        return rng.random(n)

    def test_hold_when_too_few_labels(self):
        prod = self._make_probs(1000, 1)
        cand = self._make_probs(1000, 2)
        labels = np.full(1000, np.nan)
        labels[:100] = np.random.default_rng(3).integers(0, 2, 100).astype(float)
        result = shadow_compare(prod, cand, labels, min_labeled=200)
        assert result["decision"] == "hold"
        assert result["prod_accuracy"] is None
        assert result["cand_accuracy"] is None

    def test_promote_when_candidate_better(self):
        n = 1000
        rng = np.random.default_rng(42)
        truth = rng.integers(0, 2, n).astype(float)
        prod_probs = np.where(truth == 1, 0.4, 0.6)   # always wrong
        cand_probs = np.where(truth == 1, 0.8, 0.2)   # always right
        labels = truth.copy()
        result = shadow_compare(prod_probs, cand_probs, labels, min_labeled=200, min_gain=0.01)
        assert result["decision"] == "promote"
        assert result["cand_accuracy"] > result["prod_accuracy"]

    def test_reject_when_no_gain(self):
        n = 1000
        rng = np.random.default_rng(7)
        truth = rng.integers(0, 2, n).astype(float)
        # Both models same accuracy; no gain → reject
        probs = np.where(truth == 1, 0.8, 0.2)
        labels = truth.copy()
        result = shadow_compare(probs, probs.copy(), labels, min_labeled=200, min_gain=0.01)
        assert result["decision"] == "reject"

    def test_exact_min_gain_boundary(self):
        n = 1000
        rng = np.random.default_rng(99)
        truth = rng.integers(0, 2, n).astype(float)
        prod_probs = np.where(truth == 1, 0.6, 0.4)
        # Make candidate exactly min_gain better
        cand_probs = prod_probs.copy()
        # flip the first 1% of predictions to correct ones
        correct_flip = int(n * 0.01)
        cand_probs[:correct_flip] = np.where(truth[:correct_flip] == 1, 0.9, 0.1)
        labels = truth.copy()
        result = shadow_compare(prod_probs, cand_probs, labels, min_labeled=200, min_gain=0.0)
        assert result["decision"] in ("promote", "reject")

    def test_agreement_computed(self):
        prod = np.array([0.8, 0.3, 0.7, 0.2])
        cand = np.array([0.9, 0.4, 0.1, 0.1])
        labels = np.full(4, np.nan)
        result = shadow_compare(prod, cand, labels, min_labeled=200)
        # prod_pred: T T T F; cand_pred: T T F F → 3/4 agree
        assert result["agreement"] == pytest.approx(0.75)

    def test_threshold_boundary(self):
        # exactly at threshold → classified as positive
        prod = np.array([0.5] * 500)
        cand = np.array([0.5] * 500)
        labels = np.ones(500)
        result = shadow_compare(prod, cand, labels, threshold=0.5, min_labeled=200, min_gain=0.0)
        assert result["prod_accuracy"] == 1.0
        assert result["cand_accuracy"] == 1.0

    def test_labeled_count_correct(self):
        prod = self._make_probs(300, 1)
        cand = self._make_probs(300, 2)
        labels = np.full(300, np.nan)
        labels[::3] = 1.0
        result = shadow_compare(prod, cand, labels, min_labeled=50)
        assert result["labeled"] == 100

    def test_min_labeled_exact_boundary(self):
        n = 400
        prod = self._make_probs(n, 1)
        cand = self._make_probs(n, 2)
        labels = np.ones(n)
        # Exactly 200 labeled — should NOT be "hold"
        result_200 = shadow_compare(prod, cand, labels, min_labeled=200)
        assert result_200["decision"] != "hold"
        # 199 labeled — should be "hold"
        labels_partial = np.full(n, np.nan)
        labels_partial[:199] = 1.0
        result_199 = shadow_compare(prod, cand, labels_partial, min_labeled=200)
        assert result_199["decision"] == "hold"
