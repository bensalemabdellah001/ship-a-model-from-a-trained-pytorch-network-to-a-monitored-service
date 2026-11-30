"""Tests for batch_predict — call counts, ordering, edge cases."""

import numpy as np
import pytest

from ship_model import batch_predict, predict_proba


class TestBatchPredict:
    def test_call_count_exact_multiple(self, trained_model):
        model, X_test, _ = trained_model
        # Use all 40 test rows with max_batch=10 → exactly 4 calls
        rows = X_test[:40].tolist()
        _, calls = batch_predict(model, rows, max_batch=10)
        assert calls == 4

    def test_call_count_with_remainder(self, trained_model):
        model, X_test, _ = trained_model
        rows = X_test[:10].tolist()
        _, calls = batch_predict(model, rows, max_batch=3)
        assert calls == 4  # 3+3+3+1

    def test_call_count_single_batch(self, trained_model):
        model, X_test, _ = trained_model
        rows = X_test[:8].tolist()
        _, calls = batch_predict(model, rows, max_batch=100)
        assert calls == 1

    def test_probs_match_predict_proba(self, trained_model):
        model, X_test, _ = trained_model
        rows = X_test[:40].tolist()
        probs, _ = batch_predict(model, rows, max_batch=16)
        expected = predict_proba(model, X_test[:40])
        np.testing.assert_allclose(probs, expected, atol=1e-6)

    def test_order_preserved_across_batches(self, trained_model):
        model, X_test, _ = trained_model
        rows = X_test[:30].tolist()
        probs_batched, _ = batch_predict(model, rows, max_batch=7)
        probs_single = predict_proba(model, X_test[:30]).tolist()
        np.testing.assert_allclose(probs_batched, probs_single, atol=1e-6)

    def test_single_row(self, trained_model):
        model, X_test, _ = trained_model
        rows = [X_test[0].tolist()]
        probs, calls = batch_predict(model, rows, max_batch=32)
        assert len(probs) == 1
        assert calls == 1

    def test_empty_rows(self, trained_model):
        model, _, _ = trained_model
        probs, calls = batch_predict(model, [], max_batch=32)
        assert probs == []
        assert calls == 0

    def test_max_batch_one(self, trained_model):
        model, X_test, _ = trained_model
        rows = X_test[:5].tolist()
        probs, calls = batch_predict(model, rows, max_batch=1)
        assert calls == 5
        expected = predict_proba(model, X_test[:5])
        np.testing.assert_allclose(probs, expected, atol=1e-6)

    def test_max_batch_zero_raises(self, trained_model):
        model, X_test, _ = trained_model
        with pytest.raises(ValueError):
            batch_predict(model, X_test[:4].tolist(), max_batch=0)

    def test_probs_in_zero_one(self, trained_model):
        model, X_test, _ = trained_model
        probs, _ = batch_predict(model, X_test.tolist(), max_batch=32)
        assert all(0.0 <= p <= 1.0 for p in probs)
