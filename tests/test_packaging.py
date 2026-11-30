"""Tests for save_artifact, load_artifact, and export_model round trips."""

import io

import numpy as np
import torch

from ship_model import (
    export_model,
    load_artifact,
    predict_proba,
    save_artifact,
)


class TestSaveLoadArtifact:
    def test_roundtrip_identical_predictions(self, trained_model):
        model, X_test, _ = trained_model
        blob = save_artifact(model, {"v": "1"})
        reloaded, _ = load_artifact(blob)
        np.testing.assert_array_equal(
            predict_proba(model, X_test),
            predict_proba(reloaded, X_test),
        )

    def test_metadata_preserved(self, trained_model):
        model, _, _ = trained_model
        meta = {"version": "2.0", "features": ["a", "b"], "score": 0.95}
        blob = save_artifact(model, meta)
        _, loaded_meta = load_artifact(blob)
        assert loaded_meta == meta

    def test_returns_bytes(self, trained_model):
        model, _, _ = trained_model
        blob = save_artifact(model, {})
        assert isinstance(blob, bytes)
        assert len(blob) > 0

    def test_reloaded_model_in_eval_mode(self, trained_model):
        model, _, _ = trained_model
        blob = save_artifact(model, {})
        reloaded, _ = load_artifact(blob)
        assert not reloaded.training

    def test_reloaded_buffers_correct(self, trained_model):
        model, _, _ = trained_model
        blob = save_artifact(model, {})
        reloaded, _ = load_artifact(blob)
        torch.testing.assert_close(model.mean, reloaded.mean)
        torch.testing.assert_close(model.std, reloaded.std)

    def test_hidden_width_preserved(self, trained_model):
        model, _, _ = trained_model
        blob = save_artifact(model, {})
        reloaded, _ = load_artifact(blob)
        assert model.layers[0].out_features == reloaded.layers[0].out_features


class TestExportModel:
    def test_torchscript_roundtrip_zero_diff(self, trained_model):
        model, X_test, _ = trained_model
        example = torch.as_tensor(X_test[:4])
        script_bytes = export_model(model, example)
        loaded = torch.jit.load(io.BytesIO(script_bytes))
        with torch.no_grad():
            diff = float((loaded(torch.as_tensor(X_test)) - model(torch.as_tensor(X_test))).abs().max())
        assert diff == 0.0

    def test_export_returns_bytes(self, trained_model):
        model, X_test, _ = trained_model
        result = export_model(model, torch.as_tensor(X_test[:2]))
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_torchscript_predictions_match_predict_proba(self, trained_model):
        model, X_test, _ = trained_model
        script_bytes = export_model(model, torch.as_tensor(X_test[:4]))
        loaded = torch.jit.load(io.BytesIO(script_bytes))
        with torch.no_grad():
            ts_probs = torch.softmax(loaded(torch.as_tensor(X_test)), dim=1)[:, 1].numpy()
        orig_probs = predict_proba(model, X_test)
        np.testing.assert_array_equal(ts_probs, orig_probs)
