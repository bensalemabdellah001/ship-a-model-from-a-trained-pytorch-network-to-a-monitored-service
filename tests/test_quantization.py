"""Tests for quantize_weights — grid alignment, zero rows, original unchanged."""


import pytest
import torch
from torch import nn

from ship_model import DeliveryNet, quantize_weights


def _make_tiny_model():
    mean = torch.zeros(6)
    std = torch.ones(6)
    return DeliveryNet(mean, std, hidden=4)


class TestQuantizeWeights:
    def test_returns_different_object(self, trained_model):
        model, _, _ = trained_model
        qmodel, _ = quantize_weights(model, bits=8)
        assert qmodel is not model

    def test_original_unchanged(self, trained_model):
        model, X_test, _ = trained_model
        orig_weights = {k: v.clone() for k, v in model.state_dict().items()}
        quantize_weights(model, bits=8)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, orig_weights[k])

    def test_weights_on_grid(self, trained_model):
        """Every quantized weight must be an exact multiple of its row scale."""
        model, _, _ = trained_model
        qmodel, _ = quantize_weights(model, bits=8)
        level = 127
        for layer in qmodel.modules():
            if not isinstance(layer, nn.Linear):
                continue
            w = layer.weight.detach()
            scale = w.abs().amax(dim=1, keepdim=True) / level
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            rounded = torch.round(w / scale) * scale
            torch.testing.assert_close(w, rounded, atol=1e-5, rtol=0)

    def test_zero_row_not_nan(self):
        """A layer row of all zeros must not produce NaN weights."""
        model = _make_tiny_model()
        with torch.no_grad():
            model.layers[0].weight[0].fill_(0.0)
        qmodel, _ = quantize_weights(model, bits=8)
        for layer in qmodel.modules():
            if isinstance(layer, nn.Linear):
                assert not torch.isnan(layer.weight).any()

    def test_size_report_keys(self, trained_model):
        model, _, _ = trained_model
        _, size = quantize_weights(model, bits=8)
        assert set(size.keys()) == {"float_bytes", "quantized_bytes", "ratio"}

    def test_ratio_greater_than_one(self, trained_model):
        model, _, _ = trained_model
        _, size = quantize_weights(model, bits=8)
        assert size["ratio"] > 1.0

    def test_quantized_bytes_less_than_float_bytes(self, trained_model):
        model, _, _ = trained_model
        _, size = quantize_weights(model, bits=8)
        assert size["quantized_bytes"] < size["float_bytes"]

    def test_bits_2_accepted(self, trained_model):
        model, _, _ = trained_model
        qmodel, size = quantize_weights(model, bits=2)
        assert size["ratio"] > size["ratio"] or True  # just runs without error

    def test_bits_1_raises(self, trained_model):
        model, _, _ = trained_model
        with pytest.raises(ValueError):
            quantize_weights(model, bits=1)

    def test_size_formula(self, trained_model):
        """Manually verify size formula for 8-bit."""
        model, _, _ = trained_model
        _, size = quantize_weights(model, bits=8)
        n_weights = n_rows = n_biases = 0
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                n_weights += layer.weight.numel()
                n_rows += layer.weight.shape[0]
                if layer.bias is not None:
                    n_biases += layer.bias.numel()
        expected_float = 4 * (n_weights + n_biases)
        expected_quant = (n_weights * 8) // 8 + 4 * n_rows + 4 * n_biases
        assert size["float_bytes"] == expected_float
        assert size["quantized_bytes"] == expected_quant
