"""Simulated weight quantization (fake-quantization, not real int8)."""

import copy

import torch
from torch import nn


def quantize_weights(model, bits=8):
    """Copy of model with per-row symmetric fake-quantized Linear weights, and its size report."""
    if bits < 2:
        raise ValueError("bits must be at least 2")
    qmodel = copy.deepcopy(model)
    level = 2 ** (bits - 1) - 1

    n_weights = n_rows = n_biases = 0
    with torch.no_grad():
        for layer in qmodel.modules():
            if not isinstance(layer, nn.Linear):
                continue
            w = layer.weight
            scale = w.abs().amax(dim=1) / level
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            s = scale.unsqueeze(1)
            w.copy_(torch.clamp(torch.round(w / s), -level, level) * s)

            n_weights += w.numel()
            n_rows += w.shape[0]
            if layer.bias is not None:
                n_biases += layer.bias.numel()

    float_bytes = 4 * (n_weights + n_biases)
    quantized_bytes = (n_weights * bits) // 8 + 4 * n_rows + 4 * n_biases
    size = {
        "float_bytes": float_bytes,
        "quantized_bytes": quantized_bytes,
        "ratio": round(float_bytes / quantized_bytes, 2),
    }
    return qmodel, size
