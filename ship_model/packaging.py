"""Artifact serialization and TorchScript export."""

import io

import numpy as np
import torch

from .model import DeliveryNet


def save_artifact(model, metadata):
    """Bytes holding the state dict, the hidden width and the metadata."""
    buffer = io.BytesIO()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden": model.layers[0].out_features,
            "metadata": dict(metadata),
        },
        buffer,
    )
    return buffer.getvalue()


def load_artifact(blob):
    """Rebuild a DeliveryNet from save_artifact bytes; return (model in eval mode, metadata)."""
    artifact = torch.load(io.BytesIO(blob), weights_only=True)
    state = artifact["state_dict"]
    model = DeliveryNet(state["mean"], state["std"], hidden=artifact["hidden"])
    model.load_state_dict(state)
    model.eval()
    return model, artifact["metadata"]


def export_model(model, example_input):
    """Trace the model in eval mode and return TorchScript bytes."""
    model.eval()
    example = torch.as_tensor(np.asarray(example_input, dtype=np.float32))
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    return buffer.getvalue()
