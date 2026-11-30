"""
Ship a Model: From a Trained PyTorch Network to a Monitored Service

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - set_seed
# ---- provided: the delivery data (do not edit)
import numpy as np

FEATURES = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]


def load_deliveries(n=2400, seed=11, winter=0.0):
    """Past deliveries: six numbers per order, and 1 if it arrived late, 0 if on time.

    winter between 0 and 1 makes traffic heavier and rain more common, and rain matters more,
    the way it does in a winter month.
    """
    rs = np.random.RandomState(seed)
    distance = rs.gamma(2.0, 2.5, size=n)
    items = rs.randint(1, 12, size=n).astype(float)
    hour = rs.randint(8, 23, size=n).astype(float)
    rating = np.clip(rs.normal(4.6, 0.3, size=n), 1.0, 5.0)
    traffic = np.clip(rs.normal(0.4 + 0.3 * winter, 0.2, size=n), 0.0, 2.0)
    rain = (rs.rand(n) < 0.15 + 0.35 * winter).astype(float)
    rush = ((hour >= 17) & (hour <= 19)).astype(float)
    z = (-3.4 + 0.28 * distance + 0.06 * items + 1.4 * rush + 2.0 * traffic
         + (0.6 + 2.4 * winter) * rain - 1.2 * (rating - 4.6))
    late = (rs.rand(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.int64)
    X = np.column_stack([distance, items, hour, rating, traffic, rain]).astype(np.float32)
    return X, late
# ---- end provided


import random
import torch


def set_seed(seed):
    """Seed Python's random, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Step 2 - make_loader
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X, y, batch_size=64, seed=0, shuffle=True):
    """DataLoader over float32 X and int64 y, shuffled by its own seeded generator."""
    dataset = TensorDataset(
        torch.as_tensor(X,dtype=torch.float32),
        torch.as_tensor(y,dtype=torch.int64)
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

# Step 3 - DeliveryNet
import torch
from torch import nn


class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std buffers and returns 2 logits."""

    def __init__(self, mean, std, hidden=32):
        super().__init__()
        mean = torch.as_tensor(mean,dtype = torch.float32).clone()
        std = torch.as_tensor(std,dtype = torch.float32).clone()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        n_features = mean.shape[0]
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

        

    def forward(self, x):
        return self.layers((x-self.mean)/self.std)

# Step 4 - train_model
import numpy as np
import torch
from torch import nn


def train_model(X, y, seed=0, epochs=8, lr=1e-2, batch_size=64, hidden=32):
    """Seeded training of a DeliveryNet; returns (model, per-epoch mean losses).""" 
    set_seed(seed)

    X_np = np.asarray(X, dtype=np.float32)
    mean = X_np.mean(axis=0)
    std = np.maximum(X_np.std(axis=0), 1e-6)

    model = DeliveryNet(mean, std, hidden=hidden)
    loader = make_loader(X, y, batch_size=batch_size, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    epoch_losses = []
    model.train()
    for _ in range(epochs):
        total, count = 0.0, 0
        for xb,yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb),yb)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(xb)
            count += len(xb)
        epoch_losses.append(total/count)
    model.eval()
    return model,epoch_losses

# Step 5 - predict_proba
import numpy as np
import torch


def predict_proba(model, X):
    """Probability of class 1 for each row, as a NumPy array, in eval mode without gradients."""
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(X,dtype = np.float32))
        probs = torch.softmax(model(x),dim=1)[:,1]
    return probs.numpy()

# Step 6 - validate_request
def validate_request(payload):
    """(row, []) for a valid request, (None, errors) otherwise."""
    errors, row = [], []
    import math
    import numbers
    import numpy as np
    REQUEST_SPEC = [
        ("distance_km", 0, 100, False),
        ("items", 1, 50, True),
        ("hour", 0, 23, True),
        ("driver_rating", 1, 5, False),
        ("traffic_index", 0, 2, False),
        ("rain", 0, 1, True),
    ]
    for field, low, high, whole in REQUEST_SPEC:
        value = payload.get(field)
        if value is None:
            errors.append(f"missing: {field}")
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            errors.append(f"not a number: {field}")
        else:
            is_int = isinstance(value, numbers.Integral)   # ints can be huge: never float() them early
            if not is_int and not math.isfinite(value):
                errors.append(f"out of range: {field}")    # nan / inf fit no range
            elif whole and not is_int and not float(value).is_integer():
                errors.append(f"not a whole number: {field}")
            elif not (low <= value <= high):
                errors.append(f"out of range: {field}")
            else:
                row.append(float(value))
    known = {field for field, *_ in REQUEST_SPEC}
    errors += [f"unknown field: {k}" for k in sorted((k for k in payload if k not in known), key=str)]
    return (None, errors) if errors else (row, [])

# Step 7 - save_artifact
import io
import torch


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

# Step 8 - load_artifact
import io
import torch


def load_artifact(blob):
    """Rebuild a DeliveryNet from save_artifact bytes; return (model in eval mode, metadata)."""
    artifact = torch.load(io.BytesIO(blob),weights_only = True)
    state = artifact["state_dict"]
    model = DeliveryNet(state["mean"],state["std"],hidden = artifact["hidden"])
    model.load_state_dict(state)
    model.eval()
    return model, artifact["metadata"]

# Step 9 - export_model
import io
import torch


def export_model(model, example_input):
    """Trace the model in eval mode and return TorchScript bytes."""
    model.eval()
    example = torch.as_tensor(np.asarray(example_input,dtype = np.float32))
    with torch.no_grad():
        traced = torch.jit.trace(model,example)
    buffer = io.BytesIO()
    torch.jit.save(traced,buffer)
    return buffer.getvalue()

# Step 10 - batch_predict
import numpy as np
import torch


def batch_predict(model, rows, max_batch=32):
    """(probs in request order, number of forward passes), chunks of at most max_batch."""
    if max_batch <1:
        raise ValueError("max_batch must be at least 1")
    probs, calls = [],0
    for start in range(0, len(rows), max_batch):
        chunk  = rows[start:start+max_batch]
        probs.extend(predict_proba(model, chunk).tolist())
        calls +=1
    return probs, calls

# Step 11 - quantize_weights
import copy
import torch
from torch import nn


def quantize_weights(model, bits=8):
    """Copy of model with per-row symmetric fake-quantized Linear weights, and its size report."""
    if bits<2:
        raise ValueError("bits must be at least 2")
    qmodel = copy.deepcopy(model)
    level = 2 ** (bits - 1) - 1                      # L: 127 for 8 bits

    n_weights = n_rows = n_biases = 0
    with torch.no_grad():
        for layer in qmodel.modules():
            if not isinstance(layer, nn.Linear):
                continue
            w = layer.weight
            scale = w.abs().amax(dim=1) / level      # one scale per output row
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

# Step 12 - drift_report
import numpy as np


def drift_report(reference, live, names, bins=10, threshold=0.2):
    """PSI per column and the columns above threshold."""
    reference = np.asarray(reference)
    live = np.asarray(live)
    psi, drifted = {}, []
    for j, name in enumerate(names):
        ref, liv = reference[:, j], live[:, j]
        values = np.unique(ref)
        if len(values) <= bins:
            # one bucket per distinct reference value, plus one for values never seen in it
            ref_counts = [np.sum(ref == v) for v in values] + [0]
            live_counts = [np.sum(liv == v) for v in values]
            live_counts.append(len(liv) - sum(live_counts))
        else:
            edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
            inner = edges[1:-1]
            # side="right": a value equal to an inner edge falls in the bucket to its right
            ref_counts = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1)
            live_counts = np.bincount(np.searchsorted(inner, liv, side="right"), minlength=len(inner) + 1)
        r = np.maximum(np.asarray(ref_counts, dtype=float) / len(ref), 1e-6)
        l = np.maximum(np.asarray(live_counts, dtype=float) / len(liv), 1e-6)
        value = float(np.sum((l - r) * np.log(l / r)))
        psi[name] = round(value, 4)
        if value > threshold:
            drifted.append(name)
    return {"psi": psi, "drifted": drifted}

# Step 13 - shadow_compare
import numpy as np


def shadow_compare(prod_probs, cand_probs, labels, min_labeled=200, min_gain=0.01, threshold=0.5):
    """Agreement, accuracies on labeled requests, and promote / hold / reject."""
    prod_pred = np.asarray(prod_probs, dtype=float) >= threshold
    cand_pred = np.asarray(cand_probs, dtype=float) >= threshold
    labels = np.asarray(labels, dtype=float)

    known = ~np.isnan(labels)
    labeled = int(known.sum())
    agreement = float(np.mean(prod_pred == cand_pred)) if len(labels) else None

    if labeled < min_labeled:
        return {"agreement": agreement, "labeled": labeled,
                "prod_accuracy": None, "cand_accuracy": None, "decision": "hold"}

    truth = labels[known] == 1.0
    prod_acc = float(np.mean(prod_pred[known] == truth))
    cand_acc = float(np.mean(cand_pred[known] == truth))
    promote = cand_acc - prod_acc >= min_gain - 1e-12
    return {"agreement": agreement, "labeled": labeled,
            "prod_accuracy": prod_acc, "cand_accuracy": cand_acc,
            "decision": "promote" if promote else "reject"}

