"""Neural network definition, training, and inference."""

import numpy as np
import torch
from torch import nn

from .data import make_loader
from .seeding import set_seed


class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std buffers and returns 2 logits."""

    def __init__(self, mean, std, hidden=32):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        std = torch.as_tensor(std, dtype=torch.float32).clone()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        n_features = mean.shape[0]
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.layers((x - self.mean) / self.std)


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
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
        epoch_losses.append(total / count)
    model.eval()
    return model, epoch_losses


def predict_proba(model, X):
    """Probability of class 1 for each row, as a NumPy array, in eval mode without gradients."""
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(X, dtype=np.float32))
        probs = torch.softmax(model(x), dim=1)[:, 1]
    return probs.numpy()
