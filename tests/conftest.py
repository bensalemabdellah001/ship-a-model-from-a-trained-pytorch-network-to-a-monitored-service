"""Shared fixtures."""

import pytest

from ship_model import FEATURES, load_deliveries, train_model


@pytest.fixture(scope="session")
def small_dataset():
    return load_deliveries(n=200, seed=42)


@pytest.fixture(scope="session")
def trained_model(small_dataset):
    X, y = small_dataset
    model, _ = train_model(X[:160], y[:160], seed=0)
    return model, X[160:], y[160:]


@pytest.fixture(scope="session")
def features():
    return FEATURES
