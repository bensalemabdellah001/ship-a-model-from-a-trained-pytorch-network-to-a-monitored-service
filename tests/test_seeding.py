"""Tests for set_seed and make_loader reproducibility."""

import random

import numpy as np
import torch

from ship_model import load_deliveries, make_loader, set_seed, train_model


def _disturb_rng():
    """Mess up all three global RNGs so we can verify they get reset."""
    random.random()
    np.random.rand(100)
    torch.rand(100)


class TestSetSeed:
    def test_same_seed_same_torch_random(self):
        set_seed(7)
        a = torch.rand(10)
        set_seed(7)
        b = torch.rand(10)
        assert torch.equal(a, b)

    def test_same_seed_same_numpy_random(self):
        set_seed(7)
        a = np.random.rand(10)
        set_seed(7)
        b = np.random.rand(10)
        np.testing.assert_array_equal(a, b)

    def test_same_seed_same_python_random(self):
        set_seed(7)
        a = [random.random() for _ in range(10)]
        set_seed(7)
        b = [random.random() for _ in range(10)]
        assert a == b

    def test_different_seeds_differ(self):
        set_seed(1)
        a = torch.rand(10)
        set_seed(2)
        b = torch.rand(10)
        assert not torch.equal(a, b)


class TestTrainReproducibility:
    def test_same_seed_identical_weights(self):
        X, y = load_deliveries(n=200, seed=5)
        model_a, _ = train_model(X, y, seed=0)
        _disturb_rng()
        model_b, _ = train_model(X, y, seed=0)
        for a, b in zip(model_a.state_dict().values(), model_b.state_dict().values()):
            assert torch.equal(a, b), "weights differ after RNG disturbance"

    def test_different_seeds_different_weights(self):
        X, y = load_deliveries(n=200, seed=5)
        model_a, _ = train_model(X, y, seed=0)
        model_b, _ = train_model(X, y, seed=99)
        any_differ = any(
            not torch.equal(a, b)
            for a, b in zip(model_a.state_dict().values(), model_b.state_dict().values())
        )
        assert any_differ


class TestMakeLoader:
    def test_same_seed_same_batch_order(self):
        X, y = load_deliveries(n=128, seed=3)
        loader_a = make_loader(X, y, batch_size=32, seed=0)
        loader_b = make_loader(X, y, batch_size=32, seed=0)
        for (xa, ya), (xb, yb) in zip(loader_a, loader_b):
            assert torch.equal(xa, xb)
            assert torch.equal(ya, yb)

    def test_same_seed_after_rng_disturbance(self):
        X, y = load_deliveries(n=128, seed=3)
        loader_a = make_loader(X, y, batch_size=32, seed=42)
        _disturb_rng()
        loader_b = make_loader(X, y, batch_size=32, seed=42)
        for (xa, _), (xb, _) in zip(loader_a, loader_b):
            assert torch.equal(xa, xb)

    def test_different_seeds_different_order(self):
        X, y = load_deliveries(n=128, seed=3)
        loader_a = make_loader(X, y, batch_size=128, seed=0)
        loader_b = make_loader(X, y, batch_size=128, seed=1)
        xa = next(iter(loader_a))[0]
        xb = next(iter(loader_b))[0]
        assert not torch.equal(xa, xb)

    def test_no_shuffle_preserves_order(self):
        X, y = load_deliveries(n=64, seed=3)
        loader = make_loader(X, y, batch_size=64, shuffle=False)
        xb, yb = next(iter(loader))
        np.testing.assert_array_equal(xb.numpy(), X)
        np.testing.assert_array_equal(yb.numpy(), y)

    def test_covers_all_rows(self):
        X, y = load_deliveries(n=100, seed=3)
        loader = make_loader(X, y, batch_size=32)
        total = sum(len(xb) for xb, _ in loader)
        assert total == 100

    def test_dtypes(self):
        X, y = load_deliveries(n=32, seed=3)
        loader = make_loader(X, y, batch_size=32)
        xb, yb = next(iter(loader))
        assert xb.dtype == torch.float32
        assert yb.dtype == torch.int64
