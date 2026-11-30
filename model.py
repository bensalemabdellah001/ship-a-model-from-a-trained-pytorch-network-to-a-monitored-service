"""Backward-compat shim — re-exports everything from the ship_model package."""

from ship_model import *  # noqa: F401, F403
from ship_model import FEATURES  # noqa: F401 (needed for scaffold.py)
