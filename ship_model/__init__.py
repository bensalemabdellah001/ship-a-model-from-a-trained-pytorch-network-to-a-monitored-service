"""ship_model — delivery-delay prediction package."""

from .data import FEATURES, load_deliveries, make_loader
from .model import DeliveryNet, predict_proba, train_model
from .monitoring import drift_report, shadow_compare
from .packaging import export_model, load_artifact, save_artifact
from .quantization import quantize_weights
from .seeding import set_seed
from .serving import batch_predict, validate_request

__all__ = [
    "FEATURES",
    "load_deliveries",
    "make_loader",
    "set_seed",
    "DeliveryNet",
    "train_model",
    "predict_proba",
    "validate_request",
    "batch_predict",
    "save_artifact",
    "load_artifact",
    "export_model",
    "quantize_weights",
    "drift_report",
    "shadow_compare",
]
