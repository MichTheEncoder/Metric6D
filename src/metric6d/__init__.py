"""Metric6D: Millimeter-Accurate Zero-Shot 6DoF Object Perception & Real-Time Tracking."""

from .pipeline import Metric6DPipeline, PosePrediction
from .refiner import (
    Metric6D,
    Metric6DRefiner,
    RGBDPoseRefiner,
    export_inference_checkpoint,
    load_metric6d,
)

__version__ = "1.0.0"

__all__ = [
    "Metric6D",
    "Metric6DRefiner",
    "Metric6DPipeline",
    "PosePrediction",
    "RGBDPoseRefiner",
    "export_inference_checkpoint",
    "load_metric6d",
    "__version__",
]
