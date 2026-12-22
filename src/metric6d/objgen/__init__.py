"""Initial pose hypotheses for single and calibrated multi-view detections."""

from .object_generation import (
    Detections,
    Instance,
    augment_rotations_for_screening,
    compute_ray_rotation_correction,
    geodesic_angle_deg,
    inject_principal_flips,
    multi_view_generate,
    rotation_nms_topk,
    sample_icosahedron_views,
    sample_so3_templates,
    single_view_generate,
)

__all__ = [
    "Detections",
    "Instance",
    "augment_rotations_for_screening",
    "compute_ray_rotation_correction",
    "geodesic_angle_deg",
    "inject_principal_flips",
    "multi_view_generate",
    "rotation_nms_topk",
    "sample_icosahedron_views",
    "sample_so3_templates",
    "single_view_generate",
]
