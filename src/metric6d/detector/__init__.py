"""Zero-shot SAM 3 + DINOv3 CAD proposal, retrieval, and 3D NMS frontend."""

from .sam3_frontend import (
    DINOv3SpatialCADMatcher,
    EVERYDAY_EXPANDED_PROMPTS,
    EVERYDAY_PROMPTS,
    INDUSTRIAL_FAST_PROMPTS,
    INDUSTRIAL_PROMPTS,
    SAM3DINOv3Frontend,
    TLESS_PROMPTS,
    UNIFIED_PROMPTS,
    deduplicate_proposals,
    encode_spatial_and_global,
    is_dark_or_gray_image,
    is_sparse_bg_mask,
    nms_3d_cross_object,
    resolve_sam3_prompts,
    resolve_sam3_weights,
)
from .templates import render_object_views

__all__ = [
    "DINOv3SpatialCADMatcher",
    "EVERYDAY_EXPANDED_PROMPTS",
    "EVERYDAY_PROMPTS",
    "INDUSTRIAL_FAST_PROMPTS",
    "INDUSTRIAL_PROMPTS",
    "SAM3DINOv3Frontend",
    "TLESS_PROMPTS",
    "UNIFIED_PROMPTS",
    "deduplicate_proposals",
    "encode_spatial_and_global",
    "is_dark_or_gray_image",
    "is_sparse_bg_mask",
    "nms_3d_cross_object",
    "render_object_views",
    "resolve_sam3_prompts",
    "resolve_sam3_weights",
]
