"""Metric6D pose refinement, scoring, geometry, MV-PnP, and zero-training RGB-D."""

from .checkpoint import (
    MODEL_CONFIG_KEYS,
    compute_sha256,
    export_inference_checkpoint,
    load_metric6d,
    verify_sha256,
)
from .geometry import sample_pose_perturbation
from .matching import RefinedObjectResult, reciprocal_edge_match, refine_object_multiview
from .model import (
    CrossAttentionFusionBlock,
    CrossTokenScorer,
    DPTDenseDecoder,
    Metric6D,
    Metric6DRefiner,
    MultiTapDPTDenseDecoder,
    RealImageFeatures,
    UntiedCrossAttentionFusionBlock,
    pack_render_geom,
)
from .mv_pnp import PnPResult, solve_mv_pnp, solve_pnp_single
from .rgbd import (
    RGBDPoseRefiner,
    compute_depth_normals,
    depth_init_translation,
    depth_scale_compatibility,
    estimate_mask_depth_stats,
    is_box_occluded_or_truncated,
    seg_prob_to_full_mask,
)
from .verification import FinalPoseVerifier

__all__ = [
    "CrossAttentionFusionBlock",
    "CrossTokenScorer",
    "DPTDenseDecoder",
    "FinalPoseVerifier",
    "MODEL_CONFIG_KEYS",
    "Metric6D",
    "Metric6DRefiner",
    "MultiTapDPTDenseDecoder",
    "PnPResult",
    "RGBDPoseRefiner",
    "RealImageFeatures",
    "RefinedObjectResult",
    "UntiedCrossAttentionFusionBlock",
    "compute_depth_normals",
    "compute_sha256",
    "depth_init_translation",
    "depth_scale_compatibility",
    "estimate_mask_depth_stats",
    "export_inference_checkpoint",
    "is_box_occluded_or_truncated",
    "load_metric6d",
    "pack_render_geom",
    "reciprocal_edge_match",
    "refine_object_multiview",
    "sample_pose_perturbation",
    "seg_prob_to_full_mask",
    "solve_mv_pnp",
    "solve_pnp_single",
    "verify_sha256",
]
