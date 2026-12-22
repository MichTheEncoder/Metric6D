"""Batched differentiable mesh rendering."""

from .nvdiffrast_renderer import (
    BatchMeshRenderer,
    MeshAsset,
    compute_crop_intrinsics,
    load_mesh_asset,
)

__all__ = ["BatchMeshRenderer", "MeshAsset", "compute_crop_intrinsics", "load_mesh_asset"]
