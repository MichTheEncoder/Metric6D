"""Integer OpenCV pixel centers, crop consistency and real CUDA rasterization."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from metric6d.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset
from metric6d.renderer.nvdiffrast_renderer import _clip_coordinates, _edges


def test_square_crop():
    K = np.array([[900.0, 0, 283], [0, 860, 256], [0, 0, 1]])
    box = np.array([80.0, 50, 180, 100])
    cropped, xyxy = compute_crop_intrinsics(K, box, 280)
    np.testing.assert_allclose(xyxy, [60, 5, 200, 145])
    np.testing.assert_allclose(cropped, [[1800, 0, 446], [0, 1720, 502], [0, 0, 1]])
    batch, _ = compute_crop_intrinsics(torch.tensor(K), torch.tensor(np.stack([box, box])), 280)
    np.testing.assert_allclose(batch.numpy(), np.stack([cropped] * 2))


def test_clip_pixel_centers_cpu():
    K = torch.tensor([[[248.0, 0.0, 103.3], [0.0, 271.0, 73.8], [0.0, 0.0, 1.0]]])
    cam = torch.tensor([[[-1.0, 0.2, 4.0], [0.2, -0.7, 5.0], [1.0, 1.0, 7.0]]])
    h, w = 160, 224
    clip = _clip_coordinates(cam, K, h, w)
    x, y, z = (clip[..., :3] / clip[..., 3:]).unbind(-1)
    assert (z.abs() < 1).all()
    pixels = torch.stack(((1 + x) * w / 2, (1 - y) * h / 2), -1) - 0.5
    projected = cam @ K.transpose(1, 2)
    torch.testing.assert_close(pixels, projected[..., :2] / projected[..., 2:])


def test_depth_and_normal_discontinuities():
    depth = torch.ones(1, 1, 16, 24)
    depth[:, :, :, 7:] += 0.5
    normals = torch.zeros(1, 3, 16, 24)
    normals[:, 0, :, :17], normals[:, 1, :, 17:] = 1.0, 1.0
    edge = _edges(depth.bool(), depth, normals)
    assert edge[0, 0, 8, [0, 7, 17]].all()
    assert not edge[0, 0, 8, [4, 12, 20]].any()


def test_mesh_buffers():
    trimesh = pytest.importorskip("trimesh")
    mesh = load_mesh_asset(trimesh.creation.box(extents=(2, 3, 6)), "cpu")
    assert mesh.diameter == pytest.approx(7)
    assert mesh.faces.dtype == torch.int32 and mesh.faces.is_contiguous()
    assert mesh.vertex_normals.shape == mesh.vertex_colors.shape == mesh.vertices.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
def test_pinhole_rasterization():
    pytest.importorskip("nvdiffrast.torch")
    trimesh = pytest.importorskip("trimesh")
    mesh = load_mesh_asset(trimesh.creation.box(extents=(130, 115, 100)), "cuda")
    R = torch.tensor(
        [[[1.0, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]], [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]],
        device="cuda",
    )
    t = torch.tensor([[30.0, -15, 540], [-25.0, 18, 690]], device="cuda")
    K = torch.tensor(
        [
            [[460.0, 0, 161.2], [0, 418, 118.4], [0, 0, 1]],
            [[593.0, 0, 145.1], [0, 532, 123.7], [0, 0, 1]],
        ],
        device="cuda",
    )
    output = BatchMeshRenderer().render_batch(mesh, R, t, K, (240, 320))
    for name in ("rgb", "normal_cam", "xyz_obj", "mask", "depth", "edge_mask"):
        channels = 3 if name in ("rgb", "normal_cam", "xyz_obj") else 1
        assert output[name].shape == (2, channels, 240, 320)
    for i in range(2):
        mask = output["mask"][i, 0]
        edges = output["edge_mask"][i, 0]
        assert 0 < edges.sum() < mask.sum() and not (edges & ~mask).any()
        y, x = mask.nonzero(as_tuple=True)
        X = output["xyz_obj"][i, :, y, x].T
        cam = X @ R[i].T + t[i]
        torch.testing.assert_close(cam[:, 2], output["depth"][i, 0, y, x])
        p = cam @ K[i].T
        uv = p[:, :2] / p[:, 2:]
        error = torch.linalg.norm(uv - torch.stack((x, y), 1), dim=1)
        assert error.max().item() < 0.5


def test_uv_texture_rendering_cpu_and_cuda():
    from PIL import Image
    trimesh = pytest.importorskip("trimesh")

    # Checkerboard with distinct quadrants: top-left red, top-right green,
    # bottom-left blue, bottom-right yellow.
    img_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    img_arr[:32, :32] = [255, 0, 0]
    img_arr[:32, 32:] = [0, 255, 0]
    img_arr[32:, :32] = [0, 0, 255]
    img_arr[32:, 32:] = [255, 255, 0]
    # Single quad facing camera at z=0 in object space, spanning [-24, 24] -> projected [8, 56].
    verts = np.array([[-24, -24, 0], [24, -24, 0], [24, 24, 0], [-24, 24, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    # OBJ/OpenGL UV: (0,0) bottom-left, (1,1) top-right.
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(img_arr))

    # OpenCV camera looks along +z, y points down -> flip y so vertex y=+50 is top of image.
    R = torch.tensor([[[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]] * 2)
    t = torch.tensor([[0.0, 0.0, 200.0], [0.0, 0.0, 200.0]])
    K = torch.tensor([[[200.0, 0, 32.0], [0, 200.0, 32.0], [0, 0, 1.0]]] * 2)

    asset_cpu = load_mesh_asset(mesh, "cpu")
    assert asset_cpu.uvs is not None and asset_cpu.texture is not None
    out_cpu = BatchMeshRenderer("cpu").render_batch(asset_cpu, R, t, K, (64, 64))
    rgb_cpu = out_cpu["rgb"][0]
    # Top-left quadrant (row 16, col 16) should be red; bottom-left (row 48, col 16) blue.
    assert rgb_cpu[0, 16, 16] > 0.7 and rgb_cpu[2, 16, 16] < 0.1
    assert rgb_cpu[2, 48, 16] > 0.7 and rgb_cpu[0, 48, 16] < 0.1
    assert rgb_cpu[:, 0, 0].sum().item() == 0.0

    if torch.cuda.is_available():
        pytest.importorskip("nvdiffrast.torch")
        asset_gpu = load_mesh_asset(mesh, "cuda")
        out_gpu = BatchMeshRenderer("cuda").render_batch(
            asset_gpu, R.cuda(), t.cuda(), K.cuda(), (64, 64)
        )
        rgb_gpu = out_gpu["rgb"][1].cpu()
        assert rgb_gpu[0, 16, 16] > 0.7 and rgb_gpu[2, 16, 16] < 0.1
        assert rgb_gpu[1, 16, 48] > 0.7 and rgb_gpu[0, 16, 48] < 0.1
        assert rgb_gpu[2, 48, 16] > 0.7 and rgb_gpu[0, 48, 16] < 0.1
        assert rgb_gpu[0, 48, 48] > 0.7 and rgb_gpu[1, 48, 48] > 0.7
        assert rgb_gpu[:, 0, 0].sum().item() == 0.0
