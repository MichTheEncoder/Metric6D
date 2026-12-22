"""Unit tests for Metric6D network architecture, checkpoint export/load, and CLI presets."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import DINOv3ViTConfig

from metric6d import Metric6D, export_inference_checkpoint, load_metric6d
from metric6d.backbones import DINOv3Backbone
from metric6d.refiner import (
    CrossAttentionFusionBlock,
    FinalPoseVerifier,
    compute_sha256,
    pack_render_geom,
    verify_sha256,
)
from tools.eval_bop import _apply_preset


def _tiny_dinov3_cfg() -> dict:
    return DINOv3ViTConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        patch_size=16,
        num_register_tokens=4,
        image_size=64,
    ).to_dict()


def test_metric6d_forward_pair_and_score_renders_parity():
    torch.manual_seed(0)
    cfg = _tiny_dinov3_cfg()
    model = Metric6D(
        backbone=DINOv3Backbone(cfg),
        num_blocks=2,
        feat_dim=32,
        decoder_width=32,
        scorer_pool="concat",
        scorer_dropout=0.1,
    ).eval()
    real = torch.rand(1, 3, 64, 64)
    renders = torch.rand(3, 3, 64, 64)
    with torch.no_grad():
        cache = model.encode_image(real)
        out = model.forward_pair(cache, renders)
        score_only = model.score_renders(cache, renders)
    assert out["feat_real"].shape == (3, 32, 32, 32)
    assert out["feat_render"].shape == (3, 32, 32, 32)
    assert out["seg_logits"].shape == (3, 1, 32, 32)
    assert out["score_logit"].shape == (3,)
    torch.testing.assert_close(out["score_logit"], score_only, atol=1e-5, rtol=1e-5)


def test_export_and_load_metric6d_inference_checkpoint_bit_exact(tmp_path: Path):
    torch.manual_seed(7)
    bb_cfg = _tiny_dinov3_cfg()
    model = Metric6D(
        backbone=DINOv3Backbone(bb_cfg),
        num_blocks=2,
        feat_dim=32,
        decoder_width=32,
        scorer_pool="concat",
        scorer_dropout=0.1,
    ).eval()

    # Simulate a full training checkpoint containing optimizer state, model_raw, and private keys
    raw_ckpt = tmp_path / "raw_train_step_4000.pt"
    torch.save(
        {
            "step": 4000,
            "config": {
                "stage": 2,
                "backbone": "vitl16",
                "crop_size": 256,
                "num_blocks": 2,
                "feat_dim": 32,
                "decoder_width": 32,
                "use_rgb_stem": False,
                "scorer_pool": "concat",
                "scorer_dropout": 0.1,
                "shards": [{"glob": "private/shard-*.tar"}],
            },
            "backbone_config": bb_cfg,
            "model": model.state_dict(),
            "model_raw": model.state_dict(),
            "optimizer": {"state": {}, "param_groups": []},
        },
        raw_ckpt,
    )

    dst_ckpt = tmp_path / "Metric6D.pt"
    info = export_inference_checkpoint(raw_ckpt, dst_ckpt, model_name="Metric6D")
    assert dst_ckpt.is_file()
    assert (tmp_path / "Metric6D.pt.sha256").is_file()
    assert dst_ckpt.stat().st_size < raw_ckpt.stat().st_size
    assert verify_sha256(dst_ckpt, tmp_path / "Metric6D.pt.sha256") == info["sha256"]
    assert compute_sha256(dst_ckpt) == info["sha256"]

    # Exported checkpoint must strip optimizer, model_raw, and training shard globs
    exported_payload = torch.load(dst_ckpt, map_location="cpu", weights_only=True)
    assert set(exported_payload.keys()) == {"format", "model_name", "step", "config", "backbone_config", "model"}
    assert "shards" not in exported_payload["config"]
    assert exported_payload["model_name"] == "Metric6D"

    # Load purely from Metric6D.pt with zero pretrained DINOv3 directory required
    loaded, cfg, step = load_metric6d(dst_ckpt, device="cpu", sha256=tmp_path / "Metric6D.pt.sha256")
    assert step == 4000
    assert cfg["model_name"] == "Metric6D"
    real = torch.rand(1, 3, 64, 64)
    rend = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        o_ref = model.forward_pair(real, rend)
        o_new = loaded.forward_pair(real, rend)
    for k in ("feat_real", "feat_render", "seg_logits", "score_logit"):
        assert torch.equal(o_ref[k], o_new[k]), f"Mismatch in {k}"

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_metric6d(dst_ckpt, device="cpu", sha256="0" * 64)


def test_bop_presets_parse_cleanly_and_cli_overrides_win():
    import argparse

    repo = Path(__file__).resolve().parents[1]
    presets = [
        ("configs/bop_classic_rgb.yaml", "lmo", "everyday_expanded", 55, 0.5, False, 100),
        ("configs/bop_classic_rgb.yaml", "tless", "tless", 55, 0.5, False, 100),
        ("configs/bop_classic_rgb.yaml", "itodd", "industrial", 55, 0.5, False, 100),
        ("configs/bop_industrial_rgb.yaml", "ipd", "industrial", 120, 0.67, False, 100),
        ("configs/bop_industrial_rgb.yaml", "xyzibd", "industrial", 120, 0.67, False, 200),
        ("configs/bop_industrial_rgb.yaml", "itoddmv", "industrial", 120, 0.67, False, 100),
        ("configs/bop_classic_rgbd.yaml", "ycbv", "unified", None, 0.67, True, 100),
    ]
    from tools import eval_bop

    for preset_rel, ds, exp_pm, exp_mp, exp_pr, exp_depth, exp_cap in presets:
        # Build the exact CLI parser from eval_bop.main logic by inspecting _apply_preset
        p = argparse.ArgumentParser()
        p.add_argument("--preset", type=Path, default=None)
        p.add_argument("--dataset", required=True)
        p.add_argument("--views", default="auto")
        p.add_argument("--sam3-frontend", action="store_true")
        p.add_argument("--use-depth", action="store_true")
        p.add_argument("--sam3-prompt-mode", default=None)
        p.add_argument("--sam3-max-props", type=int, default=None)
        p.add_argument("--sam3-prop-thresh", type=float, default=None)
        p.add_argument("--sam3-prop-nms-iou", type=float, default=0.70)
        p.add_argument("--sam3-cls-spatial-weight", type=float, default=0.20)
        p.add_argument("--sam3-rot-spatial-weight", type=float, default=0.35)
        p.add_argument("--sam3-top2-tie-ratio", type=float, default=None)
        p.add_argument("--sam3-max-cads-per-prop", type=int, default=None)
        p.add_argument("--sam3-same-class-nms", default=None)
        p.add_argument("--sam3-polish-size", type=int, default=None)
        p.add_argument("--sam3-dice-score", action=argparse.BooleanOptionalAction, default=None)
        p.add_argument("--objgen-ray-dist-ratio", type=float, default=None)
        p.add_argument("--objgen-nms-3d-ratio", type=float, default=None)
        p.add_argument("--min-views", type=int, default=3)
        p.add_argument("--num-templates", type=int, default=600)
        p.add_argument("--top-k", type=int, default=None)
        p.add_argument("--num-refine-iters", type=int, default=3)
        p.add_argument("--prune-ratio", type=float, default=0.5)
        p.add_argument("--fallback-two-view-cap", type=int, default=0)
        p.add_argument("--fallback-top-k", type=int, default=0)
        p.add_argument("--ransac-thresh-crop-px", type=float, default=None)
        p.add_argument("--fast-refine", action="store_true")
        p.add_argument("--post-pnp-rescore", action="store_true")
        p.add_argument("--check-180-flips", action="store_true")
        p.add_argument("--inject-flips", action="store_true")
        p.add_argument("--early-stop-logit", type=float, default=None)
        p.add_argument("--max-poses-per-image", type=int, default=None)
        ns = _apply_preset(p, ["--preset", str(repo / preset_rel), "--dataset", ds])
        assert ns.sam3_prompt_mode == exp_pm
        assert ns.sam3_max_props == exp_mp
        assert ns.prune_ratio == exp_pr
        assert ns.use_depth == exp_depth
        assert ns.max_poses_per_image == exp_cap

        # Explicit CLI override beats preset
        ns_ov = _apply_preset(p, ["--preset", str(repo / preset_rel), "--dataset", ds, "--top-k", "6"])
        assert ns_ov.top_k == 6
    assert callable(eval_bop.evaluate)
    assert CrossAttentionFusionBlock is not None and FinalPoseVerifier is not None and pack_render_geom is not None


def test_preset_with_non_sam3_modes_and_installable_cli(monkeypatch):
    from metric6d import cli
    from metric6d.apps import eval_bop as app_eval

    repo = Path(__file__).resolve().parents[1]
    captured = {}

    def _fake_eval(args):
        captured["args"] = args
        return {}

    monkeypatch.setattr(app_eval, "evaluate", _fake_eval)

    # --perturbed-gt with Classic RGB preset must disable sam3_frontend cleanly
    cli.eval_bop_main([
        "--preset", str(repo / "configs/bop_classic_rgb.yaml"),
        "--dataset", "lmo", "--run-name", "gt_test", "--perturbed-gt",
    ])
    assert captured["args"].perturbed_gt is True
    assert captured["args"].sam3_frontend is False

    # --external-detections with Industrial preset (which sets sam3_polish_size/dice_score) must also work
    cli.eval_bop_main([
        "--preset", str(repo / "configs/bop_industrial_rgb.yaml"),
        "--dataset", "ipd", "--run-name", "ext_test", "--external-detections", "dets.json",
    ])
    assert captured["args"].external_detections == Path("dets.json")
    assert captured["args"].sam3_frontend is False
    assert captured["args"].sam3_polish_size is None
    assert captured["args"].sam3_dice_score is None

    # Explicit SAM3 postprocessing flag with --perturbed-gt must still be rejected
    with pytest.raises(SystemExit):
        cli.eval_bop_main([
            "--dataset", "lmo", "--run-name", "bad_test",
            "--perturbed-gt", "--sam3-polish-size", "320",
        ])
