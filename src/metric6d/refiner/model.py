"""Per-view DINOv3 render comparison with reusable real-image features."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, isqrt
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from metric6d.backbones import DINOv3Backbone


@dataclass
class RealImageFeatures:
    """Unfused features. Retain the graph for joint training over hypotheses."""

    registers: Tensor
    patches: Tensor
    scales: list[Tensor]
    grid: tuple[int, int]
    stem_skips: tuple[Tensor, Tensor] | None = None

    def slice(self, idx: int) -> RealImageFeatures:
        return RealImageFeatures(
            self.registers[idx : idx + 1],
            self.patches[idx : idx + 1],
            [s[idx : idx + 1] for s in self.scales],
            self.grid,
            None if self.stem_skips is None else (
                self.stem_skips[0][idx : idx + 1],
                self.stem_skips[1][idx : idx + 1],
            ),
        )

    def select(self, indices: slice | Tensor) -> RealImageFeatures:
        return RealImageFeatures(
            self.registers[indices],
            self.patches[indices],
            [s[indices] for s in self.scales],
            self.grid,
            None if self.stem_skips is None else (
                self.stem_skips[0][indices],
                self.stem_skips[1][indices],
            ),
        )

    def repeat_interleave(self, repeats: int) -> RealImageFeatures:
        if repeats == 1:
            return self
        return RealImageFeatures(
            self.registers.repeat_interleave(repeats, dim=0),
            self.patches.repeat_interleave(repeats, dim=0),
            [s.repeat_interleave(repeats, dim=0) for s in self.scales],
            self.grid,
            None if self.stem_skips is None else (
                self.stem_skips[0].repeat_interleave(repeats, dim=0),
                self.stem_skips[1].repeat_interleave(repeats, dim=0),
            ),
        )

    @staticmethod
    def concat(items: list[RealImageFeatures]) -> RealImageFeatures:
        if len(items) == 1:
            return items[0]
        skips = None
        if items[0].stem_skips is not None:
            skips = (
                torch.cat([x.stem_skips[0] for x in items], dim=0),
                torch.cat([x.stem_skips[1] for x in items], dim=0),
            )
        return RealImageFeatures(
            torch.cat([x.registers for x in items], dim=0),
            torch.cat([x.patches for x in items], dim=0),
            [torch.cat([x.scales[i] for x in items], dim=0) for i in range(len(items[0].scales))],
            items[0].grid,
            skips,
        )


_ROPE_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def _rope(x: Tensor, grid: tuple[int, int]) -> Tensor:
    """Apply axial 2D RoPE to patch suffixes only, leaving registers untouched."""
    h, w = grid
    prefix, patches = x.split([x.size(2) - h * w, h * w], dim=2)
    quarter = x.size(-1) // 4
    key = (h, w, quarter, x.device, x.dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            freq = 100 ** (-torch.arange(quarter, device=x.device).float() / quarter)
            index = torch.arange(h * w, device=x.device)
            angles = torch.cat(((index // w)[:, None] * freq, (index % w)[:, None] * freq), -1)
            cached = (angles.cos().to(device=x.device, dtype=x.dtype),
                      angles.sin().to(device=x.device, dtype=x.dtype))
        if len(_ROPE_CACHE) < 64:
            _ROPE_CACHE[key] = cached
    cos, sin = cached
    a, b = patches.chunk(2, -1)
    return torch.cat((prefix, torch.cat((a * cos - b * sin, b * cos + a * sin), -1)), 2)


class _Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        if dim % (4 * num_heads):
            raise ValueError("2D RoPE requires head dimension divisible by four")
        self.heads = num_heads
        self.query = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context, grid):
        def heads(tokens):
            return tokens.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = heads(self.query(x))
        k, v = self.kv(context).chunk(2, -1)
        out = F.scaled_dot_product_attention(_rope(q, grid), _rope(heads(k), grid), heads(v))
        return self.proj(out.transpose(1, 2).flatten(2))


class CrossAttentionFusionBlock(nn.Module):
    """Weight-tied pre-LN streams with synchronous cross-attention updates."""

    def __init__(self, dim: int, num_heads: int, bidirectional: bool = True):
        super().__init__()
        self.bidirectional = bidirectional
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = _Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = _Attention(dim, num_heads)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim),
                                 nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, real, render, grid=None):
        if grid is None:
            side = isqrt(render.size(1))
            grid = (side, side)
        if render.size(1) != grid[0] * grid[1] or real.size(1) != render.size(1) + 4:
            raise ValueError("Expected four real registers followed by aligned patch grids")
        r, z = self.norm1(real), self.norm1(render)
        real = real + self.self_attn(r, r, grid)
        render = render + self.self_attn(z, z, grid)
        r, z = self.norm2(real), self.norm2(render)
        real = real + self.cross_attn(r, z, grid)
        if self.bidirectional:
            render = render + self.cross_attn(z, r[:, 4:], grid)
        return real + self.ffn(real), render + self.ffn(render)


class _SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = (max(64, int(dim * 8 / 3 // 64 * 64)) if dim >= 64
                  else max(dim, int(dim * 8 / 3)))
        self.gate_up = nn.Linear(dim, 2 * hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class UntiedCrossAttentionFusionBlock(nn.Module):
    """Two independent streams with synchronous updates and four registers each."""

    def __init__(self, dim, num_heads, bidirectional=True, layer_scale_init=0.1, drop_path=0.0):
        super().__init__()
        if not 0 <= drop_path < 1:
            raise ValueError("drop_path must be in [0, 1)")
        self.bidirectional = bidirectional
        self.drop_path = drop_path

        def scale():
            return nn.Parameter(torch.full((dim,), float(layer_scale_init)))

        self.r_norm1, self.z_norm1 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.r_self_attn, self.z_self_attn = _Attention(dim, num_heads), _Attention(dim, num_heads)
        self.r_scale1, self.z_scale1 = scale(), scale()
        self.r_norm2, self.z_norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.r_cross_attn, self.z_cross_attn = _Attention(dim, num_heads), _Attention(dim, num_heads)
        self.r_scale2, self.z_scale2 = scale(), scale()
        self.r_norm3, self.z_norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.r_ffn, self.z_ffn = _SwiGLU(dim), _SwiGLU(dim)
        self.r_scale3, self.z_scale3 = scale(), scale()

    def _residual(self, x, update, scale):
        update = update * scale
        if self.training and self.drop_path > 0:
            keep = 1 - self.drop_path
            mask = update.new_empty((len(x), 1, 1)).bernoulli_(keep)
            update = update * (mask / keep)
        return x + update

    def forward(self, real, render, grid=None):
        if grid is None:
            side = isqrt(render.size(1) - 4)
            grid = (side, side)
        if real.shape != render.shape or real.size(1) != 4 + grid[0] * grid[1]:
            raise ValueError("Expected four registers and aligned patches in both streams")
        r, z = self.r_norm1(real), self.z_norm1(render)
        real = self._residual(real, self.r_self_attn(r, r, grid), self.r_scale1)
        render = self._residual(render, self.z_self_attn(z, z, grid), self.z_scale1)
        r, z = self.r_norm2(real), self.z_norm2(render)
        real = self._residual(real, self.r_cross_attn(r, z, grid), self.r_scale2)
        if self.bidirectional:
            render = self._residual(render, self.z_cross_attn(z, r, grid), self.z_scale2)
        real = self._residual(real, self.r_ffn(self.r_norm3(real)), self.r_scale3)
        render = self._residual(render, self.z_ffn(self.z_norm3(render)), self.z_scale3)
        return real, render


def _fusion_tap_indices(num_blocks: int) -> tuple[int, int, int, int]:
    if num_blocks < 1:
        raise ValueError("Multi-tap decoding requires at least one fusion block")
    if num_blocks == 6:
        return (1, 2, 3, 5)
    if num_blocks == 8:
        return (1, 3, 5, 7)
    if num_blocks < 4:
        return tuple(i * num_blocks // 4 for i in range(4))
    return tuple(round((num_blocks - 1) * i / 3) for i in range(4))


class _RefineBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(
            nn.GELU(), nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GELU(), nn.Conv2d(width, width, 1),
        )

    def forward(self, skip, coarse):
        if coarse is not None:
            skip = skip + F.interpolate(coarse, skip.shape[-2:], mode="bilinear", align_corners=False)
        return skip + self.residual(skip)


class _HighResRGBStem(nn.Module):
    """Lightweight /2 and /4 RGB gradient encoder to anchor sub-pixel boundaries."""

    def __init__(self, width: int = 128):
        super().__init__()
        half = max(32, width // 2)
        groups_h = 8 if half % 8 == 0 else 4
        groups_w = 8 if width % 8 == 0 else 4
        self.stage_s2 = nn.Sequential(
            nn.Conv2d(3, half, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups_h, half),
            nn.GELU(),
            nn.Conv2d(half, half, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(groups_h, half),
            nn.GELU(),
        )
        self.stage_s4 = nn.Sequential(
            nn.Conv2d(half, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups_w, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(groups_w, width),
            nn.GELU(),
        )

    def forward(self, norm_rgb: Tensor) -> tuple[Tensor, Tensor]:
        s2 = self.stage_s2(norm_rgb)
        s4 = self.stage_s4(s2)
        return s2, s4


class DPTDenseDecoder(nn.Module):
    """Reassemble four /16 taps at /4, /8, /16 and /32, then decode to /2."""

    def __init__(self, dim: int, feat_dim: int = 128, width: int = 128, use_rgb_stem: bool = False):
        super().__init__()
        self.use_rgb_stem = bool(use_rgb_stem)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width)) for _ in range(4)
        )
        self.fused = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.reassemble = nn.ModuleList([
            nn.ConvTranspose2d(width, width, 4, stride=4),
            nn.ConvTranspose2d(width, width, 2, stride=2),
            nn.Identity(), nn.Conv2d(width, width, 3, stride=2, padding=1),
        ])
        self.blocks = nn.ModuleList(_RefineBlock(width) for _ in range(4))
        self.upsample = nn.Sequential(nn.Conv2d(width, width * 4, 1), nn.PixelShuffle(2), nn.GELU())
        if self.use_rgb_stem:
            half = max(32, width // 2)
            self.stem_proj_s4 = nn.Conv2d(width, width, 1)
            self.stem_proj_s2 = nn.Conv2d(half, width, 1)
            self.stem_refine_s2 = _RefineBlock(width)
        self.descriptor = nn.Conv2d(width, feat_dim, 1)
        self.segmentation = nn.Conv2d(width, 1, 1)

    def forward(self, scales, fused, grid, with_seg=True, stem_skips=None):
        def spatial(tokens):
            return tokens.transpose(1, 2).unflatten(-1, grid)

        if len(scales) != 4:
            raise ValueError("DPT requires four backbone taps")
        x = None
        for i in reversed(range(4)):
            skip = self.reassemble[i](spatial(self.projections[i](scales[i])))
            if i == 2:
                skip = skip + spatial(self.fused(fused))
            if i == 0 and self.use_rgb_stem and stem_skips is not None:
                skip = skip + self.stem_proj_s4(stem_skips[1])
            x = self.blocks[i](skip, x)
        x = self.upsample(x)
        if self.use_rgb_stem and stem_skips is not None:
            x = self.stem_refine_s2(x + self.stem_proj_s2(stem_skips[0]), None)
        return F.normalize(self.descriptor(x), dim=1), self.segmentation(x) if with_seg else None


class _ResConvBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Keep multiple channels per group even for a singleton /32 feature map.
        groups = gcd(16, width)
        if groups == width and width > 1:
            groups //= 2
        self.residual = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(groups, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(groups, width),
        )

    def forward(self, x):
        return F.gelu(x + self.residual(x))


class MultiTapDPTDenseDecoder(nn.Module):
    """Fuse paired backbone and cross-attention taps at every pyramid level."""

    def __init__(self, dim, feat_dim=256, width=256, use_rgb_stem=True):
        super().__init__()
        self.use_rgb_stem = use_rgb_stem

        def projections():
            return nn.ModuleList(
                nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width)) for _ in range(4)
            )

        self.bb_projections = projections()
        self.fused_projections = projections()
        self.reassemble = nn.ModuleList([
            nn.ConvTranspose2d(width, width, 4, stride=4),
            nn.ConvTranspose2d(width, width, 2, stride=2),
            nn.Identity(), nn.Conv2d(width, width, 3, stride=2, padding=1),
        ])
        self.blocks = nn.ModuleList(_ResConvBlock(width) for _ in range(4))
        self.upsample = nn.Sequential(nn.Conv2d(width, width * 4, 1), nn.PixelShuffle(2), nn.GELU())
        if use_rgb_stem:
            self.stem_proj_s4 = nn.Conv2d(width, width, 1)
            self.stem_proj_s2 = nn.Conv2d(max(32, width // 2), width, 1)
        self.desc_refine = _ResConvBlock(width)
        self.descriptor = nn.Conv2d(width, feat_dim, 1)
        self.seg_refine = _ResConvBlock(width)
        self.segmentation = nn.Conv2d(width, 1, 1)

    def forward(self, scales, fused_taps, grid, with_seg=True, stem_skips=None, geom_skips=None):
        if len(scales) != 4 or len(fused_taps) != 4:
            raise ValueError("Expected four backbone and four fusion taps")
        use_stem = self.use_rgb_stem and stem_skips is not None
        x = None
        for i in reversed(range(4)):
            tokens = self.bb_projections[i](scales[i]) + self.fused_projections[i](fused_taps[i])
            skip = self.reassemble[i](tokens.transpose(1, 2).unflatten(-1, grid))
            if i == 0 and use_stem:
                skip = skip + self.stem_proj_s4(stem_skips[1])
            if i == 0 and geom_skips is not None:
                skip = skip + geom_skips[1]
            if x is not None:
                skip = skip + F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.blocks[i](skip)
        x = self.upsample(x)
        if use_stem:
            x = x + self.stem_proj_s2(stem_skips[0])
        if geom_skips is not None:
            x = x + geom_skips[0]
        desc = F.normalize(self.descriptor(self.desc_refine(x)), dim=1)
        seg = self.segmentation(self.seg_refine(x)) if with_seg else None
        return desc, seg


def pack_render_geom(buffers: dict[str, Tensor]) -> Tensor:
    return torch.cat((buffers["normal_cam"].float(), buffers["mask"].float(),
                      buffers["edge_mask"].float()), dim=1)


def _render_geom_kwargs(refiner, buffers) -> dict[str, Tensor]:
    if getattr(refiner, "use_render_geom", False) and "normal_cam" in buffers:
        return {"render_geom": pack_render_geom(buffers)}
    return {}


class _RenderGeomAdapter(nn.Module):
    """Zero-initialized projections preserve the RGB-only representation at startup."""

    def __init__(self, dim, decoder_width, use_rgb_stem=True, multiscale=None):
        super().__init__()
        self.use_rgb_stem = bool(use_rgb_stem)
        self.multiscale = bool(use_rgb_stem if multiscale is None else multiscale)

        def zero_conv(in_channels, out_channels, kernel):
            conv = nn.Conv2d(in_channels, out_channels, kernel, stride=kernel)
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
            return conv

        self.patch = zero_conv(5, dim, 16)
        if self.multiscale:
            s2_out = max(32, decoder_width // 2) if self.use_rgb_stem else decoder_width
            self.s2 = nn.Sequential(nn.Conv2d(5, 32, 3, stride=2, padding=1), nn.GELU())
            self.s4 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU())
            self.proj_s2 = zero_conv(32, s2_out, 1)
            self.proj_s4 = zero_conv(64, decoder_width, 1)

    def encode_patch(self, render_geom):
        return self.patch(render_geom).flatten(2).transpose(1, 2)

    def encode_stem(self, render_geom):
        s2 = self.s2(render_geom)
        return self.proj_s2(s2), self.proj_s4(self.s4(s2))


class CrossTokenScorer(nn.Module):
    """Pool both patch grids with shared verification queries before dense decoding."""

    def __init__(self, dim, has_render_regs=True, dropout=0.15):
        super().__init__()
        self.heads = max(1, dim // 64)
        if dim % self.heads:
            self.heads = 1
        self.pool_q = nn.Parameter(torch.randn(1, 2, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, 2 * dim)
        hidden = max(32, dim // 4)
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        size = (16 if has_render_regs else 12) * hidden
        self.mlp = nn.Sequential(
            nn.LayerNorm(size), nn.Dropout(dropout), nn.Linear(size, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim // 2, 1),
        )

    def _pool(self, patches):
        def heads(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        k, v = self.kv(self.norm(patches)).chunk(2, -1)
        q = heads(self.pool_q.to(dtype=k.dtype).expand(len(patches), -1, -1))
        return F.scaled_dot_product_attention(q, heads(k), heads(v)).transpose(1, 2).flatten(2)

    def forward(self, real_regs, real_patches, render_regs, render_patches):
        r, z = self._pool(real_patches), self._pool(render_patches)
        regs = [real_regs] if render_regs is None else [real_regs, render_regs]
        tokens = torch.cat([*regs, r, z, r - z, r * z], dim=1)
        return self.mlp(self.project(tokens).flatten(1))


class Metric6D(nn.Module):
    """Metric6D dense-correspondence pose refiner & scorer.

    RGB input BCHW in [0, 1]. A singleton real-image feature cache broadcasts over K renders.
    """

    def __init__(
        self, backbone: str | Path | dict[str, Any] | DINOv3Backbone = "vitl16", num_blocks: int = 4,
        bidirectional: bool = True, feat_dim: int = 128, decoder_width: int = 128,
        gradient_checkpointing: bool = False, freeze_backbone: bool = False,
        use_rgb_stem: bool = False, scorer_pool: str = "mean", scorer_dropout: float = 0.0,
        fusion_style: str = "tied", decoder_style: str = "legacy",
        use_render_geom: bool = False, scorer_style: str = "reg",
        drop_path: float = 0.0, layer_scale_init: float = 0.1,
    ):
        super().__init__()
        if isinstance(backbone, str) and backbone in ("vitb16", "vitl16", "vith16plus"):
            backbone = f"dinov3-{backbone}-pretrain-lvd1689m"
        if fusion_style not in ("tied", "untied_swiglu"):
            raise ValueError(f"Unknown fusion_style: {fusion_style}")
        if decoder_style not in ("legacy", "multitap_res"):
            raise ValueError(f"Unknown decoder_style: {decoder_style}")
        if scorer_style not in ("reg", "cross_token"):
            raise ValueError(f"Unknown scorer_style: {scorer_style}")
        if scorer_pool not in ("mean", "concat"):
            raise ValueError(f"Unknown scorer_pool: {scorer_pool}")
        self.backbone = (backbone if isinstance(backbone, DINOv3Backbone)
                         else DINOv3Backbone(backbone))
        cfg = self.backbone.model.config
        if self.backbone.patch_size != (16, 16) or cfg.num_register_tokens != 4:
            raise ValueError("Metric6D requires /16 DINOv3 with four registers")
        dim = cfg.hidden_size
        self.use_rgb_stem = bool(use_rgb_stem)
        self.scorer_pool = scorer_pool
        if self.use_rgb_stem:
            self.rgb_stem = _HighResRGBStem(decoder_width)
        self.use_render_geom = use_render_geom
        if use_render_geom:
            self.render_geom_adapter = _RenderGeomAdapter(
                dim, decoder_width, use_rgb_stem=self.use_rgb_stem,
                multiscale=(self.use_rgb_stem or decoder_style == "multitap_res"),
            )
        self.fusion_style = fusion_style
        self.decoder_style = decoder_style
        self.scorer_style = scorer_style
        self.has_render_regs = fusion_style == "untied_swiglu"
        if self.has_render_regs:
            self.fusion = nn.ModuleList(
                UntiedCrossAttentionFusionBlock(
                    dim, cfg.num_attention_heads, bidirectional, layer_scale_init,
                    drop_path * i / max(1, num_blocks - 1),
                )
                for i in range(num_blocks)
            )
        else:
            self.fusion = nn.ModuleList(
                CrossAttentionFusionBlock(dim, cfg.num_attention_heads, bidirectional)
                for _ in range(num_blocks)
            )
        decoder_cls = MultiTapDPTDenseDecoder if decoder_style == "multitap_res" else DPTDenseDecoder
        self.decoder = decoder_cls(dim, feat_dim, decoder_width, use_rgb_stem=self.use_rgb_stem)
        scorer_in = dim * 4 if scorer_pool == "concat" else dim
        drop = float(scorer_dropout)
        if scorer_style == "cross_token":
            self.scorer = CrossTokenScorer(dim, self.has_render_regs, drop)
        elif drop > 0.0:
            self.scorer = nn.Sequential(
                nn.LayerNorm(scorer_in),
                nn.Dropout(drop),
                nn.Linear(scorer_in, dim // 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim // 2, 1),
            )
        else:
            self.scorer = nn.Sequential(
                nn.LayerNorm(scorer_in),
                nn.Linear(scorer_in, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, 1),
            )
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.set_gradient_checkpointing(gradient_checkpointing)
        self.freeze_backbone(freeze_backbone)

    def set_gradient_checkpointing(self, enabled: bool = True):
        self.gradient_checkpointing = enabled
        if enabled:
            self.backbone.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            self.backbone.model.gradient_checkpointing_disable()

    def freeze_backbone(self, freeze: bool = True):
        self.backbone.requires_grad_(not freeze)
        self.backbone.train(self.training and not freeze)

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def _pool_registers(self, regs: Tensor) -> Tensor:
        if self.scorer_pool == "concat":
            return regs.flatten(1)
        return regs.mean(1)

    def _encode(self, rgb, *, with_stem: bool = True):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or any(n % 16 for n in rgb.shape[-2:]):
            raise ValueError("Expected BCHW RGB crops with dimensions divisible by 16")
        norm_rgb = (rgb - self.mean) / self.std
        out = self.backbone(norm_rgb)
        stem_skips = self.rgb_stem(norm_rgb) if (self.use_rgb_stem and with_stem) else None
        return RealImageFeatures(
            out["register_tokens"], out["patch_tokens"],
            out["multi_scale_features"], out["grid_size"], stem_skips,
        )

    def encode_image(self, rgb_crop: Tensor) -> RealImageFeatures:
        return self._encode(rgb_crop, with_stem=True)

    def _run(self, module, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def _pair(self, real, render_crop, render_geom, *, dense):
        if isinstance(real, Tensor):
            real = self.encode_image(real) if dense else self._encode(real, with_stem=False)
        render = self._encode(render_crop, with_stem=dense)
        return self._pair_from_encoded(real, render, render_geom, dense=dense)

    def _pair_from_encoded(
        self,
        real: RealImageFeatures,
        render: RealImageFeatures,
        render_geom: Tensor | None,
        *,
        dense: bool,
    ):
        batch = len(render.patches)
        if real.grid != render.grid or len(real.patches) not in (1, batch):
            raise ValueError("Real and rendered crop sizes or batch sizes disagree")
        r = torch.cat((real.registers, real.patches), 1).expand(batch, -1, -1)
        z = render.patches
        render_skips = render.stem_skips
        render_geom_skips = None
        if self.use_render_geom and render_geom is not None:
            z = z + self.render_geom_adapter.encode_patch(render_geom)
            if dense and self.render_geom_adapter.multiscale:
                s2, s4 = self.render_geom_adapter.encode_stem(render_geom)
                if render_skips is not None:
                    render_skips = (render_skips[0] + s2, render_skips[1] + s4)
                elif self.decoder_style == "multitap_res":
                    render_geom_skips = (s2, s4)
        if self.has_render_regs:
            z = torch.cat((render.registers, z), 1)
        prefix = 4 if self.has_render_regs else 0
        indices = (_fusion_tap_indices(len(self.fusion))
                   if dense and self.decoder_style == "multitap_res" else ())
        taps = {}
        for i, block in enumerate(self.fusion):
            r, z = self._run(block, r, z, real.grid)
            if i in indices:
                taps[i] = (r[:, 4:], z[:, prefix:])

        if self.scorer_style == "cross_token":
            score = self.scorer(r[:, :4], r[:, 4:], z[:, :4] if prefix else None, z[:, prefix:])
        else:
            score = self.scorer(self._pool_registers(r[:, :4]))
        score = score.squeeze(-1)
        if not dense:
            return score

        # Reuse taps in scale order for shallow towers with repeated indices.
        fused_real = [taps[i][0] for i in indices] if indices else r[:, 4:]
        fused_render = [taps[i][1] for i in indices] if indices else z[:, prefix:]
        scales = [s.expand(batch, -1, -1) for s in real.scales]
        real_skips = None if real.stem_skips is None else tuple(
            s.expand(batch, -1, -1, -1) for s in real.stem_skips
        )
        feat_real, seg = self._run(self.decoder, scales, fused_real, real.grid, True, real_skips)
        if render_geom_skips is not None:
            feat_render, _ = self._run(
                self.decoder, render.scales, fused_render, render.grid, False,
                render_skips, render_geom_skips,
            )
        else:
            feat_render, _ = self._run(
                self.decoder, render.scales, fused_render, render.grid, False, render_skips
            )
        return dict(feat_real=feat_real, feat_render=feat_render, seg_logits=seg, score_logit=score)

    def forward_paired_batch(
        self,
        real_crops: Tensor,
        render_crops: Tensor,
        *,
        render_geom: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run 1-to-1 paired (real_crops[B], render_crops[B]) using a single fused backbone pass.

        Mathematically equivalent to ``forward_pair(encode_image(real_crops), render_crops)``,
        while halving eager kernel-launch overhead for small real-time tracking batches.
        """
        if real_crops.shape != render_crops.shape:
            return self.forward_pair(real_crops, render_crops, render_geom=render_geom)
        b = len(real_crops)
        both = self._encode(torch.cat((real_crops, render_crops), dim=0), with_stem=True)
        real = RealImageFeatures(
            both.registers[:b],
            both.patches[:b],
            [s[:b] for s in both.scales],
            both.grid,
            None if both.stem_skips is None else (both.stem_skips[0][:b], both.stem_skips[1][:b]),
        )
        render = RealImageFeatures(
            both.registers[b:],
            both.patches[b:],
            [s[b:] for s in both.scales],
            both.grid,
            None if both.stem_skips is None else (both.stem_skips[0][b:], both.stem_skips[1][b:]),
        )
        return self._pair_from_encoded(real, render, render_geom, dense=True)

    def forward_pair(self, real_crop_or_cache: Tensor | RealImageFeatures, render_crop: Tensor,
                     *, render_geom: Tensor | None = None):
        return self._pair(real_crop_or_cache, render_crop, render_geom, dense=True)

    def score_renders(self, real_crop_or_cache: Tensor | RealImageFeatures, render_crop: Tensor,
                      *, render_geom: Tensor | None = None) -> Tensor:
        """Skip the high-resolution stems and both dense decoder passes."""
        return self._pair(real_crop_or_cache, render_crop, render_geom, dense=False)

    def forward(self, real_crop_or_cache, render_crop, *, render_geom: Tensor | None = None):
        if render_geom is None:
            return self.forward_pair(real_crop_or_cache, render_crop)
        return self.forward_pair(real_crop_or_cache, render_crop, render_geom=render_geom)


Metric6DRefiner = Metric6D
