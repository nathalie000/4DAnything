"""Video-extended MoT transformer block.

Subclasses SAM-3D's `MOTModulatedTransformerCrossBlock`, swapping its
self-attention for `VideoMOTMultiHeadSelfAttention` and routing the
self-attention call between within-frame and cross-frame per (block_idx, n_alt,
num_frames) — alternating scheme. Everything else (per-modality norms,
cross-attention, MLP, adaLN gates) is inherited unchanged so pretrained MoT
weights load 1:1.
"""
from functools import partial
from typing import *

import torch
from torch.utils import _pytree

from sam3d_objects.model.backbone.tdfy_dit.modules.transformer.modulated import (
    MOTModulatedTransformerCrossBlock,
)
from anything4d.model.modules.attention.mot_video import VideoMOTMultiHeadSelfAttention


class VideoMOTModulatedTransformerCrossBlock(MOTModulatedTransformerCrossBlock):
    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        qkv_bias: bool = True,
        share_mod: bool = False,
        latent_names: List = None,
        freeze_shared_parameters: bool = False,
        block_idx: int = 0,
        n_alt: int = 0,
        cross_frame_attn_mode: Union[str, Dict[str, str]] = "full",
        cross_frame_window: int = 2,
    ):
        super().__init__(
            channels, ctx_channels, num_heads, mlp_ratio=mlp_ratio,
            attn_mode=attn_mode, window_size=window_size, shift_window=shift_window,
            use_checkpoint=use_checkpoint, use_rope=use_rope, qk_rms_norm=qk_rms_norm,
            qk_rms_norm_cross=qk_rms_norm_cross, qkv_bias=qkv_bias, share_mod=share_mod,
            latent_names=latent_names, freeze_shared_parameters=freeze_shared_parameters,
        )
        if isinstance(cross_frame_attn_mode, dict):
            assert all(m in ("full", "spatial", "none", "sliding_window", "sliding_window_first") for m in cross_frame_attn_mode.values())
        else:
            assert cross_frame_attn_mode in ("full", "spatial", "sliding_window", "sliding_window_first")
        self.block_idx = block_idx
        self.n_alt = n_alt
        self.latent_names = latent_names
        self.cross_frame_attn_mode = cross_frame_attn_mode
        self.cross_frame_window = cross_frame_window
        self.self_attn = VideoMOTMultiHeadSelfAttention(
            channels, num_heads=num_heads, type="self", attn_mode=attn_mode,
            window_size=window_size, shift_window=shift_window, qkv_bias=qkv_bias,
            use_rope=use_rope, qk_rms_norm=qk_rms_norm, latent_names=latent_names,
        )
        self.self_attn.cross_frame_window = cross_frame_window

    def _layer_kind(self, num_frames: int) -> str:
        is_alt = (self.block_idx >= self.n_alt) and (num_frames > 1)
        is_cross = is_alt and (self.block_idx % 2 == 1)
        if not is_cross:
            return "within"
        return {"full": "cross_full", "spatial": "cross_spatial",
                "sliding_window": "cross_sliding",
                "sliding_window_first": "cross_sliding_first"}[self.cross_frame_attn_mode]

    def _layer_kinds(self, num_frames: int) -> Dict[str, str]:
        """Per-modality kind for the decoupled path. Same odd/n_alt schedule as
        `_layer_kind`, but each modality picks "within"/"cross_full"/
        "cross_spatial" from its own mode (a "none" mode stays within-frame)."""
        is_alt = (self.block_idx >= self.n_alt) and (num_frames > 1)
        is_cross = is_alt and (self.block_idx % 2 == 1)
        kinds = {}
        for name in self.latent_names:
            mode = self.cross_frame_attn_mode[name]
            if (not is_cross) or mode == "none":
                kinds[name] = "within"
            else:
                kinds[name] = {"full": "cross_full", "spatial": "cross_spatial",
                               "sliding_window": "cross_window",
                               "sliding_window_first": "cross_window_first"}[mode]
        return kinds

    def _sa_block(self, x, scale_msa, shift_msa, gate_msa, num_frames, kind):
        h = _pytree.tree_map(self._apply_module, x, self._moduledict_to_dict(self.norm1))
        h = _pytree.tree_map(partial(self._apply_msa, scale_msa=scale_msa, shift_msa=shift_msa), h)
        h = self.self_attn.forward_video(h, num_frames=num_frames, kind=kind)
        h = _pytree.tree_map(partial(self._apply_multiplication, multiplier=gate_msa), h)
        return _pytree.tree_map(self._apply_add, x, h)

    def _ca_block(self, x, context):
        h = _pytree.tree_map(self._apply_module, x, self._moduledict_to_dict(self.norm2))
        h = _pytree.tree_map(partial(self._apply_cross_attn, context=context), h,
                             self._moduledict_to_dict(self.cross_attn))
        return _pytree.tree_map(self._apply_add, x, h)

    def _mlp_block(self, x, scale_mlp, shift_mlp, gate_mlp):
        h = _pytree.tree_map(self._apply_module, x, self._moduledict_to_dict(self.norm3))
        h = _pytree.tree_map(partial(self._apply_mlp, scale_mlp=scale_mlp, shift_mlp=shift_mlp), h)
        h = _pytree.tree_map(self._apply_module, h, self._moduledict_to_dict(self.mlp))
        h = _pytree.tree_map(partial(self._apply_multiplication, multiplier=gate_mlp), h)
        return _pytree.tree_map(self._apply_add, x, h)

    def _ckpt(self, fn, *a):
        if self.use_checkpoint and getattr(self, "checkpoint_fine", False):
            return torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=False)
        return fn(*a)

    def _forward(self, x: Dict, mod: torch.Tensor, context: torch.Tensor, num_frames: int = 1):
        if self.share_mod:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(mod).chunk(6, dim=1)
            )
        if isinstance(self.cross_frame_attn_mode, dict):
            kind = self._layer_kinds(num_frames)
        else:
            kind = self._layer_kind(num_frames)

        x = self._ckpt(self._sa_block, x, scale_msa, shift_msa, gate_msa, num_frames, kind)
        x = self._ckpt(self._ca_block, x, context)
        x = self._ckpt(self._mlp_block, x, scale_mlp, shift_mlp, gate_mlp)
        return x

    def forward(self, x: Dict, mod: torch.Tensor, context: torch.Tensor, num_frames: int = 1):
        if self.use_checkpoint and not getattr(self, "checkpoint_fine", False):
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, mod, context, num_frames, use_reentrant=False
            )
        return self._forward(x, mod, context, num_frames)
