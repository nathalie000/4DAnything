"""Video SS flow model (shape + layout streams): SAM-3D's MoT with alternating within/cross-frame blocks.

Blocks `< n_alt` and even blocks `>= n_alt` attend within a frame; odd blocks `>= n_alt` attend across
frames. `cross_frame_attn_mode` is one mode for every modality or a `{modality: mode}` dict.
Weights load 1:1 from the released checkpoint.
"""
from functools import partial
from typing import *

import torch
from torch.utils import _pytree

from sam3d_objects.data.utils import tree_reduce_unique
from sam3d_objects.model.backbone.tdfy_dit.models.mot_sparse_structure_flow import (
    SparseStructureFlowTdfyWrapper,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.utils import convert_module_to_f16
from anything4d.model.modules.transformer.mot_modulated import (
    VideoMOTModulatedTransformerCrossBlock,
)


class VideoSparseStructureFlowTdfyWrapper(SparseStructureFlowTdfyWrapper):
    def __init__(
        self,
        latent_mapping: dict,
        latent_share_transformer: dict = {},
        *args,
        n_alt: int = 0,
        cross_frame_attn_mode: Union[str, Dict[str, str]] = "full",
        cross_frame_window: int = 2,
        **kwargs,
    ):
        super().__init__(latent_mapping, latent_share_transformer, *args, **kwargs)
        self.n_alt = n_alt
        self.cross_frame_window = cross_frame_window
        self.cross_frame_attn_mode = self._resolve_cross_frame_mode(cross_frame_attn_mode)
        self._swap_video_blocks()

    def _resolve_cross_frame_mode(
        self, mode: Union[str, Dict[str, str]]
    ) -> Union[str, Dict[str, str]]:
        """A string applies one mode to every modality (homogeneous, original
        fast paths). A dict decouples per modality: keys are latent names or the
        alias "layout" (= every non-protected modality); values are
        "full"/"spatial"/"none". Returns a dict keyed by every latent name."""
        if isinstance(mode, str):
            assert mode in ("full", "spatial", "sliding_window", "sliding_window_first"), f"bad cross_frame_attn_mode {mode!r}"
            return mode
        protected = getattr(self.blocks[0].self_attn, "protect_modality_list", ["shape"])
        non_protected = [n for n in self.latent_names if n not in protected]
        resolved: Dict[str, str] = {}
        for key, val in mode.items():
            assert val in ("full", "spatial", "none", "sliding_window", "sliding_window_first"), f"bad mode {val!r} for {key!r}"
            if key in self.latent_names:
                resolved[key] = val
            elif key == "layout":
                for n in non_protected:
                    resolved[n] = val
            else:
                raise ValueError(
                    f"cross_frame_attn_mode key {key!r} is not a latent name "
                    f"{self.latent_names} or the alias 'layout'"
                )
        missing = [n for n in self.latent_names if n not in resolved]
        if missing:
            raise ValueError(f"cross_frame_attn_mode missing modes for {missing}")
        return resolved

    def _swap_video_blocks(self) -> None:
        """Replace MoT blocks with video blocks, preserving weights (identical
        parameter keys, so state_dict transfers 1:1)."""
        qkv_bias = True
        for i, blk in enumerate(self.blocks):
            vblk = VideoMOTModulatedTransformerCrossBlock(
                self.model_channels, self.cond_channels, num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio, attn_mode="full",
                use_checkpoint=self.use_checkpoint,
                use_rope=(self.pe_mode == "rope"), qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross, qkv_bias=qkv_bias,
                share_mod=self.share_mod, latent_names=self.latent_names,
                block_idx=i, n_alt=self.n_alt,
                cross_frame_attn_mode=self.cross_frame_attn_mode,
                cross_frame_window=self.cross_frame_window,
            )
            vblk.load_state_dict(blk.state_dict())
            if self.use_fp16:
                vblk.apply(convert_module_to_f16)
            self.blocks[i] = vblk

    def _backbone_forward(self, h: Dict, t: torch.Tensor, cond: torch.Tensor,
                          d: torch.Tensor, num_frames: int) -> Dict:
        """Mirror of SparseStructureFlowModel.forward, threading num_frames."""
        t_emb = self.t_embedder(t)
        if d is not None:
            t_emb = t_emb + self.d_embedder(d)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        input_dtype = tree_reduce_unique(lambda tensor: tensor.dtype, h)
        t_emb = t_emb.type(self.dtype)
        h = _pytree.tree_map(partial(self._cast_type, dtype=self.dtype), h)
        cond = cond.type(self.dtype)
        for block in self.blocks:
            h = block(h, t_emb, cond, num_frames=num_frames)
        h = _pytree.tree_map(partial(self._cast_type, dtype=input_dtype), h)
        return h

    def forward(self, latents_dict: dict, t: torch.Tensor, *condition_args,
                num_frames: int = 1, **condition_kwargs) -> dict:
        d = condition_kwargs.pop("d", None)
        cfg_activate = condition_kwargs.pop("cfg", False)
        cond = self.condition_embedder(*condition_args, **condition_kwargs)
        if self.force_zeros_cond and cfg_activate:
            cond = cond * 0
        latent_dict = self.project_input(latents_dict)
        output = self._backbone_forward(latent_dict, t, cond, d, num_frames)
        return self.project_output(output)
