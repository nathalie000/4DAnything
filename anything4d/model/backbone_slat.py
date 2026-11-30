"""Video SLat (texture) flow model: SAM-3D's SLat flow with alternating within/cross-frame blocks.

Blocks `< n_alt` and even blocks `>= n_alt` attend within a frame; odd blocks `>= n_alt` attend
across frames. Packed B*F SparseTensors are ordered [v0_f0, ..., v0_fF-1, v1_f0, ...].
Weights load 1:1 from the released checkpoint.
"""
from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
from sam3d_objects.model.backbone.tdfy_dit.modules.utils import convert_module_to_f16
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_flow import (
    SLatFlowModelTdfyWrapper,
)
from anything4d.model.modules.attention.modules import RotaryPositionEmbedder
from anything4d.model.modules.sparse.chunked_conv import chunkify_subm_convs
from anything4d.model.modules.sparse.transformer.modulated import (
    VideoModulatedSparseTransformerCrossBlock,
)


class VideoSLatFlowModelTdfyWrapper(SLatFlowModelTdfyWrapper):
    def __init__(
        self,
        *args,
        n_alt: int = 0,
        start_rope: int = 0,
        use_spatial_rope: bool = True,
        use_temporal_rope: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.n_alt = n_alt
        self.start_rope = start_rope
        self.use_spatial_rope = use_spatial_rope
        self.use_temporal_rope = use_temporal_rope

        head_dim = self.model_channels // self.num_heads
        self.spatial_rope = RotaryPositionEmbedder(head_dim, in_channels=3)
        self.temporal_rope = RotaryPositionEmbedder(head_dim, in_channels=1)

        self._swap_video_blocks()
        chunkify_subm_convs(self)

    def _swap_video_blocks(self) -> None:
        for i, blk in enumerate(self.blocks):
            vblk = VideoModulatedSparseTransformerCrossBlock(
                self.model_channels, self.cond_channels, num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio, attn_mode="full",
                use_checkpoint=self.use_checkpoint, use_rope=False,
                share_mod=self.share_mod, qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
                block_idx=i, n_alt=self.n_alt, start_rope=self.start_rope,
                use_spatial_rope=self.use_spatial_rope,
                use_temporal_rope=self.use_temporal_rope,
            )
            vblk.load_state_dict(blk.state_dict())
            if self.use_fp16:
                vblk.apply(convert_module_to_f16)
            self.blocks[i] = vblk

    def precompute_temporal_phases(self, framestep: torch.Tensor) -> torch.Tensor:
        """Temporal RoPE phases from a (B, F) `framestep` tensor."""
        if framestep.ndim != 2:
            raise ValueError(f"framestep must be (B, F); got {tuple(framestep.shape)}")
        return self.temporal_rope.precompute_phases(framestep.unsqueeze(-1))

    def _backbone_forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        d: Optional[torch.Tensor],
        num_frames: int,
        framestep: Optional[torch.Tensor],
        temporal_phases: Optional[torch.Tensor],
    ) -> sp.SparseTensor:
        """Mirror of SLatFlowModel.forward, threading num_frames + ropes."""
        h = self.input_layer(x).type(self.dtype)
        t_emb = self.t_embedder(t)
        if d is not None:
            t_emb = t_emb + self.d_embedder(d)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        cond = cond.type(self.dtype)

        skips = []
        for block in self.input_blocks:
            h = block(h, t_emb)
            skips.append(h.feats)

        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).type(self.dtype)

        if self.use_temporal_rope and num_frames > 1:
            if temporal_phases is None:
                B = len(h.layout) // num_frames
                if framestep is None:
                    framestep = (
                        torch.arange(num_frames, device=h.feats.device, dtype=torch.float32)
                        .unsqueeze(0).expand(B, -1)
                    )
                temporal_phases = self.precompute_temporal_phases(framestep)
        else:
            temporal_phases = None

        for block in self.blocks:
            h = block(
                h, t_emb, cond, num_frames=num_frames,
                spatial_rope=self.spatial_rope, temporal_rope=self.temporal_rope,
                temporal_phases=temporal_phases,
            )

        for block, skip in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb)
            else:
                h = block(h, t_emb)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        return self.out_layer(h.type(x.dtype))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *condition_args,
        num_frames: int = 1,
        framestep: Optional[torch.Tensor] = None,
        temporal_phases: Optional[torch.Tensor] = None,
        **condition_kwargs,
    ) -> torch.Tensor:
        d = condition_kwargs.pop("d", None)
        if "coords" in condition_kwargs:
            coords = condition_kwargs.pop("coords")
        else:
            coords = condition_args[-1]
            condition_args = condition_args[:-1]
        coords = torch.as_tensor(coords).to(x.device)
        x = sp.SparseTensor(feats=x[0], coords=coords)
        cfg_activate = condition_kwargs.pop("cfg", False)
        cond = self.condition_embedder(*condition_args, **condition_kwargs)
        if self.force_zeros_cond and cfg_activate:
            cond = cond * 0
        h = self._backbone_forward(
            x, t, cond, d, num_frames, framestep, temporal_phases
        )
        return h.feats[None]
