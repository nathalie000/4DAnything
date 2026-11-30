"""Padding-fixed RoPE for the cross-frame folded attention path.

Subclasses SAM-3D's `RotaryPositionEmbedder` (a TRELLIS derivative) to add
`precompute_phases` / `apply_phases` (so temporal phases can be cached once at
model level and reused across cross blocks) and to fix two upstream bugs that
only surface for (B, L, C) indices and multi-head Q/K — mirrors
`modules/attention/modules.py`.
"""
from typing import *

import torch

from sam3d_objects.model.backbone.tdfy_dit.modules.attention import (
    RotaryPositionEmbedder as _UpstreamRoPE,
)


class RotaryPositionEmbedder(_UpstreamRoPE):
    """Bug-fixed override of SAM-3D's `RotaryPositionEmbedder`.

    Upstream `forward` (1) uses `phases.shape[1]` for the pad check (correct
    only for 2D indices; for (B, L, C) the padding axis is the last) and (2)
    doesn't insert a heads-broadcast axis before the rotation. We fix both and
    expose precompute/apply so a (B, F) framestep can be turned into phases once.
    """

    def forward(self, q, k, indices=None):
        if indices is None:
            indices = torch.arange(q.shape[-2], device=q.device)
            if len(q.shape) > 2:
                indices = indices.unsqueeze(0).expand(q.shape[:-2] + (-1,))
        phases = self.precompute_phases(indices)
        return self.apply_phases(q, k, phases)

    def precompute_phases(self, indices: torch.Tensor) -> torch.Tensor:
        """RoPE phases (complex polar) from `indices` without applying them.

        Args:
            indices: (..., L) or (..., L, C) position values (float OK -> supports
                continuous positions, e.g. physical timesteps).
        Returns:
            phases: (..., L, hidden_size // 2) complex, padded to the full head dim.
        """
        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1)
        if phases.shape[-1] < self.hidden_size // 2:
            pad = self.hidden_size // 2 - phases.shape[-1]
            phases = torch.cat(
                [
                    phases,
                    torch.polar(
                        torch.ones(*phases.shape[:-1], pad, device=phases.device),
                        torch.zeros(*phases.shape[:-1], pad, device=phases.device),
                    ),
                ],
                dim=-1,
            )
        return phases

    def apply_phases(self, q: torch.Tensor, k: torch.Tensor, phases: torch.Tensor):
        """Apply precomputed phases to q, k of shape (..., L, H, head_dim)."""
        phases = phases.unsqueeze(-2)
        q_embed = self._rotary_embedding(q, phases)
        k_embed = self._rotary_embedding(k, phases)
        return q_embed, k_embed
