"""Video-extended MoT multimodal self-attention.

Adds within-frame / cross-frame routing on top of SAM-3D's
`MOTMultiHeadSelfAttention` while preserving its asymmetric modality mask
(shape self-attends; layout attends `[layout ⊕ shape.detach()]`). The key
identity: for the **full** cross-frame variant, folding each
modality stream `(B·F, N, C) -> (B, F·N, C)` and calling the parent attention
reproduces the mask automatically across frames — shape↔shape becomes full
cross-frame, layout↔[layout ⊕ shape.detach()] becomes full cross-frame.

The **spatial** (factorized spatial-temporal) variant cannot reuse the parent
because the cross-modal concat needs matching token counts per row; there each
modality does pure per-position temporal self-attention (the cross-modal
stop-grad coupling lives in the alternating within-frame layers).

`forward_video` accepts `kind` as either a single string (homogeneous — every
modality routed the same, the original fast paths) or a per-modality
`{name: kind}` dict (decoupled — e.g. shape cross-frame while layout stays
within-frame). The per-modality path reimplements the MoT mask with per-stream
folding; it reduces numerically to the homogeneous paths when all kinds agree
(shape attends itself; layout attends `[layout ⊕ shape.detach()]`).
"""
import torch
from einops import rearrange

from sam3d_objects.model.backbone.tdfy_dit.modules.attention.modules import (
    MOTMultiHeadSelfAttention,
)
from sam3d_objects.model.backbone.tdfy_dit.modules.attention.full_attn import (
    scaled_dot_product_attention,
)

_FLEX = None
_BLOCKMASK_CACHE = {}


def _flex_attention():
    """Lazily compiled flex_attention (torch>=2.5). None if unavailable -> loop fallback."""
    global _FLEX
    if _FLEX is None:
        try:
            from torch.nn.attention.flex_attention import flex_attention
            import torch._inductor.config as ic
            if "ATEN" not in str(getattr(ic, "max_autotune_gemm_backends", "")).upper():
                ic.max_autotune_gemm_backends = "ATEN,TRITON"
            _FLEX = torch.compile(flex_attention, dynamic=False)
        except Exception:
            _FLEX = False
    return _FLEX or None


def _biased_sdpa(q, k, v, log_w, pad: int = 8):
    """softmax(q k^T / sqrt(d) + log_w[key]) v without a dense bias: one extra channel carries the bias
    (q' = [q*sqrt((d+p)/d), sqrt(d+p), 0..], k' = [k, log_w, 0..]) so flash / xformers kernels apply."""
    import math
    B, Lk, H, d = k.shape
    s = math.sqrt((d + pad) / d)
    qa = torch.cat([q * s, q.new_zeros(*q.shape[:-1], pad)], dim=-1); qa[..., d] = math.sqrt(d + pad)
    ka = torch.cat([k, k.new_zeros(B, Lk, H, pad)], dim=-1); ka[..., d] = log_w.to(k.dtype)[:, :, None]
    return scaled_dot_product_attention(qa, ka, v)


def _win_idx(f: int, F: int, w: int, first: bool):
    """Frame indices frame f attends to: [f-w, f+w] clamped, plus frame 0 when `first`."""
    lo, hi = max(0, f - w), min(F, f + w + 1)
    idx = list(range(lo, hi))
    if first and lo > 0:
        idx = [0] + idx
    return idx


def _frame_band_block_mask(F: int, Lq: int, seg_Ls, w: int, device, first: bool = False):
    """BlockMask for a symmetric frame band with SEGMENT-AWARE key layout. The query has
    `Lq` tokens/frame; the keys are the concatenation of segments `seg_Ls` (tokens/frame
    per segment) — e.g. `[Lq]` for a self stream, or `[L_layout, L_shape]` for the layout
    stream attending `[self ⊕ shape.detach()]` (the two modalities have DIFFERENT token
    counts). Query token attends a key token iff their frames satisfy |q_frame-k_frame|<=w
    (or k_frame==0 when `first` — Helix4D eq. 2). Cached per (F, Lq, seg_Ls, w, first, device)."""
    from torch.nn.attention.flex_attention import create_block_mask
    seg_Ls = tuple(seg_Ls)
    key = (F, Lq, seg_Ls, w, first, str(device))
    bm = _BLOCKMASK_CACHE.get(key)
    if bm is None:
        Sq = F * Lq
        segs, off = [], 0
        for Ls in seg_Ls:
            segs.append((off, Ls, off + F * Ls)); off += F * Ls
        KV = off

        def mask_mod(b, h, q_idx, kv_idx):
            qf = q_idx // Lq
            kf = torch.zeros_like(kv_idx)
            for o, Ls, e in segs:
                kf = torch.where((kv_idx >= o) & (kv_idx < e), (kv_idx - o) // Ls, kf)
            ok = (qf - kf).abs() <= w
            if first:
                ok = ok | (kf == 0)
            return ok

        blk = min(128, Sq, KV)
        bm = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Sq, KV_LEN=KV,
                               device=device, BLOCK_SIZE=blk, _compile=True)
        _BLOCKMASK_CACHE[key] = bm
    return bm


class VideoMOTMultiHeadSelfAttention(MOTMultiHeadSelfAttention):
    """Drop-in replacement for `MOTMultiHeadSelfAttention` that also accepts a
    per-call (num_frames, kind). `kind` is either a string in {"within",
    "cross_full", "cross_spatial"} (homogeneous), or a `{modality: kind}` dict
    (decoupled). "within" is bit-identical to the parent (per-frame)."""

    def forward_video(self, x: dict, num_frames: int = 1, kind="within") -> dict:
        if num_frames <= 1:
            return super().forward(x)
        if isinstance(kind, dict):
            if all(k == "within" for k in kind.values()):
                return super().forward(x)
            return self._forward_per_modality(x, num_frames, kind)
        if kind == "within":
            return super().forward(x)
        if kind == "cross_full":
            x_fold = {
                n: rearrange(t, "(b f) l c -> b (f l) c", f=num_frames)
                for n, t in x.items()
            }
            lw = getattr(self, "frame_log_weights", None)
            self._fold_log_weights = None if lw is None else lw.to(next(iter(x_fold.values())).device)
            try:
                h_fold = super().forward(x_fold)
            finally:
                self._fold_log_weights = None
            return {
                n: rearrange(t, "b (f l) c -> (b f) l c", f=num_frames)
                for n, t in h_fold.items()
            }
        if getattr(self, "frame_log_weights", None) is not None:
            raise NotImplementedError("frame_log_weights is only supported for cross_full attention")
        if kind == "cross_spatial":
            return self._cross_spatial(x, num_frames)
        if kind in ("cross_sliding", "cross_sliding_first"):
            w = getattr(self, "cross_frame_window", 2)
            first = kind == "cross_sliding_first"
            if getattr(self, "cross_frame_impl", "loop") == "flex":
                return self._cross_sliding_flex(x, num_frames, w, first)
            return self._cross_sliding(x, num_frames, w, first)
        raise ValueError(f"Unknown kind: {kind}")

    def mm_scale_dot_product_attention(self, q, k, v):
        """Parent MoT attention, plus an additive log-weight per KEY FRAME when `frame_log_weights`
        (B, F) is set during a `cross_full` fold: softmax(qk/sqrt(d) + log w_frame(k)). Queries are
        untouched, so a low-visibility frame still reads from every frame but influences the others less."""
        lw = getattr(self, "_fold_log_weights", None)
        if lw is None:
            return super().mm_scale_dot_product_attention(q, k, v)
        F = lw.shape[1]; Bq = next(iter(q.values())).shape[0]
        if lw.shape[0] != Bq:
            lw = lw.expand(Bq, -1)
        seg = lambda t: lw.repeat_interleave(t.shape[1] // F, dim=1)
        h = {}
        for pm in self.protect_modality_list:
            h[pm] = _biased_sdpa(q[pm], k[pm], v[pm], seg(k[pm]))
        others = [n for n in q if n not in self.protect_modality_list]
        _q, im = self.concatenate_tensor(q, others); o_k, _ = self.concatenate_tensor(k, others); o_v, _ = self.concatenate_tensor(v, others)
        p_k, _ = self.concatenate_tensor(k, self.protect_modality_list); p_v, _ = self.concatenate_tensor(v, self.protect_modality_list)
        K = torch.cat([o_k, p_k.detach()], dim=1); V = torch.cat([o_v, p_v.detach()], dim=1)
        LW = torch.cat([seg(k[n]) for n in others] + [seg(k[n]) for n in self.protect_modality_list], dim=1)
        h.update(self.unpack_tensors(_biased_sdpa(_q, K, V, LW), im))
        return h

    def _cross_sliding(self, x: dict, num_frames: int, w: int, first: bool = False) -> dict:
        """Sliding-window cross-frame attention (Helix4D-style; `first` adds frame-0
        keys to every window — Helix4D eq. 2 — no temporal RoPE). Each frame f attends
        to all tokens in frames [f-w, f+w] (symmetric, clamped; plus frame 0 when
        `first`), preserving the MoT modality mask: protected streams (shape)
        self-attend within the window; the rest attend `[self_window ⊕
        protected_window.detach()]`. Windowed gather (no dense mask ->
        flash-compatible), O(F·L·(2w+1)L). Same params as `cross_full`
        -> warm-starts 1:1. When 2w+1 >= F it is numerically identical to `cross_full`."""
        F = num_frames
        q, k, v, shapes = {}, {}, {}, {}
        for name, t in x.items():
            BF, L, C = t.shape
            shapes[name] = (BF, L, C)
            qkv = self.to_qkv[name](t).reshape(BF, L, 3, self.num_heads, self.head_dim)
            _q, _k, _v = qkv.unbind(dim=2)
            if self.qk_rms_norm:
                _q = self.q_rms_norm[name](_q)
                _k = self.k_rms_norm[name](_k)
            q[name] = rearrange(_q, "(b f) l h d -> b f l h d", f=F)
            k[name] = rearrange(_k, "(b f) l h d -> b f l h d", f=F)
            v[name] = rearrange(_v, "(b f) l h d -> b f l h d", f=F)

        protected = [n for n in self.protect_modality_list if n in x]
        out = {}
        for name in x:
            is_prot = name in protected
            outs = []
            for f in range(F):
                idx = _win_idx(f, F, w, first)
                qf = q[name][:, f]
                ks = [rearrange(k[name][:, idx], "b n l h d -> b (n l) h d")]
                vs = [rearrange(v[name][:, idx], "b n l h d -> b (n l) h d")]
                if not is_prot:
                    for pm in protected:
                        ks.append(rearrange(k[pm][:, idx], "b n l h d -> b (n l) h d").detach())
                        vs.append(rearrange(v[pm][:, idx], "b n l h d -> b (n l) h d").detach())
                outs.append(scaled_dot_product_attention(qf, torch.cat(ks, 1), torch.cat(vs, 1)))
            o = torch.stack(outs, dim=1)
            BF, L, C = shapes[name]
            out[name] = self.to_out[name](rearrange(o, "b f l h d -> (b f) l (h d)"))
        return out

    def _cross_sliding_flex(self, x: dict, num_frames: int, w: int, first: bool = False) -> dict:
        """Fast exact sliding window via FlexAttention — numerically identical to
        `_cross_sliding` (same frame band, same MoT mask) but block-sparse with no
        materialized (F·L)² mask and no per-frame Python loop, so it doesn't blow up
        memory. Same params -> warm-starts 1:1. Falls back to the loop when
        FlexAttention is unavailable."""
        flex = _flex_attention()
        if flex is None:
            return self._cross_sliding(x, num_frames, w, first)
        F = num_frames
        q, k, v, shapes = {}, {}, {}, {}
        for name, t in x.items():
            BF, L, C = t.shape
            shapes[name] = (BF, L, C)
            qkv = self.to_qkv[name](t).reshape(BF, L, 3, self.num_heads, self.head_dim)
            _q, _k, _v = qkv.unbind(dim=2)
            if self.qk_rms_norm:
                _q = self.q_rms_norm[name](_q)
                _k = self.k_rms_norm[name](_k)
            q[name] = rearrange(_q, "(b f) l h d -> b h (f l) d", f=F)
            k[name] = rearrange(_k, "(b f) l h d -> b h (f l) d", f=F)
            v[name] = rearrange(_v, "(b f) l h d -> b h (f l) d", f=F)

        protected = [n for n in self.protect_modality_list if n in x]
        out = {}
        for name in x:
            BF, L, C = shapes[name]
            qn = q[name]
            if name in protected:
                kn, vn, seg_Ls = k[name], v[name], [L]
            else:
                ks, vs, seg_Ls = [k[name]], [v[name]], [L]
                for pm in protected:
                    ks.append(k[pm].detach()); vs.append(v[pm].detach())
                    seg_Ls.append(shapes[pm][1])
                kn, vn = torch.cat(ks, 2), torch.cat(vs, 2)
            bm = _frame_band_block_mask(F, L, seg_Ls, w, qn.device, first)
            o = flex(qn.contiguous(), kn.contiguous(), vn.contiguous(), block_mask=bm)
            out[name] = self.to_out[name](rearrange(o, "b h (f l) d -> (b f) l (h d)", f=F, l=L))
        return out

    def _cross_spatial(self, x: dict, num_frames: int) -> dict:
        """Per-modality temporal self-attention: each token attends only to its
        own counterpart across the F frames (no cross-modal mixing here)."""
        out = {}
        for name, t in x.items():
            BF, L, C = t.shape
            qkv = self.to_qkv[name](t).reshape(BF, L, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            if self.qk_rms_norm:
                q = self.q_rms_norm[name](q)
                k = self.k_rms_norm[name](k)
            q = rearrange(q, "(b f) l h d -> (b l) f h d", f=num_frames)
            k = rearrange(k, "(b f) l h d -> (b l) f h d", f=num_frames)
            v = rearrange(v, "(b f) l h d -> (b l) f h d", f=num_frames)
            o = scaled_dot_product_attention(q, k, v)
            o = rearrange(o, "(b l) f h d -> (b f) l (h d)", f=num_frames, l=L)
            out[name] = self.to_out[name](o)
        return out


    @staticmethod
    def _fold(t: torch.Tensor, num_frames: int, kind: str) -> torch.Tensor:
        """Fold a (BF, L, H, D) q/k/v stream for the given kind."""
        if kind == "within":
            return t
        if kind == "cross_full":
            return rearrange(t, "(b f) l h d -> b (f l) h d", f=num_frames)
        raise ValueError(f"_fold: unexpected kind {kind!r}")

    @staticmethod
    def _unfold(t: torch.Tensor, num_frames: int, kind: str) -> torch.Tensor:
        if kind == "within":
            return t
        if kind == "cross_full":
            return rearrange(t, "b (f l) h d -> (b f) l h d", f=num_frames)
        raise ValueError(f"_unfold: unexpected kind {kind!r}")

    def _self_sliding(self, q, k, v, num_frames: int, w: int, first: bool = False) -> torch.Tensor:
        """Windowed self-attention for a protected stream: each frame f attends its OWN
        tokens over [f-w, f+w] (clamped; plus frame 0 when `first`). Mirrors the protected
        branch of _cross_sliding; reduces to cross_full self-attention when 2w+1 >= F.
        q/k/v (BF,L,H,D) -> (BF,L,H,D)."""
        F = num_frames
        qr = rearrange(q, "(b f) l h d -> b f l h d", f=F)
        kr = rearrange(k, "(b f) l h d -> b f l h d", f=F)
        vr = rearrange(v, "(b f) l h d -> b f l h d", f=F)
        outs = []
        for f in range(F):
            idx = _win_idx(f, F, w, first)
            ks = rearrange(kr[:, idx], "b n l h d -> b (n l) h d")
            vs = rearrange(vr[:, idx], "b n l h d -> b (n l) h d")
            outs.append(scaled_dot_product_attention(qr[:, f], ks, vs))
        return rearrange(torch.stack(outs, dim=1), "b f l h d -> (b f) l h d")

    def _attn_self(self, q, k, v, num_frames: int, kind: str) -> torch.Tensor:
        """Pure self-attention over one stream, folded by `kind`. Returns (BF, L, H, D)."""
        if kind == "cross_spatial":
            L = q.shape[1]
            q = rearrange(q, "(b f) l h d -> (b l) f h d", f=num_frames)
            k = rearrange(k, "(b f) l h d -> (b l) f h d", f=num_frames)
            v = rearrange(v, "(b f) l h d -> (b l) f h d", f=num_frames)
            o = scaled_dot_product_attention(q, k, v)
            return rearrange(o, "(b l) f h d -> (b f) l h d", f=num_frames, l=L)
        if kind in ("cross_window", "cross_sliding", "cross_window_first", "cross_sliding_first"):
            return self._self_sliding(q, k, v, num_frames, getattr(self, "cross_frame_window", 2),
                                      first=kind.endswith("_first"))
        qf = self._fold(q, num_frames, kind)
        kf = self._fold(k, num_frames, kind)
        vf = self._fold(v, num_frames, kind)
        o = scaled_dot_product_attention(qf, kf, vf)
        return self._unfold(o, num_frames, kind)

    def _forward_per_modality(self, x: dict, num_frames: int, kinds: dict) -> dict:
        """MoT attention with a per-modality fold. Protected modalities (shape)
        self-attend; the rest attend `[self ⊕ protected.detach()]`, each folded
        by its own kind. `cross_spatial` is pure temporal self for any stream."""
        assert self.qk_rms_norm, "per-modality video attention requires qk_rms_norm"
        assert sum(n not in self.protect_modality_list for n in x) <= 1, (
            "decoupled per-modality attention drops inter-non-protected attention; "
            "use a string cross_frame_attn_mode with >=2 non-protected modalities")
        q, k, v, shapes = {}, {}, {}, {}
        for name, t in x.items():
            BF, L, C = t.shape
            shapes[name] = (BF, L, C)
            qkv = self.to_qkv[name](t).reshape(BF, L, 3, self.num_heads, self.head_dim)
            _q, _k, _v = qkv.unbind(dim=2)
            q[name] = self.q_rms_norm[name](_q)
            k[name] = self.k_rms_norm[name](_k)
            v[name] = _v

        protected = [n for n in self.protect_modality_list if n in x]
        out = {}
        for name in protected:
            out[name] = self._attn_self(q[name], k[name], v[name], num_frames, kinds[name])

        for name in (n for n in x if n not in protected):
            kind = kinds[name]
            if kind == "cross_spatial":
                out[name] = self._attn_self(q[name], k[name], v[name], num_frames, kind)
                continue
            if kind in ("cross_window", "cross_window_first"):
                w = getattr(self, "cross_frame_window", 2)
                first = kind == "cross_window_first"
                F = num_frames
                qf = rearrange(q[name], "(b f) l h d -> b f l h d", f=F)
                kf = rearrange(k[name], "(b f) l h d -> b f l h d", f=F)
                vf = rearrange(v[name], "(b f) l h d -> b f l h d", f=F)
                kp = {pm: rearrange(k[pm], "(b f) l h d -> b f l h d", f=F) for pm in protected}
                vp = {pm: rearrange(v[pm], "(b f) l h d -> b f l h d", f=F) for pm in protected}
                outs = []
                for f in range(F):
                    idx = _win_idx(f, F, w, first)
                    ks = [rearrange(kf[:, idx], "b n l h d -> b (n l) h d")]
                    vs = [rearrange(vf[:, idx], "b n l h d -> b (n l) h d")]
                    for pm in protected:
                        ks.append(rearrange(kp[pm][:, idx], "b n l h d -> b (n l) h d").detach())
                        vs.append(rearrange(vp[pm][:, idx], "b n l h d -> b (n l) h d").detach())
                    outs.append(scaled_dot_product_attention(qf[:, f], torch.cat(ks, 1), torch.cat(vs, 1)))
                out[name] = rearrange(torch.stack(outs, dim=1), "b f l h d -> (b f) l h d")
                continue
            qn = self._fold(q[name], num_frames, kind)
            ks = [self._fold(k[name], num_frames, kind)]
            vs = [self._fold(v[name], num_frames, kind)]
            for pm in protected:
                ks.append(self._fold(k[pm], num_frames, kind).detach())
                vs.append(self._fold(v[pm], num_frames, kind).detach())
            o = scaled_dot_product_attention(qn, torch.cat(ks, dim=1), torch.cat(vs, dim=1))
            out[name] = self._unfold(o, num_frames, kind)

        res = {}
        for name, o in out.items():
            BF, L, C = shapes[name]
            res[name] = self.to_out[name](o.reshape(BF, L, C))
        return res
