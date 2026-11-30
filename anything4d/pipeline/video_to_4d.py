"""Video-to-4D inference: SAM-3D pipeline with the video SS and SLat flow models swapped in.

Per frame it predicts shape + layout (R,t,s), samples the SLat, decodes Gaussians/meshes in object
space, and places each frame in camera space with the predicted layout.
"""
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from sam3d_objects.pipeline.inference_pipeline import InferencePipeline
from sam3d_objects.pipeline.inference_utils import (
    prune_sparse_structure,
    ROTATION_6D_MEAN,
    ROTATION_6D_STD,
)
from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp

from anything4d.model.build import build_model, partial_warm_start


def _overlay_ckpt(model: torch.nn.Module, path: str, tag: str) -> None:
    """Load a 4DAnything backbone state_dict on top of the SAM 3D Objects weights."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(".freqs")]
    print(f"[{tag}] overlaid {path}: missing={len(missing)} unexpected={len(unexpected)}")


def _share_noise_across_frames(generator, spec: Dict[str, bool]) -> None:
    """One initial ε per clip. Frame-batched draws (SS/layout, (F, ...)): broadcast frame-0's ε.
    Packed SLat draw ((1, ΣN, C), `_frame_sizes` set by sample_slat): every frame gets the same
    stream prefix, mirroring the released per-frame reseed.
    `spec` = {"shape": bool, "layout": bool}; layout streams are the single-token pose draws,
    shape covers the SS latent and the packed SLat."""
    share_shape, share_layout = bool(spec.get("shape")), bool(spec.get("layout"))
    orig = generator._generate_noise_tensor

    def _shared(x_shape, x_device):
        n = orig(x_shape, x_device)
        if n.ndim >= 1 and n.shape[0] > 1:
            is_layout = (n.ndim == 3 and n.shape[1] == 1)
            if not (share_layout if is_layout else share_shape):
                return n
            return n[0:1].expand_as(n).clone()
        sizes = getattr(generator, "_frame_sizes", None)
        if share_shape and sizes and n.ndim == 3 and n.shape[0] == 1 and n.shape[1] == sum(sizes):
            base = n[0, : max(sizes)]
            return torch.cat([base[:s] for s in sizes], dim=0)[None]
        return n

    generator._generate_noise_tensor = _shared
    generator._a4d_share_spec = {"shape": share_shape, "layout": share_layout}


class VideoTo4DPipeline(InferencePipeline):
    """Video-extended SAM-3D inference. Build with `from_pretrained`, run with `run_video`."""

    EMBED_CHUNK = 8

    def embed_condition(self, condition_embedder, *args, **kwargs):
        if condition_embedder is None:
            return None, args, kwargs
        B = next((v.shape[0] for v in list(args) + list(kwargs.values())
                  if torch.is_tensor(v) and v.ndim > 0), None)
        if B is None or B <= self.EMBED_CHUNK:
            return super().embed_condition(condition_embedder, *args, **kwargs)
        outs = []
        for i in range(0, B, self.EMBED_CHUNK):
            sl = lambda v: (v[i:i + self.EMBED_CHUNK]
                            if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == B else v)
            outs.append(condition_embedder(*[sl(v) for v in args],
                                           **{k: sl(v) for k, v in kwargs.items()}))
            torch.cuda.empty_cache()
        if not torch.is_tensor(outs[0]):
            return super().embed_condition(condition_embedder, *args, **kwargs)
        return torch.cat(outs, dim=0), None, None

    @classmethod
    def from_pretrained(
        cls,
        workspace_dir: str,
        ss_model_cfg: Dict[str, Any],
        slat_model_cfg: Dict[str, Any],
        ss_ckpt: Optional[str] = None,
        slat_ckpt: Optional[str] = None,
        warm_start_ss: Optional[str] = None,
        warm_start_slat: Optional[str] = None,
        use_pointmap: bool = False,
        device: str = "cuda",
        pipeline_yaml: str = "pipeline.yaml",
        infer_dtype: Optional[str] = None,
        shared_noise: str = "all",
    ) -> "VideoTo4DPipeline":
        """Load the released SAM-3D pipeline and swap in our video backbones.

        `ss_model_cfg` / `slat_model_cfg` are the `model` blocks of anything4d/configs/backbone_*.json
        (base_yaml + backbone_node + target + overrides). Backbones load the SAM 3D Objects
        `*_generator.ckpt` (`warm_start_*`, default = the cfg's own `warm_start_ckpt`) and are
        then overlaid with the 4DAnything `*_ckpt` when given.
        `shared_noise`: "all" shares the initial noise of shape, layout and SLat across frames
        (our recipe), "layout" only the layout draws, "none" is the released per-frame reseed.
        """
        cfg = OmegaConf.load(os.path.join(workspace_dir, pipeline_yaml))
        cfg.workspace_dir = workspace_dir
        cfg.compile_model = False
        cfg._target_ = "anything4d.pipeline.video_to_4d.VideoTo4DPipeline"
        cfg.device = device
        if infer_dtype:
            cfg.dtype = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}.get(infer_dtype, infer_dtype)
            cfg.shape_model_dtype = cfg.dtype
        cfg.pop("depth_model", None)
        cfg.pop("clip_pointmap_beyond_scale", None)
        if not use_pointmap:
            cfg.ss_preprocessor = cfg.slat_preprocessor

        from hydra.utils import instantiate
        pipe: "VideoTo4DPipeline" = instantiate(cfg, _recursive_=True)
        pipe.use_pointmap = use_pointmap

        ss_model = build_model(ss_model_cfg).to(device).eval()
        slat_model = build_model(slat_model_cfg).to(device).eval()
        ws_ss = warm_start_ss or ss_model_cfg.get("warm_start_ckpt")
        ws_slat = warm_start_slat or slat_model_cfg.get("warm_start_ckpt")
        if ws_ss:
            partial_warm_start(ss_model, ws_ss)
        if ws_slat:
            partial_warm_start(slat_model, ws_slat)
        if ss_ckpt:
            _overlay_ckpt(ss_model, ss_ckpt, tag="ss_flow")
        if slat_ckpt:
            _overlay_ckpt(slat_model, slat_ckpt, tag="slat_flow")

        pipe.models["ss_generator"].reverse_fn.backbone = ss_model
        pipe.models["slat_generator"].reverse_fn.backbone = slat_model
        modes = {"none": {"shape": False, "layout": False},
                 "layout": {"shape": False, "layout": True},
                 "all": {"shape": True, "layout": True}}
        if shared_noise not in modes:
            raise ValueError(f"shared_noise must be one of {list(modes)}, got {shared_noise!r}")
        spec = modes[shared_noise]
        print(f"[shared_noise] {shared_noise}: {spec}", flush=True)
        if spec["shape"] or spec["layout"]:
            _share_noise_across_frames(pipe.models["ss_generator"], spec)
        if spec["shape"]:
            _share_noise_across_frames(pipe.models["slat_generator"], spec)

        if not use_pointmap:
            for emb in pipe.condition_embedders.values():
                if emb is not None and hasattr(emb, "force_drop_modalities"):
                    emb.force_drop_modalities = ["pointmap", "rgb_pointmap"]
        return pipe

    def _batch_inputs(self, images: List[np.ndarray], masks, preprocessor,
                      pointmaps=None) -> Dict[str, torch.Tensor]:
        """Preprocess each frame and stack per key -> (F, ...).

        No `pointmaps`: object-centric preprocess + a zero (force-dropped) pointmap placeholder.
        With `pointmaps` (per-frame (H,W,3) or (3,H,W) cam-space, NaN off-object): run SAM-3D's
        pointmap PreProcessor `_process_image_mask_pointmap_mess`, so the pointmap tokens + `pointmap_scale/shift` come through."""
        if pointmaps is None:
            items = [self.preprocess_image(self.merge_image_and_mask(im, mk), preprocessor)
                     for im, mk in zip(images, masks)]
            batched = {k: torch.cat([it[k] for it in items], dim=0) for k in items[0]}
            F, _, H, W = batched["image"].shape
            zero_pm = torch.zeros(F, 3, H, W, device=self.device)
            batched["pointmap"] = zero_pm
            batched["rgb_pointmap"] = zero_pm
            return batched
        from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import get_mask
        items = []
        for im, mk, pmn in zip(images, masks, pointmaps):
            merged = np.asarray(self.merge_image_and_mask(im, mk))
            pm = torch.as_tensor(np.asarray(pmn), dtype=torch.float32)
            if pm.ndim == 3 and pm.shape[-1] == 3:
                pm = pm.permute(2, 0, 1).contiguous()
            rgba = torch.from_numpy(self.image_to_float(merged)).permute(2, 0, 1).contiguous()
            mask = get_mask(rgba, None, "ALPHA_CHANNEL")
            items.append(preprocessor._process_image_mask_pointmap_mess(rgba[:3], mask, pm))
        return {k: torch.stack([it[k] for it in items]).to(self.device) for k in items[0]}

    def sample_sparse_structure(self, ss_input_dict: dict, num_frames: int = 1,
                                inference_steps=None, use_distillation=False):
        ss_generator = self.models["ss_generator"]
        ss_decoder = self.models["ss_decoder"]
        if use_distillation:
            ss_generator.no_shortcut = False
            ss_generator.reverse_fn.strength = 0
            ss_generator.reverse_fn.strength_pm = 0
        else:
            ss_generator.no_shortcut = True
            ss_generator.reverse_fn.strength = self.ss_cfg_strength
            ss_generator.reverse_fn.strength_pm = self.ss_cfg_strength_pm

        prev_inference_steps = ss_generator.inference_steps
        if inference_steps:
            ss_generator.inference_steps = inference_steps

        image = ss_input_dict["image"]
        bs = image.shape[0]
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.shape_model_dtype):
                backbone = ss_generator.reverse_fn.backbone
                latent_shape_dict = {
                    k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                    for k, v in backbone.latent_mapping.items()
                }
                condition_args, condition_kwargs = self.get_condition_input(
                    self.condition_embedders["ss_condition_embedder"],
                    ss_input_dict, self.ss_condition_input_mapping,
                )
                condition_kwargs["num_frames"] = num_frames
                return_dict = ss_generator(
                    latent_shape_dict, image.device, *condition_args, **condition_kwargs,
                )
                shape_latent = return_dict["shape"]
                ss = ss_decoder(
                    shape_latent.permute(0, 2, 1).contiguous()
                    .view(shape_latent.shape[0], 8, 16, 16, 16)
                )
                coords = torch.argwhere(ss > 0)[:, [0, 2, 3, 4]].int()
                return_dict["coords_original"] = coords
                original_shape = coords.shape
                if self.downsample_ss_dist > 0:
                    pruned = []
                    for b in coords[:, 0].unique():
                        cf = coords[coords[:, 0] == b]
                        pf = prune_sparse_structure(
                            cf, max_neighbor_axes_dist=self.downsample_ss_dist)
                        pruned.append(pf)
                    coords = torch.cat(pruned, 0)
                print(f"[ss] coords {original_shape[0]} -> {coords.shape[0]} (F={num_frames}, full res)")
                return_dict["coords"] = coords
        ss_generator.inference_steps = prev_inference_steps
        return return_dict

    def sample_slat(self, slat_input: dict, coords: torch.Tensor, num_frames: int = 1,
                    framestep: Optional[torch.Tensor] = None,
                    inference_steps=25, use_distillation=False,
                    return_normalized: bool = False):
        image = slat_input["image"]
        DEVICE = image.device
        slat_generator = self.models["slat_generator"]
        latent_shape = (1,) + (coords.shape[0], 8)
        prev_inference_steps = slat_generator.inference_steps
        if inference_steps:
            slat_generator.inference_steps = inference_steps
        if use_distillation:
            slat_generator.no_shortcut = False
            slat_generator.reverse_fn.strength = 0
        else:
            slat_generator.no_shortcut = True
            slat_generator.reverse_fn.strength = self.slat_cfg_strength

        if framestep is None:
            framestep = torch.arange(num_frames, device=DEVICE, dtype=torch.float32).unsqueeze(0)
        fid, cnt = torch.unique_consecutive(coords[:, 0], return_counts=True)
        slat_generator._frame_sizes = cnt.tolist() if num_frames > 1 and len(fid) == num_frames else None
        if (num_frames > 1 and slat_generator._frame_sizes is None
                and getattr(slat_generator, "_a4d_share_spec", {}).get("shape")):
            raise RuntimeError(
                f"shared texture noise requested but per-frame sizes are unavailable: "
                f"num_frames={num_frames} but coords hold {len(fid)} frame-major runs "
                f"(empty or non-contiguous frames). Refusing to run with unshared SLat noise.")
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            with torch.no_grad():
                condition_args, condition_kwargs = self.get_condition_input(
                    self.condition_embedders["slat_condition_embedder"],
                    slat_input, self.slat_condition_input_mapping,
                )
                condition_args += (coords.cpu().numpy(),)
                condition_kwargs.update(num_frames=num_frames, framestep=framestep)
                sampled = slat_generator(latent_shape, DEVICE, *condition_args, **condition_kwargs)
                normalized_slat = sp.SparseTensor(coords=coords, feats=sampled[0]).to(DEVICE)
                slat = normalized_slat * self.slat_std.to(DEVICE) + self.slat_mean.to(DEVICE)
        slat_generator.inference_steps = prev_inference_steps
        return (slat, normalized_slat) if return_normalized else slat

    def decode_slat(self, slat: sp.SparseTensor, formats=("mesh", "gaussian")) -> dict:
        """Decode the SLat FRAME-BY-FRAME : the packed B*F decode overflows spconv's int32
        GEMM for high-voxel objects, so SAM-3D downsamples (decimating dense objects). The decoders
        are per-voxel (no cross-frame mixing), so splitting by `coords[:,0]` is exact and keeps full
        resolution. Reassembles the base format ({fmt: [item per frame]}, frame-ordered)."""
        formats = list(formats)
        coords = slat.coords
        frames = torch.unique(coords[:, 0]).tolist()
        if len(frames) <= 1:
            return super().decode_slat(slat, formats)
        dev = slat.feats.device
        out: Dict[str, list] = {f: [] for f in formats}
        for fr in frames:
            m = coords[:, 0] == fr
            c = coords[m].clone(); c[:, 0] = 0
            sub = sp.SparseTensor(coords=c, feats=slat.feats[m]).to(dev)
            d = super().decode_slat(sub, formats)
            for f in formats:
                out[f].extend(d[f])
        return out

    @staticmethod
    def place_in_camera_space(gaussian, rotation_quat, translation, scale, device):
        """Apply a predicted layout (quat, translation, scale) to an object-space
        Gaussian, returning it in camera space. Mirrors SAM-3D's layout-post-opt
        init (compose_transform + get_gs_transformed)."""
        from pytorch3d.transforms import quaternion_to_matrix
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
        from anything4d.pipeline.gaussian_transform import get_gs_transformed

        Rotation = quaternion_to_matrix(rotation_quat)
        tfm = compose_transform(scale=scale, rotation=Rotation, translation=translation)
        gs_cam, _ = get_gs_transformed(gaussian, tfm, scale[0], device)
        return gs_cam

    @staticmethod
    def place_points_in_camera(points, rotation_quat, translation, scale):
        """Object-space points -> camera space with the same transform as `place_in_camera_space`."""
        from pytorch3d.transforms import quaternion_to_matrix
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

        tfm = compose_transform(scale=scale, rotation=quaternion_to_matrix(rotation_quat),
                                translation=translation)
        return tfm.transform_points(points.to(scale.dtype)[None])[0]

    @torch.no_grad()
    def run_video(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        masks: Optional[List[Union[np.ndarray, Image.Image]]] = None,
        pointmaps: Optional[List[np.ndarray]] = None,
        seed: int = 42,
        num_frames: Optional[int] = None,
        framestep: Optional[torch.Tensor] = None,
        decode_formats: Optional[List[str]] = None,
        place_in_camera: bool = True,
        pose_smooth_window: int = 5,
    ) -> Dict[str, Any]:
        """Run video-to-4D inference on F temporally-ordered frames in one pass.

        `pointmaps` (per-frame cam-space (H,W,3)/(3,H,W)): the SS stream conditions on them and
        `layout` is the full metric (R,t,s); without them layout is rotation-only.
        Returns per-frame lists `gaussian`/`mesh` (object space), `gaussian_cam` (camera space),
        `layout`, plus the packed sampled `slat` that the 4D decoder consumes.
        Poses are smoothed with a centred moving average (`pose_smooth_window=1` disables it).
        """
        F = len(images)
        num_frames = num_frames or F
        if masks is None:
            masks = [None] * F
        formats = list(decode_formats or self.decode_formats)
        use_pm = getattr(self, "use_pointmap", False) and pointmaps is not None

        with self.device:
            ss_input = self._batch_inputs(images, masks, self.ss_preprocessor,
                                          pointmaps=pointmaps if use_pm else None)
            slat_input = self._batch_inputs(images, masks, self.slat_preprocessor)
            torch.manual_seed(seed)

            ss_ret = self.sample_sparse_structure(ss_input, num_frames=num_frames)
            scene = ((ss_input["pointmap_scale"], ss_input["pointmap_shift"])
                     if use_pm and "pointmap_scale" in ss_input else None)
            layout = self._decode_layout(ss_ret, F, scene=scene)

            coords = ss_ret["coords"]
            slat = self.sample_slat(slat_input, coords, num_frames=num_frames, framestep=framestep,
                                    return_normalized=False)
            outputs = self.decode_slat(slat, formats)

            out: Dict[str, Any] = {"coords": coords, "slat": slat}
            for k in ("gaussian", "mesh"):
                if k in outputs:
                    out[k] = outputs[k]
            out["layout"] = layout
            if place_in_camera and "gaussian" in outputs and layout is not None:
                out["gaussian_cam"] = [
                    self.place_in_camera_space(gs, layout[f]["rotation"][None],
                                               layout[f]["translation"][None],
                                               layout[f]["scale"], self.device)
                    for f, gs in enumerate(outputs["gaussian"])]
        from anything4d.pipeline.pose_smoothing import postprocess_poses
        return postprocess_poses(self, out, window=pose_smooth_window, place_in_camera=place_in_camera)

    @staticmethod
    def _decode_layout(ss_ret: Dict[str, Any], F: int, scene=None):
        """Per-frame layout from the model's layout stream.

        With a pointmap `scene` ((scale, shift), each (F,3)) and the model's t/s modalities,
        decode the FULL metric (R,t,s) via SAM-3D's `pose_decoder("ScaleShiftInvariant")` against
        that scene (the inverse of the training layout encoding). Otherwise
        rotation-only: un-normalize `6drotation_normalized` -> R -> quaternion, translation=0,
        scale=1 (the object-centric convention)."""
        from pytorch3d.transforms import matrix_to_quaternion

        key = "6drotation_normalized"
        if key not in ss_ret:
            return None

        if scene is not None and "translation" in ss_ret and "scale" in ss_ret:
            from sam3d_objects.pipeline.inference_utils import pose_decoder
            dec = pose_decoder("ScaleShiftInvariant")
            ss_scale, ss_shift = scene
            dev = ss_ret[key].device
            rot = ss_ret[key].reshape(-1, 6); tr = ss_ret["translation"].reshape(-1, 3)
            sc = ss_ret["scale"].reshape(-1, 3)
            tsc = (ss_ret["translation_scale"].reshape(-1, 1) if "translation_scale" in ss_ret
                   else torch.zeros(rot.shape[0], 1, device=dev))
            out = []
            for f in range(F):
                mod = {"shape": torch.zeros(1, 1, device=dev), "scale": sc[f][None],
                       key: rot[f][None], "translation": tr[f][None],
                       "translation_scale": tsc[f][None]}
                got = dec(mod, scene_scale=ss_scale[f].reshape(3), scene_shift=ss_shift[f].reshape(3))
                out.append({"rotation": got["rotation"].reshape(4),
                            "translation": got["translation"].reshape(3),
                            "scale": got["scale"].reshape(1, 3),
                            "rot6d_token": rot[f], "t_token": tr[f],
                            "s_token": sc[f], "ts_token": tsc[f]})
            return out

        rot_6d = ss_ret[key].reshape(-1, 6)[:F]
        rot_6d = rot_6d * ROTATION_6D_STD.to(rot_6d) + ROTATION_6D_MEAN.to(rot_6d)
        a1, a2 = rot_6d[..., 0:3], rot_6d[..., 3:6]
        b1 = torch.nn.functional.normalize(a1, dim=-1)
        b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        R = torch.stack([b1, b2, b3], dim=-1)
        quat = matrix_to_quaternion(R)
        dev = rot_6d.device
        return [{"rotation": quat[f], "translation": torch.zeros(3, device=dev),
                 "scale": torch.ones(1, 3, device=dev),
                 "rot6d_token": ss_ret[key].reshape(-1, 6)[f],
                 "t_token": torch.zeros(3, device=dev)} for f in range(F)]
