"""Stage 2: precomputed frames, masks and pointmaps -> canonical Gaussians G*, per-frame deformation and placement."""
import json
import os

import numpy as np
import torch
from PIL import Image

from anything4d.io.gaussians import gs_arrays, layout_to_json, save_gaussians


def run_backbone(imgs, msks, pms, workspace, ss_config, slat_config, ss_ckpt, slat_ckpt, seed, pose_smooth_window):
    """Video backbone over the whole clip in one pass: per-frame shape, camera-space layout and packed SLat."""
    from anything4d.pipeline.video_to_4d import VideoTo4DPipeline
    import sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.full_attn  # noqa: F401
    ss_cfg, slat_cfg = json.load(open(ss_config)), json.load(open(slat_config))
    for c in (ss_cfg, slat_cfg):
        c["model"]["warm_start_ckpt"] = c.get("warm_start_ckpt")
    pipe = VideoTo4DPipeline.from_pretrained(
        workspace_dir=workspace, ss_model_cfg=ss_cfg["model"], slat_model_cfg=slat_cfg["model"],
        ss_ckpt=ss_ckpt, slat_ckpt=slat_ckpt, use_pointmap=True, device="cuda", shared_noise="all")
    out = pipe.run_video(imgs, [m.astype(np.uint8) * 255 for m in msks], pointmaps=pms, seed=seed,
                         decode_formats=["gaussian"], pose_smooth_window=pose_smooth_window)
    slat = out["slat"]
    res = {"coords": slat.coords.detach().cpu().numpy(), "feats": slat.feats.detach().float().cpu().numpy(),
           "layout": out["layout"], "gaussian": out["gaussian"]}
    del pipe, out
    torch.cuda.empty_cache()
    return res


def run_decoder(coords, feats, F, workspace, decoder_ckpt, canonical_frame):
    """4D decoder on the packed SLat: G* from the canonical frame, one deformation field per frame."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
    from anything4d.model.decoder4d import build_decoder

    stem = os.path.join(workspace, "slat_decoder_gs")
    cfg = OmegaConf.load(f"{stem}.yaml"); cfg.pop("pretrained_ckpt_path", None)
    base = instantiate(cfg)
    base.load_state_dict(torch.load(f"{stem}.ckpt", map_location="cpu", weights_only=True), strict=True)
    st = torch.load(decoder_ckpt, map_location="cpu", weights_only=False)
    model = build_decoder(base, st.get("args")).cuda().float().eval()
    model.load_state_dict({k: v for k, v in st["model"].items() if not k.startswith("frozen.")}, strict=True)

    def pack(ts):
        cs, fs = [], []
        for b, t in enumerate(ts):
            m = coords[:, 0] == t
            c = coords[m].copy(); c[:, 0] = b; cs.append(c); fs.append(feats[m])
        return sp.SparseTensor(feats=torch.as_tensor(np.concatenate(fs), dtype=torch.float32).cuda(),
                               coords=torch.as_tensor(np.concatenate(cs), dtype=torch.int32).cuda())

    with torch.no_grad():
        torch.manual_seed(0)
        canonical, fields = model(pack([canonical_frame]), pack(list(range(F))))
        frames = [model.gaussians_at_frame(canonical, fields[t]) for t in range(F)]
    return model, canonical, frames, fields


def reconstruct(clip_dir, workspace, ss_config, slat_config, ss_ckpt, slat_ckpt, decoder_ckpt,
                canonical_frame=0, pose_smooth_window=5, seed=42, save_per_frame=False):
    """Reads <clip_dir>/precompute/ and writes <clip_dir>/recon/."""
    from anything4d.pipeline.video_to_4d import VideoTo4DPipeline
    P, R = os.path.join(clip_dir, "precompute"), os.path.join(clip_dir, "recon")
    os.makedirs(R, exist_ok=True)
    names = sorted(os.listdir(os.path.join(P, "frames")))
    imgs = [np.asarray(Image.open(os.path.join(P, "frames", n)).convert("RGB")) for n in names]
    msks = [np.asarray(Image.open(os.path.join(P, "masks", n)).convert("L")) > 127 for n in names]
    pms = list(np.load(os.path.join(P, "pointmaps.npz"))["pointmaps"].astype(np.float32))
    F = len(imgs)
    print(f"[4danything] {F} frames from {P}", flush=True)

    bb = run_backbone(imgs, msks, pms, workspace, ss_config, slat_config, ss_ckpt, slat_ckpt, seed, pose_smooth_window)
    np.savez_compressed(os.path.join(R, "slat.npz"), coords=bb["coords"], feats=bb["feats"], num_frames=np.int64(F))
    layout = bb["layout"]
    json.dump({"frames": names, "layout": layout_to_json(layout)}, open(os.path.join(R, "layout.json"), "w"), indent=1)
    if save_per_frame:
        os.makedirs(os.path.join(R, "per_frame"), exist_ok=True)
        for t, g in enumerate(bb["gaussian"]):
            save_gaussians(g, os.path.join(R, "per_frame", f"{t:04d}"))
    del bb["gaussian"]

    model, canonical, frames, fields = run_decoder(bb["coords"], bb["feats"], F, workspace, decoder_ckpt, canonical_frame)
    save_gaussians(canonical, os.path.join(R, "canonical"))
    obj_dir, cam_dir = os.path.join(R, "object"), os.path.join(R, "camera")
    os.makedirs(obj_dir, exist_ok=True); os.makedirs(cam_dir, exist_ok=True)
    aabb = canonical.aabb.detach().float().cpu().numpy()
    base_xyz = gs_arrays(canonical)["_xyz"].reshape(-1, 3) * aabb[3:] + aabb[:3]
    tracks_obj = np.zeros((F, len(base_xyz), 3), np.float32)
    tracks_cam = np.zeros_like(tracks_obj)
    for t, g in enumerate(frames):
        save_gaussians(g, os.path.join(obj_dir, f"{t:04d}"))
        g_cam = VideoTo4DPipeline.place_in_camera_space(
            g, layout[t]["rotation"][None], layout[t]["translation"][None], layout[t]["scale"], "cuda")
        save_gaussians(g_cam, os.path.join(cam_dir, f"{t:04d}"))
        tracks_obj[t] = g.get_xyz.detach().float().cpu().numpy()
        tracks_cam[t] = g_cam.get_xyz.detach().float().cpu().numpy()
    np.savez_compressed(os.path.join(R, "tracks.npz"), object=tracks_obj, camera=tracks_cam,
                        canonical=base_xyz.astype(np.float32))
    json.dump({"num_frames": F, "frames": names, "seed": seed, "canonical_frame": canonical_frame,
               "precompute": P, "ss_ckpt": ss_ckpt, "slat_ckpt": slat_ckpt,
               "decoder_ckpt": decoder_ckpt, "pose_smooth_window": pose_smooth_window},
              open(os.path.join(R, "meta.json"), "w"), indent=1)
    print(f"[4danything] done -> {R}", flush=True)
