"""Stage 1: video -> frames, object masks, pointmaps and camera poses."""
import json
import os

import numpy as np
import torch
from PIL import Image

from anything4d.io.video_input import load_frames, load_masks
from anything4d.preprocessing.pointmaps import moge_pointmaps, vggt_omega_pointmaps
from anything4d.preprocessing.segmentation import predict_masks


def precompute(input, clip_dir, prompt=None, box=None, points=None, prompt_frame=None, masks=None,
               pointmap_model="vggt_omega", pointmaps=None, num_frames=0, stride=1, long_side=854,
               workspace="checkpoints/sam3d_objscale"):
    """Writes <clip_dir>/precompute/: frames/, masks/, pointmaps.npz, cameras.npz, scene.npz (VGGT-Omega only)."""
    P = os.path.join(clip_dir, "precompute")
    os.makedirs(os.path.join(P, "frames"), exist_ok=True)

    ims, _ = load_frames(input, num_frames, stride, long_side)
    names = [f"{t:04d}.png" for t in range(len(ims))]
    for n, im in zip(names, ims):
        im.save(os.path.join(P, "frames", n))
    print(f"[precompute] {len(ims)} frames {ims[0].size[0]}x{ims[0].size[1]} -> {P}/frames", flush=True)

    if masks:
        msks, info = load_masks(masks, names, ims[0].size), {"source": masks}
    else:
        msks, info = predict_masks(ims, prompt, box, points, prompt_frame)
    os.makedirs(os.path.join(P, "masks"), exist_ok=True)
    for n, m in zip(names, msks):
        Image.fromarray(m.astype(np.uint8) * 255).save(os.path.join(P, "masks", n))
    print(f"[precompute] masks {info} -> {P}/masks", flush=True)

    H, W = ims[0].size[1], ims[0].size[0]
    c2w = np.tile(np.eye(4, dtype=np.float32), (len(ims), 1, 1))
    if pointmaps:
        z = np.load(pointmaps)
        idx = np.arange(len(ims)) * stride
        pms, Ks = z["pointmaps"].astype(np.float32)[idx], z["intrinsics"].astype(np.float32)[idx]
        src = pointmaps
        if "cam_c2w" in z:
            c2w = z["cam_c2w"].astype(np.float32)[idx]
    elif pointmap_model == "vggt_omega":
        pms, Ks, scene = vggt_omega_pointmaps(ims)
        np.savez_compressed(os.path.join(P, "scene.npz"), object_mask=np.stack(
            [np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(tuple(scene["proc_hw"][::-1]), Image.NEAREST)) > 127
             for m in msks]), **scene)
        pms, Ks, src, c2w = np.stack(pms), np.stack(Ks), "vggt_omega", scene["cam_c2w"].astype(np.float32)
    else:
        pms, Ks = moge_pointmaps(workspace, ims, msks)
        pms, Ks, src = np.stack(pms), np.stack(Ks), "moge"
    if pms.shape[-2:] != (H, W):
        pms = torch.nn.functional.interpolate(torch.from_numpy(np.ascontiguousarray(pms)), size=(H, W), mode="nearest").numpy()
    np.savez_compressed(os.path.join(P, "pointmaps.npz"), pointmaps=pms.astype(np.float32), intrinsics=np.asarray(Ks, np.float32))
    Kpx = np.asarray(Ks, np.float32).copy(); Kpx[:, 0] *= W; Kpx[:, 1] *= H
    np.savez_compressed(os.path.join(P, "cameras.npz"), intrinsics=Kpx, cam_c2w=c2w, image_size=np.array([W, H]))
    json.dump({"input": input, "num_frames": len(ims), "stride": stride, "size": [W, H], "masks": info,
               "pointmaps": src}, open(os.path.join(P, "precompute.json"), "w"), indent=1, default=str)
    print(f"[precompute] pointmaps + cameras ({src}) -> {P}/pointmaps.npz, {P}/cameras.npz", flush=True)
