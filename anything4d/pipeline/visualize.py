"""Stage 3: render <clip_dir>/recon/ into videos in <clip_dir>/videos/."""
import json
import os

import numpy as np
from PIL import Image

from anything4d.render.videos import camera_view, multiview, scene_videos


def visualize(clip_dir, videos=("multiview", "camera", "scene"), fps=12.0, tile=384):
    P, R, V = (os.path.join(clip_dir, d) for d in ("precompute", "recon", "videos"))
    os.makedirs(V, exist_ok=True)
    names = sorted(os.listdir(os.path.join(P, "frames")))
    frames = [np.asarray(Image.open(os.path.join(P, "frames", n)).convert("RGB")) for n in names]
    lay = json.load(open(os.path.join(R, "layout.json")))["layout"]
    frames = frames[:len(lay)]
    if "multiview" in videos:
        multiview(R, frames, lay, os.path.join(V, "multiview.mp4"), fps, tile); print(f"[visualize] {V}/multiview.mp4", flush=True)
    if "camera" in videos:
        Kpx = np.load(os.path.join(P, "cameras.npz"))["intrinsics"].astype(np.float64)
        camera_view(R, frames, lay, Kpx, os.path.join(V, "camera.mp4"), fps); print(f"[visualize] {V}/camera.mp4", flush=True)
    if "scene" in videos:
        if os.path.exists(os.path.join(P, "scene.npz")):
            scene_videos(R, P, frames, lay, os.path.join(V, "scene"), fps)
            print(f"[visualize] {V}/scene_cam.mp4, {V}/scene_orbit.mp4", flush=True)
        else:
            print("[visualize] no precompute/scene.npz (pointmaps were not from VGGT-Omega): skipping scene videos", flush=True)
