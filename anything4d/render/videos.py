"""Result videos: multi-view canonical + deformation, input-camera view, and the object placed in the scene."""
import os

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageDraw

from anything4d.io.gaussians import load_gaussians
from anything4d.render.gaussians import cat, intrinsics, layout_matrix, look_at, render, transform


def writer(path, W, H, fps):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec="libx264", quality=None, macro_block_size=2,
                                    output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart", "-pix_fmt", "yuv420p"])
    w.send(None)
    return w


def label(img, text):
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), text, fill=(60, 60, 60)); return np.asarray(im)


def fit(img, W, H):
    """Letterbox an image into W x H on white."""
    im = Image.fromarray(img); s = min(W / im.width, H / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (W, H), (255, 255, 255)); out.paste(im, ((W - im.width) // 2, (H - im.height) // 2)); return np.asarray(out)


def rotate(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def multiview(R, frames, lay, out, fps, tile, n_views=4):
    """Rows: canonical G*, deformed object at frame t; columns: input + n_views azimuths about the input camera's up axis."""
    can = load_gaussians(os.path.join(R, "canonical.npz"))
    A0, _, _ = layout_matrix(lay[0])
    fwd, up = A0.T @ np.array([0, 0, 1.0]), A0.T @ np.array([0, -1.0, 0])
    c = np.median(can["xyz"], 0); K = intrinsics(tile, tile, 40.0); d = 2.2
    views = [look_at(c - d * rotate(fwd, up, 2 * np.pi * j / n_views), c, up) for j in range(n_views)]
    W, H = tile * (n_views + 1), tile * 2
    w = writer(out, W, H, fps)
    top = [label(render(can, v, K, tile, tile), f"canonical G*  {360 * j // n_views} deg") for j, v in enumerate(views)]
    for t, fr in enumerate(frames):
        g = load_gaussians(os.path.join(R, "object", f"{t:04d}.npz"))
        bot = [label(render(g, v, K, tile, tile), f"frame {t}  {360 * j // n_views} deg") for j, v in enumerate(views)]
        img = np.concatenate([np.concatenate([fit(fr, tile, tile)] + top, 1),
                              np.concatenate([np.full((tile, tile, 3), 255, np.uint8)] + bot, 1)], 0)
        w.send(np.ascontiguousarray(img))
    w.close()


def camera_view(R, frames, lay, Kpx, out, fps):
    """Input | object rendered in the input camera (white) | the same render over the input."""
    H, W = frames[0].shape[:2]
    w = writer(out, W * 3, H, fps)
    for t, fr in enumerate(frames):
        A, b, s = layout_matrix(lay[t])
        img, al = render(transform(load_gaussians(os.path.join(R, "object", f"{t:04d}.npz")), A, b, s), np.eye(4), Kpx[t], W, H, with_alpha=True)
        over = (img * al[..., None] + fr * (1 - al[..., None])).astype(np.uint8)
        w.send(np.ascontiguousarray(np.concatenate([fr, img, over], 1)))
    w.close()


def scene_videos(R, P, frames, lay, out_prefix, fps, width=1280, loops=2, orbit_deg=30.0, scene_scale=0.0012,
                 conf_min=1.0, depth_max_pct=97.0, mask_dilate=9, max_scene=3_000_000, inset_frac=0.3):
    """The object placed in the VGGT-Omega scene, expressed in frame 0's camera: input-camera follow and an orbit."""
    import cv2
    z = np.load(os.path.join(P, "scene.npz"))
    world, conf, colors, msk = z["world_points"], z["conf"], z["colors"].astype(np.float32), z["object_mask"]
    c2w, depth = z["cam_c2w"].astype(np.float64), z["depth"]
    k = 2.0 / float(np.median(depth[np.isfinite(depth) & (depth > 0)]))
    w2c0 = np.linalg.inv(c2w[0]); F = len(frames)
    objs = []
    for t in range(F):
        A, b, s = layout_matrix(lay[t]); g = transform(load_gaussians(os.path.join(R, "object", f"{t:04d}.npz")), A, b, s)
        M = w2c0 @ c2w[t]; g = transform(g, M[:3, :3], M[:3, 3])
        objs.append({**g, "xyz": g["xyz"] * k, "scale": g["scale"] * k})
    xyz, col = [], []
    for f in range(depth.shape[0]):
        hole = cv2.dilate(msk[f].astype(np.uint8), np.ones((mask_dilate,) * 2, np.uint8)) > 0
        dmax = np.percentile(depth[f][np.isfinite(depth[f])], depth_max_pct)
        ok = np.isfinite(world[f]).all(-1) & (conf[f] >= conf_min) & ~hole & (depth[f] > 1e-4) & (depth[f] <= dmax)
        xyz.append(world[f][ok]); col.append(colors[f][ok])
    xyz = (np.concatenate(xyz).astype(np.float64) @ w2c0[:3, :3].T + w2c0[:3, 3]) * k; col = np.concatenate(col)
    perm = np.random.default_rng(0).permutation(len(xyz))[:max_scene]; xyz, col = xyz[perm], col[perm]
    scene = {"xyz": xyz, "scale": np.full((len(xyz), 3), scene_scale), "quat": np.tile([1.0, 0, 0, 0], (len(xyz), 1)),
             "rgb": col, "opacity": np.full(len(xyz), 0.95)}

    K0 = z["intrinsics_px"][0].astype(np.float64); Hs, Ws = depth.shape[1:]
    W = width; H = int(round(W * Hs / Ws / 2)) * 2; K = K0.copy(); K[:2] *= W / Ws
    cen = np.stack([np.median(o["xyz"], 0) for o in objs])
    kk = max(1, F // 4) | 1; pad = np.pad(cen, ((kk // 2, kk // 2), (0, 0)), mode="edge")
    track = np.stack([pad[i:i + kk].mean(0) for i in range(F)])
    iw = int(W * inset_frac); ih = int(round(iw * frames[0].shape[0] / frames[0].shape[1]))
    if ih > 0.45 * H: ih = int(0.45 * H); iw = int(round(ih * frames[0].shape[1] / frames[0].shape[0]))
    ins = [np.asarray(Image.fromarray(f).resize((iw, ih), Image.LANCZOS)) for f in frames]
    dev = "cuda"; T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
    sm = T(scene["xyz"])

    def cull(o, view, so):
        ed, al = render(o, view, K, W, H, mode="ED")
        a_ = al; d = torch.where(a_ > 0.05, ed, torch.full_like(a_, 1e9))
        r = max(3, W // 100) | 1; a_ = Fn.max_pool2d(a_[None, None], r, 1, r // 2)[0, 0]; d = -Fn.max_pool2d(-d[None, None], r, 1, r // 2)[0, 0]
        Vt = T(view); X = sm @ Vt[:3, :3].T + Vt[:3, 3]; zz = X[:, 2]
        uv = X[:, :2] / zz.clamp(min=1e-6)[:, None] * T(K[[0, 1], [0, 1]]) + T(K[:2, 2])
        u = uv[:, 0].round().long(); v = uv[:, 1].round().long(); ok = (zz > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u = u.clamp(0, W - 1); v = v.clamp(0, H - 1); a0 = al[v, u]; d0 = ed[v, u]
        hide = ok & (((a_[v, u] > 0.3) & (zz < 0.97 * d[v, u])) | ((a0 > 0.3) & (zz < 1.1 * d0)))
        return torch.where(hide, torch.zeros_like(so), so)

    def frame(t, view, near=0.0):
        so = T(scene["opacity"])
        if near > 0: Vt = T(view); so = torch.where(sm @ Vt[2, :3] + Vt[2, 3] < near, torch.zeros_like(so), so)
        so = cull(objs[t], view, so)
        img = render(cat([{**scene, "opacity": so.cpu().numpy()}, objs[t]]), view, K, W, H)
        im = ins[t]; bw = max(2, W // 400); g = W // 60
        img[g - bw:g + im.shape[0] + bw, g - bw:g + im.shape[1] + bw] = 255; img[g:g + im.shape[0], g:g + im.shape[1]] = im
        return img

    def cam_view(t):
        M = w2c0 @ c2w[t]; M[:3, 3] *= k; return np.linalg.inv(M)

    for tag in ("cam", "orbit"):
        w = writer(f"{out_prefix}_{tag}.mp4", W, H, fps); N = F if tag == "cam" else F * loops
        for i in range(N):
            t = i % F
            if tag == "cam":
                view, near = cam_view(t), 0.0
            else:
                ang = np.radians(orbit_deg) * np.sin(2 * np.pi * i / N); pivot = track[t]
                v = np.linalg.inv(cam_view(t))[:3, 3] - pivot; ca, sa = np.cos(ang), np.sin(ang); r = np.linalg.norm(v)
                v = np.array([ca * v[0] + sa * v[2], v[1], -sa * v[0] + ca * v[2]])
                eye = pivot + v + r * np.array([0, -0.25 * (1 - ca) - 0.12, 0])
                view, near = look_at(eye, pivot, np.array([0, -1.0, 0])), 0.6 * np.linalg.norm(eye - pivot)
            w.send(np.ascontiguousarray(frame(t, view, near)))
        w.close()
