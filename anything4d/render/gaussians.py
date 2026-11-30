"""Pose Gaussians and render them with gsplat."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

FLIP = np.array([-1.0, -1.0, 1.0])


def qmul(a, b):
    """Hamilton product of wxyz quaternions, broadcasting."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def q_from_matrix(M):
    q = Rot.from_matrix(M).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def layout_matrix(lay):
    """Object -> OpenCV camera for one frame of layout.json: column rotation A, translation b, scale s."""
    q = np.asarray(lay["rotation_wxyz"]); R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    s = float(lay["scale"][0]); t = np.asarray(lay["translation"])
    return np.diag(FLIP) @ R.T, FLIP * t, s


def transform(g, A, b, s=1.0):
    """x -> s * A x + b for the means, A applied to the splat rotations, s to the scales."""
    return {"xyz": (g["xyz"] * s) @ A.T + b, "scale": g["scale"] * s, "quat": qmul(q_from_matrix(A)[None], g["quat"]),
            "rgb": g["rgb"], "opacity": g["opacity"]}


def cat(gs):
    return {k: np.concatenate([g[k] for g in gs]) for k in gs[0]}


def look_at(eye, target, up):
    """OpenCV w2c (x right, y down, z forward) looking from eye at target with `up` pointing up."""
    z = target - eye; z = z / np.linalg.norm(z)
    x = np.cross(z, up); x = x / np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, :3] = np.stack([x, y, z]); M[:3, 3] = -M[:3, :3] @ eye
    return M


def render(g, w2c, K, W, H, bg=(1.0, 1.0, 1.0), mode="RGB", with_alpha=False):
    """gsplat render of one Gaussian set: uint8 HxWx3 (plus float HxW alpha if with_alpha), or (depth, alpha) tensors for ED."""
    from gsplat import rasterization
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")
    out, alpha, _ = rasterization(T(g["xyz"]), T(g["quat"]), T(g["scale"]), T(g["opacity"]), T(g["rgb"]),
                                  T(w2c)[None], T(K)[None], W, H, backgrounds=T(bg)[None] if mode == "RGB" else None,
                                  render_mode=mode, packed=False)
    if mode != "RGB":
        return out[0, ..., 0], alpha[0, ..., 0]
    img = (out[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return (img, alpha[0, ..., 0].cpu().numpy()) if with_alpha else img


def intrinsics(W, H, fov_deg=40.0):
    f = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
