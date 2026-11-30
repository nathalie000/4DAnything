"""Save and load Gaussians and per-frame layouts."""
import json

import numpy as np
import torch

SH_C0 = 0.28209479177387814
_GS_RAW = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")


def gs_arrays(gs):
    return {k: getattr(gs, k).detach().cpu().numpy() for k in _GS_RAW if getattr(gs, k) is not None}


def save_gaussians(gs, stem):
    """Writes <stem>.ply (viewable) and <stem>.npz (raw tensors + init params, reloadable)."""
    gs.save_ply(stem + ".ply")
    np.savez_compressed(stem + ".npz", init_params=json.dumps(gs.init_params), **gs_arrays(gs))


def layout_to_json(layout):
    f = lambda v: np.asarray(torch.as_tensor(v).detach().float().cpu()).reshape(-1).tolist()
    return [{"rotation_wxyz": f(p["rotation"]), "translation": f(p["translation"]), "scale": f(p["scale"])}
            for p in layout]


def load_gaussians(path, min_opacity=0.02):
    """Activated Gaussians from a saved .npz: dict of xyz, scale, wxyz quat, rgb, opacity."""
    g = np.load(path, allow_pickle=True)
    ip = json.loads(str(g["init_params"])); aabb = np.array(ip["aabb"], np.float64)
    xyz = g["_xyz"].astype(np.float64) * aabb[3:] + aabb[:3]
    raw = g["_scaling"].astype(np.float64) + np.log(np.expm1(ip["scaling_bias"]))
    sp = np.logaddexp(0, raw) if ip["scaling_activation"] == "softplus" else np.exp(raw)
    sca = np.sqrt(sp ** 2 + ip["mininum_kernel_size"] ** 2)
    rot = g["_rotation"].astype(np.float64) + np.array([1.0, 0, 0, 0]); rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    rgb = np.clip(0.5 + SH_C0 * g["_features_dc"][:, 0, :3].astype(np.float64), 0, 1)
    ob = ip["opacity_bias"]
    opa = 1 / (1 + np.exp(-(g["_opacity"][:, 0].astype(np.float64) + np.log(ob / (1 - ob)))))
    k = opa > min_opacity
    return {"xyz": xyz[k], "scale": sca[k], "quat": rot[k], "rgb": rgb[k], "opacity": opa[k]}
