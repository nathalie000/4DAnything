"""Post-hoc pose smoothing: centred moving average over the per-frame layout (Lift4D's recipe)."""
import numpy as np
import torch


def moving_average(arr, w):
    """Centred moving average with antisymmetric padding, as in Lift4D."""
    pad = w // 2
    head = 2.0 * arr[0] - arr[1:pad + 1][::-1]
    tail = 2.0 * arr[-1] - arr[-pad - 1:-1][::-1]
    ext = np.concatenate([head, arr, tail], axis=0)
    ker = np.ones(w) / w
    return np.stack([np.convolve(ext[:, d], ker, mode="valid") for d in range(arr.shape[1])], axis=1)


def smooth_trajectory(S, T, Q, w):
    """S (F,3) positive scale, T (F,3), Q (F,4) unit quaternions -> smoothed copies."""
    Q = Q.copy()
    for i in range(1, len(Q)):
        if (Q[i] * Q[i - 1]).sum() < 0:
            Q[i] = -Q[i]
    S_s = np.exp(moving_average(np.log(S), w))
    T_s = moving_average(T, w)
    Q_s = moving_average(Q, w)
    Q_s /= np.linalg.norm(Q_s, axis=1, keepdims=True) + 1e-12
    return S_s, T_s, Q_s


def smoothing_window(frame_count, window=5):
    window = int(window)
    if window < 2 or frame_count < 3:
        return 1
    if window % 2 == 0:
        raise ValueError("Pose smoothing needs an odd window, or 1 to disable it")
    return min(window, frame_count if frame_count % 2 else frame_count - 1)


def smooth_layout(layout, window=5):
    """Return smoothed copies of the per-frame poses; the raw predictions are left intact."""
    w = smoothing_window(len(layout), window)
    if w == 1:
        return layout

    def array(value):
        return value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

    S = np.stack([array(p["scale"]).reshape(3) for p in layout]).astype(np.float64)
    T = np.stack([array(p["translation"]).reshape(3) for p in layout]).astype(np.float64)
    Q = np.stack([array(p["rotation"]).reshape(4) for p in layout]).astype(np.float64)
    S, T, Q = smooth_trajectory(S, T, Q, w)
    result = []
    for i, pose in enumerate(layout):
        new = dict(pose)
        for key, values in (("scale", S), ("translation", T), ("rotation", Q)):
            original = pose[key]
            value = values[i].reshape(original.shape)
            new[key] = (torch.as_tensor(value, device=original.device, dtype=original.dtype)
                        if torch.is_tensor(original) else value.astype(original.dtype))
        result.append(new)
    return result


def postprocess_poses(pipeline, output, *, window=5, place_in_camera=True):
    """Smooth the layout after inference and re-place the camera-space Gaussians."""
    raw = output.get("layout")
    if raw is None or smoothing_window(len(raw), window) == 1:
        return output
    smoothed = smooth_layout(raw, window)
    output["layout_raw"] = raw
    output["layout"] = smoothed
    output["pose_smoothing"] = {"window": smoothing_window(len(raw), window),
                                "method": "centred moving average"}
    if place_in_camera and output.get("gaussian"):
        output["gaussian_cam"] = [pipeline.place_in_camera_space(
            gaussian, pose["rotation"][None], pose["translation"][None], pose["scale"], pipeline.device)
            for gaussian, pose in zip(output["gaussian"], smoothed)]
    return output
