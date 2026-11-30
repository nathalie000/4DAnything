"""Read input frames (video file or image folder) and binary masks."""
import os

import numpy as np
from PIL import Image

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _resize_long(im, long_side):
    if long_side <= 0:
        return im
    s = long_side / max(im.size)
    return im.resize((round(im.width * s / 2) * 2, round(im.height * s / 2) * 2), Image.LANCZOS)


def load_frames(path, num_frames=0, stride=1, long_side=854):
    """Frames from a video file or an image folder: every `stride`-th frame, first `num_frames` (0 = all)."""
    if path.lower().endswith(VIDEO_EXT):
        import imageio.v2 as imageio
        rd = imageio.get_reader(path, "ffmpeg")
        ims = [Image.fromarray(f) for i, f in enumerate(rd) if i % stride == 0]
        names = [f"{i:04d}.png" for i in range(len(ims))]
    else:
        names = sorted(f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXT))[::stride]
        ims = [Image.open(os.path.join(path, f)) for f in names]
    if num_frames > 0:
        ims, names = ims[:num_frames], names[:num_frames]
    return [_resize_long(im.convert("RGB"), long_side) for im in ims], names


def load_masks(path, names, size):
    """Binary masks from a folder, paired with the frames by sorted filename."""
    ms = sorted(f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXT))
    assert len(ms) >= len(names), f"{path}: {len(ms)} masks for {len(names)} frames"
    return [np.asarray(Image.open(os.path.join(path, f)).convert("L").resize(size, Image.NEAREST)) > 127 for f in ms[:len(names)]]
