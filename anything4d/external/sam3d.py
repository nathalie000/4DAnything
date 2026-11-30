"""SAM 3D Objects submodule (third_party/sam-3d-objects): import path, runtime defaults and a kaolin stand-in."""
import os
import sys
import types
from pathlib import Path

SAM3D_DIR = Path(__file__).resolve().parents[2] / "third_party" / "sam-3d-objects"

os.environ.setdefault("LIDRA_SKIP_INIT", "1")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
if str(SAM3D_DIR) not in sys.path:
    sys.path.insert(0, str(SAM3D_DIR))


def _kaolin_stub():
    """FlexiCubes imports kaolin only for check_tensor; provide it so kaolin need not be installed."""
    import torch

    def check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
        ok = isinstance(tensor, torch.Tensor)
        if ok and shape is not None:
            ok = len(tensor.shape) == len(shape) and all(s is None or int(s) == int(t) for s, t in zip(shape, tensor.shape))
        if ok and dtype is not None:
            ok = tensor.dtype == dtype
        if ok and device is not None:
            ok = str(tensor.device) == str(device) or tensor.device.type == str(device)
        if not ok and throw:
            raise ValueError(f"tensor should be a tensor of shape {shape}, dtype {dtype}, device {device}")
        return ok

    k, u, t = (types.ModuleType(n) for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"))
    t.check_tensor, u.testing, k.utils = check_tensor, t, u
    sys.modules.update({"kaolin": k, "kaolin.utils": u, "kaolin.utils.testing": t})


try:
    import kaolin.utils.testing  # noqa: F401
except Exception:
    _kaolin_stub()
