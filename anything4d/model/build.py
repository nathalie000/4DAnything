"""Build the video flow backbones from the SAM 3D Objects yaml and load their weights."""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf



def build_model(model_cfg: Dict[str, Any]) -> torch.nn.Module:
    cfg = OmegaConf.load(model_cfg["base_yaml"])
    node = cfg
    for key in model_cfg["backbone_node"].split("."):
        node = node[key]
    node._target_ = model_cfg["target"]
    for k, v in model_cfg.get("overrides", {}).items():
        node[k] = v
    return instantiate(node, _recursive_=True)


def partial_warm_start(
    model: nn.Module, ckpt_path: str,
    prefix: str = "_base_models.generator.reverse_fn.backbone.",
    verbose: bool = True,
    raw_checkpoint: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    """Load a released `*generator.ckpt` backbone into `model` (strict=False).
    For our inflated-attention models this is 1:1 (0 missing/unexpected).
    Also accepts a raw backbone state_dict (our released ss.pt / slat.pt)."""
    raw = (raw_checkpoint if raw_checkpoint is not None else
           torch.load(ckpt_path, map_location="cpu", weights_only=False))
    raw = raw.get("state_dict", raw)
    sd = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    if not sd:
        sd = raw
    del raw
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("condition_embedder")]
    if verbose:
        print(f"[warm-start] loaded {len(sd)} tensors; "
              f"{len(missing)} missing, {len(unexpected)} unexpected (backbone)")
    return {"loaded": len(sd), "missing": len(missing), "unexpected": len(unexpected)}
