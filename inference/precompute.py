"""Stage 1: video -> object masks, pointmaps and camera poses in <out>/precompute/."""
import argparse
import os

from anything4d.pipeline.precompute import precompute


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="video file or folder of frames")
    ap.add_argument("--out", default=None, help="clip folder (default: outputs/<input name>)")
    ap.add_argument("--prompt", default=None, help="text naming the object (Grounding-DINO); default: the most salient object")
    ap.add_argument("--box", default=None, help="x0,y0,x1,y1 pixel box around the object")
    ap.add_argument("--point", action="append", default=None, help="x,y pixel click on the object (repeatable)")
    ap.add_argument("--prompt-frame", type=int, default=None, help="frame the prompt refers to (default: middle frame)")
    ap.add_argument("--masks", default=None, help="folder of your own binary masks; skips segmentation")
    ap.add_argument("--pointmap-model", default="vggt_omega", choices=["vggt_omega", "moge"])
    ap.add_argument("--pointmaps", default=None, help=".npz with pointmaps (N,3,h,w), normalized intrinsics (N,3,3), optional cam_c2w")
    ap.add_argument("--num-frames", type=int, default=0, help="keep the first N frames (0 = all)")
    ap.add_argument("--stride", type=int, default=1, help="keep every N-th frame")
    ap.add_argument("--long-side", type=int, default=854, help="resize frames to this long side")
    ap.add_argument("--workspace", default="checkpoints/sam3d_objscale", help="SAM 3D Objects workspace (MoGe only)")
    a = ap.parse_args()
    precompute(
        a.input, a.out or os.path.join("outputs", os.path.splitext(os.path.basename(os.path.normpath(a.input)))[0]),
        prompt=a.prompt, box=[float(v) for v in a.box.split(",")] if a.box else None,
        points=[tuple(float(v) for v in p.split(",")) for p in a.point] if a.point else None,
        prompt_frame=a.prompt_frame, masks=a.masks, pointmap_model=a.pointmap_model, pointmaps=a.pointmaps,
        num_frames=a.num_frames, stride=a.stride, long_side=a.long_side, workspace=a.workspace)


if __name__ == "__main__":
    main()
