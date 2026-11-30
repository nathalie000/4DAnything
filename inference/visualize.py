"""Stage 3: render <out>/recon/ into videos in <out>/videos/ (multi-view, input camera, placed in the scene)."""
import argparse

from anything4d.pipeline.visualize import visualize


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="clip folder with precompute/ and recon/")
    ap.add_argument("--videos", default="multiview,camera,scene", help="comma list of multiview, camera, scene")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--tile", type=int, default=384, help="multiview tile size in pixels")
    a = ap.parse_args()
    visualize(a.out, a.videos.split(","), a.fps, a.tile)


if __name__ == "__main__":
    main()
