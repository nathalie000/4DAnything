"""Stage 2: 4DAnything on <out>/precompute/ -> canonical Gaussians G*, per-frame deformation and placement in <out>/recon/."""
import argparse

from anything4d.pipeline.reconstruct import reconstruct


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="clip folder written by inference/precompute.py")
    ap.add_argument("--workspace", default="checkpoints/sam3d_objscale")
    ap.add_argument("--ss-config", default="anything4d/configs/backbone_ss.json")
    ap.add_argument("--slat-config", default="anything4d/configs/backbone_slat.json")
    ap.add_argument("--ss-ckpt", default="checkpoints/4danything/ss.pt")
    ap.add_argument("--slat-ckpt", default="checkpoints/4danything/slat.pt")
    ap.add_argument("--decoder-ckpt", default="checkpoints/4danything/decoder.pt")
    ap.add_argument("--canonical-frame", type=int, default=0, help="frame whose latent seeds the canonical Gaussians G*")
    ap.add_argument("--pose-smooth-window", type=int, default=5, help="1 disables pose smoothing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-per-frame", action="store_true", help="also save the backbone's per-frame Gaussians")
    a = ap.parse_args()
    reconstruct(a.out, a.workspace, a.ss_config, a.slat_config, a.ss_ckpt, a.slat_ckpt, a.decoder_ckpt,
                canonical_frame=a.canonical_frame, pose_smooth_window=a.pose_smooth_window, seed=a.seed,
                save_per_frame=a.save_per_frame)


if __name__ == "__main__":
    main()
