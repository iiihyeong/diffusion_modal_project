"""Supplementary visualization (not a Phase 1/2 deliverable): save the
denormalize-applied vs denormalize-skipped decoded images side by side, to
make Phase 1 sanity check 5's "inverse transform has a real effect"
(mean|diff| ~= 0.30) visible rather than just a scalar. Same mechanism as
scripts/latent_fm_sanity.py's check_generated_and_decoded (same seed -> same
sampled latent, only the denormalize step differs) but using a real trained
checkpoint at full sample quality (S=50, matching scripts/generate_latent_samples.py's
default) instead of the sanity check's S=20 smoke setting.

Usage:
    python -m scripts.viz_inverse_transform_effect --ckpt assets/flow_latent_scale_and_center_seed0.pth
"""
import argparse

import torch
import torchvision.utils as vutils

from vae.cache import load_latent_cache
from scripts.generate_latent_samples import load_checkpoint, generate_and_decode


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default="assets/flow_latent_scale_and_center_seed0.pth")
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()
    model, payload = load_checkpoint(args.ckpt)
    _, meta = load_latent_cache(args.cache, flatten=False)
    mode = payload["mode"]

    images_with, _ = generate_and_decode(model, meta, mode, n=args.n, S=args.steps,
                                          seed=args.seed, apply_denormalize=True)
    images_without, _ = generate_and_decode(model, meta, mode, n=args.n, S=args.steps,
                                             seed=args.seed, apply_denormalize=False)

    diff = (images_with - images_without).abs().mean().item()
    print(f"mean|with_denorm - without_denorm| = {diff:.4f}  (mode={mode}, n={args.n}, S={args.steps})")

    nrow = int(args.n ** 0.5) or 1
    grid_with = vutils.make_grid(images_with.clamp(0, 1), nrow=nrow)
    grid_without = vutils.make_grid(images_without.clamp(0, 1), nrow=nrow)

    tag = f"{mode}_seed{args.seed}"
    path_with = f"{args.out_dir}/inverse_transform_WITH_{tag}.png"
    path_without = f"{args.out_dir}/inverse_transform_WITHOUT_{tag}.png"
    vutils.save_image(grid_with, path_with)
    vutils.save_image(grid_without, path_without)
    print(f"saved {path_with}")
    print(f"saved {path_without}")

    # stacked side-by-side (top: correct/with denorm, bottom: skipped/without),
    # with a thin black separator row, for a single drop-in slide image
    sep = torch.zeros(3, 8, grid_with.shape[-1])
    combined = torch.cat([grid_with, sep, grid_without], dim=1)
    path_combined = f"{args.out_dir}/inverse_transform_comparison_{tag}.png"
    vutils.save_image(combined, path_combined)
    print(f"saved {path_combined} (top=WITH denormalize [correct], bottom=WITHOUT [bug])")


if __name__ == "__main__":
    main()
