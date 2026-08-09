"""Measure the cached latents' distributional statistics and derive this
dataset's own `scaling_factor` -- Week 5's key deliverable, since Week 6's
diffusion/flow training reads this value directly (see README "Week 5"
section 8).

WHY THIS STEP EXISTS: `vae.config.scaling_factor` (0.18215) is fit to
Stable Diffusion's own training distribution (LAION), not to this
project's data. Feeding un-rescaled (or wrongly-rescaled) latents into a
diffusion/flow model whose noise schedule assumes roughly unit variance
input silently changes the effective SNR at every timestep. This script
measures the actual per-channel and global std of the cached latents and
computes `scaling_factor = 1 / global_std`, so that
`latents * scaling_factor` has global std ~= 1.0.

Run as: python -m scripts.vae_latent_stats [--cache assets/vae_latents_B.pt]
"""
import argparse
import json

import torch

from vae.cache import load_latent_cache, update_cache_metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Latent distribution stats + scaling_factor for a cached latent set")
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--out-config", type=str, default="assets/vae_latent_config.json",
                         help="small JSON config Week 6 can read without touching torch.load on the cache")
    return parser.parse_args()


def main():
    args = parse_args()
    latents, meta = load_latent_cache(args.cache)   # (N, C, H, W), raw/unscaled

    n, c, h, w = latents.shape
    per_channel_mean = latents.mean(dim=(0, 2, 3))          # (C,)
    per_channel_std = latents.std(dim=(0, 2, 3))             # (C,)
    global_mean = latents.mean().item()
    global_std = latents.std().item()

    scaling_factor = 1.0 / global_std
    scaled = latents * scaling_factor
    scaled_global_std = scaled.std().item()
    scaled_per_channel_std = scaled.std(dim=(0, 2, 3))

    sd_scaling_factor = 0.18215
    ratio_to_sd = scaling_factor / sd_scaling_factor

    print(f"cache: {args.cache}  (N={n}, C={c}, H={h}, W={w})")
    print(f"\nper-channel mean : {[f'{v:.4f}' for v in per_channel_mean.tolist()]}")
    print(f"per-channel std  : {[f'{v:.4f}' for v in per_channel_std.tolist()]}")
    print(f"global mean      : {global_mean:.4f}")
    print(f"global std       : {global_std:.4f}")
    print(f"\nscaling_factor = 1/global_std = {scaling_factor:.5f}")
    print(f"this dataset's scaling_factor ({scaling_factor:.5f}) is {ratio_to_sd:.2f}x "
          f"{'smaller' if ratio_to_sd < 1 else 'larger'} than SD's (0.18215) -- SD's was fit to "
          f"LAION, not this data, so some difference is expected; the two turning out close here "
          f"doesn't make reusing SD's value correct, it's a coincidence of this particular dataset/resolution.")
    print(f"\nafter scaling: global std = {scaled_global_std:.4f} (target: 1.0)")
    print(f"after scaling: per-channel std = {[f'{v:.4f}' for v in scaled_per_channel_std.tolist()]}")

    update_cache_metadata(
        args.cache,
        scaling_factor=scaling_factor,
        latent_mean=per_channel_mean.tolist(),
        latent_std=per_channel_std.tolist(),
    )
    print(f"\nwrote scaling_factor/latent_mean/latent_std back into {args.cache}'s metadata")

    config = {
        "cache_path": args.cache,
        "vae_name": meta["vae_name"],
        "resolution": meta["resolution"],
        "latent_shape": meta["latent_shape"],
        "n_samples": meta["n_samples"],
        "scaling_factor": scaling_factor,
        "global_mean": global_mean,
        "global_std": global_std,
        "per_channel_mean": per_channel_mean.tolist(),
        "per_channel_std": per_channel_std.tolist(),
        "sd_scaling_factor": sd_scaling_factor,
        "ratio_to_sd_scaling_factor": ratio_to_sd,
    }
    with open(args.out_config, "w") as f:
        json.dump(config, f, indent=2)
    print(f"saved Week-6-facing config -> {args.out_config}")


if __name__ == "__main__":
    main()
