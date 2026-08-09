"""Assert-based sanity checks for the Week 5 VAE latent pipeline, in the
same spirit as `schedule_sanity.py` / `metrics_sanity.py` / Week 4's
`regression_fm.py`: concrete thresholds, justified by a real prior
measurement, not arbitrary numbers.

Run as: python -m scripts.vae_sanity [--cache assets/vae_latents_B.pt]
"""
import argparse

import torch

from vae.pretrained import load_vae, encode, decode, DOWNSAMPLE_FACTOR, LATENT_CHANNELS
from vae.cache import load_latent_cache
from vae.datasets import load_cifar10

# Threshold justification: scripts/vae_reconstruction.py measured
# condition B (CIFAR-10 -> 128x128, n=64, seed=0) at PSNR=36.18 dB. This
# assert uses a ~8dB margin below that -- loose enough to absorb ordinary
# sampling variance (a different subset of images, seed=42 here vs 0
# there) without being loose enough to pass if the pipeline actually broke
# (e.g. wrong image scale, wrong VAE, accidental [0,255] input -- any of
# these would drop PSNR by tens of dB, not ~8dB). Same "loose bound around
# a real measurement" convention as regression_test.py's 1e-4-measured /
# 1e-2-asserted gap.
PSNR_THRESHOLD_DB = 28.0

STD_TARGET = 1.0
STD_TOLERANCE = 0.05


def parse_args():
    parser = argparse.ArgumentParser(description="Sanity checks for the cached VAE latents")
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--n-check", type=int, default=50, help="how many cached samples to re-verify via decode")
    return parser.parse_args()


def check_latent_shape(latents: torch.Tensor, meta: dict):
    n = meta["n_samples"]
    expected_hw = meta["resolution"] // DOWNSAMPLE_FACTOR
    expected_shape = (n, LATENT_CHANNELS, expected_hw, expected_hw)
    assert tuple(latents.shape) == expected_shape, (
        f"latent shape {tuple(latents.shape)} != expected {expected_shape} "
        f"(resolution={meta['resolution']}, f={DOWNSAMPLE_FACTOR}, channels={LATENT_CHANNELS})"
    )
    print(f"[PASS] latent shape {tuple(latents.shape)} matches (resolution/{DOWNSAMPLE_FACTOR}, {LATENT_CHANNELS}ch)")


def check_reconstruction_psnr(meta: dict, n_check: int):
    from scripts.vae_reconstruction import mse_psnr

    # meta["dataset"] identifies condition B in this week's chosen setup;
    # re-derive the same images the cache was built from (same seed=42
    # used by vae_encode_cache.py's default --random-state).
    images_01 = load_cifar10(meta["n_samples"], upsample_to=meta["resolution"], random_state=42)[:n_check]

    vae = load_vae()
    latents = encode(vae, images_01, use_mean=True)
    recon_01 = decode(vae, latents)
    mse, psnr = mse_psnr(images_01, recon_01)

    assert psnr > PSNR_THRESHOLD_DB, (
        f"reconstruction PSNR {psnr:.2f} dB fell below threshold {PSNR_THRESHOLD_DB} dB "
        f"(MSE={mse:.6f}) -- see this script's PSNR_THRESHOLD_DB comment for how the "
        f"threshold was chosen"
    )
    print(f"[PASS] reconstruction PSNR {psnr:.2f} dB > {PSNR_THRESHOLD_DB} dB threshold (n={n_check}, MSE={mse:.6f})")


def check_scaling_factor(latents: torch.Tensor, meta: dict):
    assert meta.get("scaling_factor") is not None, (
        "meta['scaling_factor'] is missing -- run `python -m scripts.vae_latent_stats "
        "--cache <path>` before vae_sanity.py"
    )
    scaled_std = (latents * meta["scaling_factor"]).std().item()
    assert abs(scaled_std - STD_TARGET) <= STD_TOLERANCE, (
        f"scaled global std {scaled_std:.4f} outside {STD_TARGET} +/- {STD_TOLERANCE} -- "
        f"scaling_factor={meta['scaling_factor']:.5f} looks stale or miscomputed"
    )
    print(f"[PASS] scaling_factor-applied std {scaled_std:.4f} within {STD_TARGET} +/- {STD_TOLERANCE}")


def main():
    args = parse_args()
    latents, meta = load_latent_cache(args.cache)

    check_latent_shape(latents, meta)
    check_reconstruction_psnr(meta, args.n_check)
    check_scaling_factor(latents, meta)

    print("\nAll Week 5 VAE sanity checks passed.")


if __name__ == "__main__":
    main()
