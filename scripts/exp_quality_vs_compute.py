"""Week 6 presentation follow-up: bypass trajectory curvature and measure
the thing straightness is actually a proxy for -- "does fewer sampling
steps still give good image quality?" -- directly, in pixel space, where
latent (1024-dim) and pixel (49152-dim) are no longer dimension-mismatched
(both arms end up as (N,3,128,128) [0,1] images).

Two arms, same S values:
    latent: euler_sample(latent_fm, ..., S) -> denormalize_latents ->
            vae.pretrained.decode -> (N,3,128,128) [0,1]
    pixel:  euler_sample(pixel_fm, ..., S) -> from_vae_output -> (N,3,128,128) [0,1]

Scored against the real CIFAR-10->128x128 (condition B, random_state=42 --
same 5000-image pool this week's latent cache and pixel training both use)
with energy_distance + MMD (metrics/divergence.py, pairwise-distance based,
dimension-agnostic). Fréchet is NOT used here: a 49152x49152 covariance
matrix is ~19GB and not computable.

Wallclock is recorded per arm/S, split into sampling time and (for latent
only) VAE decode time -- decode cost has never been measured standalone in
this project before now.

Usage:
    python -m scripts.exp_quality_vs_compute
    python -m scripts.exp_quality_vs_compute --s-list 1 5 50
"""
import argparse
import json
import time

import numpy as np
import torch

from flow.sampling import euler_sample
from metrics import energy_distance, mmd
from scripts.generate_latent_samples import load_checkpoint
from vae.cache import load_latent_cache
from vae.datasets import load_cifar10
from vae.latent_transform import denormalize_latents
from vae.pretrained import load_vae, decode, from_vae_output

LATENT_CKPT = "assets/flow_latent_scale_and_center_seed0.pth"
PIXEL_CKPT = "assets/flow_pixel_res128_seed0.pth"
CACHE_PATH = "assets/vae_latents_B.pt"
RANDOM_STATE = 42  # same CIFAR-10 subset the latent cache and pixel training both used
RESOLUTION = 128
LATENT_HW = 16

N_GEN = 100
N_REAL = 500
GEN_SEED = 7


def sample_latent_arm(model, meta: dict, mode: str, S: int, n: int):
    torch.manual_seed(GEN_SEED)
    x0 = torch.randn(n, 4 * LATENT_HW * LATENT_HW)
    t0 = time.time()
    with torch.no_grad():
        z_flat = euler_sample(model, x0, S=S)
    sample_dt = time.time() - t0

    z_spatial = z_flat.reshape(n, 4, LATENT_HW, LATENT_HW)
    raw = denormalize_latents(z_spatial, meta, mode=mode)

    vae = load_vae()
    t0 = time.time()
    with torch.no_grad():
        images = decode(vae, raw)
    decode_dt = time.time() - t0
    return images, sample_dt, decode_dt


def sample_pixel_arm(model, S: int, n: int, data_dim: int):
    torch.manual_seed(GEN_SEED)
    x0 = torch.randn(n, data_dim)
    t0 = time.time()
    with torch.no_grad():
        z_flat = euler_sample(model, x0, S=S)
    sample_dt = time.time() - t0
    images_pm1 = z_flat.reshape(n, 3, RESOLUTION, RESOLUTION)
    images = from_vae_output(images_pm1)
    return images, sample_dt


def score(real_flat: np.ndarray, gen_flat: np.ndarray) -> dict:
    return dict(energy=energy_distance(real_flat, gen_flat), mmd=mmd(real_flat, gen_flat))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s-list", type=int, nargs="+", default=[1, 5, 50])
    parser.add_argument("--n-gen", type=int, default=N_GEN)
    parser.add_argument("--n-real", type=int, default=N_REAL)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()
    t_wall_start = time.time()

    print(f"loading real reference: CIFAR-10 -> {RESOLUTION}x{RESOLUTION}, "
          f"n={args.n_real}, random_state={RANDOM_STATE} (same pool as training)")
    real_images = load_cifar10(n_samples=args.n_real, upsample_to=RESOLUTION, random_state=RANDOM_STATE)
    real_flat = real_images.reshape(real_images.shape[0], -1).numpy()

    latent_model, latent_payload = load_checkpoint(LATENT_CKPT)
    _, meta = load_latent_cache(CACHE_PATH, flatten=False)
    latent_mode = latent_payload["mode"]

    pixel_model, pixel_payload = load_checkpoint(PIXEL_CKPT)
    pixel_data_dim = pixel_payload["data_dim"]

    results = []
    for S in args.s_list:
        print(f"\n--- S={S} ---")

        images_lat, sample_dt, decode_dt = sample_latent_arm(latent_model, meta, latent_mode, S, args.n_gen)
        gen_flat = images_lat.reshape(images_lat.shape[0], -1).numpy()
        m = score(real_flat, gen_flat)
        total_lat = sample_dt + decode_dt
        print(f"  [latent] sample={sample_dt:.2f}s decode={decode_dt:.2f}s total={total_lat:.2f}s "
              f"({total_lat/args.n_gen*1000:.1f}ms/img) energy={m['energy']:.4f} mmd={m['mmd']:.6f}")
        results.append(dict(arm="latent", S=S, sample_sec=sample_dt, decode_sec=decode_dt,
                             total_sec=total_lat, sec_per_image=total_lat / args.n_gen, **m))

        images_pix, sample_dt_p = sample_pixel_arm(pixel_model, S, args.n_gen, pixel_data_dim)
        gen_flat_p = images_pix.reshape(images_pix.shape[0], -1).numpy()
        m_p = score(real_flat, gen_flat_p)
        print(f"  [pixel]  sample={sample_dt_p:.2f}s decode=0.00s(none) total={sample_dt_p:.2f}s "
              f"({sample_dt_p/args.n_gen*1000:.1f}ms/img) energy={m_p['energy']:.4f} mmd={m_p['mmd']:.6f}")
        results.append(dict(arm="pixel", S=S, sample_sec=sample_dt_p, decode_sec=0.0,
                             total_sec=sample_dt_p, sec_per_image=sample_dt_p / args.n_gen, **m_p))

    elapsed = time.time() - t_wall_start
    print(f"\nTotal experiment wallclock: {elapsed:.1f}s")

    out = dict(s_list=args.s_list, n_gen=args.n_gen, n_real=args.n_real,
               random_state=RANDOM_STATE, resolution=RESOLUTION, results=results,
               elapsed_sec=elapsed)
    out_path = f"{args.out_dir}/quality_vs_compute_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
