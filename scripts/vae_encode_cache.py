"""Encode a subset of images through the pretrained VAE and cache the
resulting latents to disk, with metadata. Downstream of the resolution
decision (README "Week 5", condition B chosen) and the budget measurement
in `scripts/vae_bench.py`.

MEAN vs SAMPLE decision (spec item 3): this script uses `latent_dist.mean`
(deterministic), not `.sample()`. Reasoning, for the README:
  - `.sample()` draws a fresh Gaussian sample every call, so "the same
    image" would get a different cached latent depending on when it was
    encoded -- caching loses most of its point (reproducibility, and
    avoiding re-running the VAE) if the cached value itself is noisy.
  - Week 6's diffusion/flow training already injects its own noise
    (forward-process q(x_t|x_0) in ddpm/, or the interpolation path in
    flow/) as part of the training objective. Sampling the VAE's posterior
    on top of that adds a second, uncontrolled noise source that isn't
    part of either paper's objective and would need its own ablation to
    even characterize -- out of scope for Week 5.
  - `mean` is also what Stable Diffusion's own training pipeline uses at
    scale for the same reason.

Run as: python -m scripts.vae_encode_cache [--condition B] [--n-samples 5000]
"""
import argparse
import time

import torch
from tqdm import tqdm

from vae.pretrained import load_vae, encode, DOWNSAMPLE_FACTOR, LATENT_CHANNELS
from vae.datasets import load_cifar10, load_celeba
from vae.cache import LatentCacheMeta, save_latent_cache, now_str

CONDITIONS = {
    "A": dict(loader="cifar10", upsample_to=None, resolution=32, label="CIFAR-10 32x32 (native)"),
    "B": dict(loader="cifar10", upsample_to=128, resolution=128, label="CIFAR-10 -> 128x128 (upsampled)"),
    "C": dict(loader="celeba", upsample_to=128, resolution=128, label="CelebA 128x128 (in-domain)"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Encode + cache VAE latents for Week 6")
    parser.add_argument("--condition", choices=list(CONDITIONS), default="B",
                         help="B (CIFAR-10 upsampled to 128x128) is this week's chosen condition -- see README.")
    parser.add_argument("--n-samples", type=int, default=5000,
                         help="default 5000: measured (vae_bench.py) to take ~15min at condition B's "
                              "183ms/image, comfortably inside the 30min/~9814-image budget, and within "
                              "the spec's suggested 2000-10000 range.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="default: assets/vae_latents_<condition>.pt")
    return parser.parse_args()


def main():
    args = parse_args()
    spec = CONDITIONS[args.condition]
    out_path = args.out or f"assets/vae_latents_{args.condition}.pt"

    print(f"condition {args.condition}: {spec['label']}, n_samples={args.n_samples}")
    if spec["loader"] == "cifar10":
        images_01 = load_cifar10(args.n_samples, upsample_to=spec["upsample_to"], random_state=args.random_state)
    else:
        images_01 = load_celeba(args.n_samples, size=spec["upsample_to"], random_state=args.random_state)

    vae = load_vae()

    latents_chunks = []
    t0 = time.time()
    for start in tqdm(range(0, images_01.shape[0], args.batch_size), desc="encoding"):
        batch = images_01[start:start + args.batch_size]
        latents_chunks.append(encode(vae, batch, use_mean=True))
    latents = torch.cat(latents_chunks, dim=0)
    elapsed = time.time() - t0

    expected_hw = spec["resolution"] // DOWNSAMPLE_FACTOR
    assert latents.shape == (args.n_samples, LATENT_CHANNELS, expected_hw, expected_hw), (
        f"unexpected latent shape {tuple(latents.shape)}, expected "
        f"({args.n_samples}, {LATENT_CHANNELS}, {expected_hw}, {expected_hw})"
    )

    meta = LatentCacheMeta(
        resolution=spec["resolution"],
        vae_name="stabilityai/sd-vae-ft-mse",
        latent_shape=list(latents.shape[1:]),
        n_samples=args.n_samples,
        created_at=now_str(),
        dataset=f"{spec['label']} (condition {args.condition})",
        encode_mode="mean",
    )
    save_latent_cache(out_path, latents, meta)

    print(f"encoded {args.n_samples} images in {elapsed:.1f}s ({elapsed / args.n_samples * 1000:.1f}ms/image)")
    print(f"latent shape per sample: {tuple(latents.shape[1:])}")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
