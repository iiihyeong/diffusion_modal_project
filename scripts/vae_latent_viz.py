"""Visualize the 4 latent channels of a few cached samples as individual
grayscale images, next to the original RGB image -- a qualitative look at
what the VAE keeps vs discards, complementing the quantitative PSNR/std
numbers from vae_reconstruction.py / vae_latent_stats.py.

Run as: python -m scripts.vae_latent_viz [--cache assets/vae_latents_B.pt] [--n-show 4]
"""
import argparse

import matplotlib.pyplot as plt

from vae.cache import load_latent_cache
from vae.datasets import load_cifar10, load_celeba

CONDITION_LOADERS = {
    "condition A": lambda n, seed: load_cifar10(n, upsample_to=None, random_state=seed),
    "condition B": lambda n, seed: load_cifar10(n, upsample_to=128, random_state=seed),
    "condition C": lambda n, seed: load_celeba(n, size=128, random_state=seed),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize individual latent channels next to the original image")
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--n-show", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42,
                         help="must match the cache's own encoding random_state so the "
                              "images shown are the ones actually behind these latents")
    parser.add_argument("--out", type=str, default="assets/vae_latent_channels.png")
    return parser.parse_args()


def resolve_loader(dataset_label: str):
    for key, fn in CONDITION_LOADERS.items():
        if key in dataset_label or dataset_label in key:
            return fn
    raise ValueError(f"Don't know how to reload images for dataset label {dataset_label!r}")


def main():
    args = parse_args()
    latents, meta = load_latent_cache(args.cache)   # (N, C, H, W), raw/unscaled
    n_show = min(args.n_show, latents.shape[0])

    loader = resolve_loader(meta["dataset"])
    images_01 = loader(latents.shape[0], args.random_state)[:n_show]

    n_channels = latents.shape[1]
    fig, axes = plt.subplots(n_show, n_channels + 1, figsize=(2 * (n_channels + 1), 2 * n_show))
    if n_show == 1:
        axes = axes[None, :]

    for row in range(n_show):
        axes[row, 0].imshow(images_01[row].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[row, 0].set_ylabel(f"sample {row}", fontsize=9)
        axes[row, 0].set_xticks([]), axes[row, 0].set_yticks([])
        if row == 0:
            axes[row, 0].set_title("original", fontsize=10)
        for ch in range(n_channels):
            axes[row, ch + 1].imshow(latents[row, ch].numpy(), cmap="gray")
            axes[row, ch + 1].set_xticks([]), axes[row, ch + 1].set_yticks([])
            if row == 0:
                axes[row, ch + 1].set_title(f"latent ch{ch}", fontsize=10)

    fig.suptitle(f"latent channels -- {meta['dataset']}, latent shape {tuple(meta['latent_shape'])}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
