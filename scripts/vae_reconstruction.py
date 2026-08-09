"""Decode a pretrained VAE's reconstructions and score them against the
originals -- the evidence base for Week 5's resolution decision (A/B/C,
see README "Week 5" section) and for `scripts/vae_sanity.py`'s PSNR bound.

NOTATION: PSNR is computed in the [0,1] image scale (MAX=1.0), NOT the
VAE's internal [-1,1] encoder scale -- `PSNR = 10*log10(MAX^2 / MSE) =
10*log10(1 / MSE)` at MAX=1. This matches how PSNR is normally reported
for 8-bit images (equivalent up to the fixed additive constant from the
0-255 vs 0-1 scale) and is what makes the numbers below comparable to
typical VAE/JPEG PSNR figures reported elsewhere.

Run as: python -m scripts.vae_reconstruction --conditions A B [--n-samples N]
"""
import argparse
import json
import time

import torch
import matplotlib.pyplot as plt

from vae.pretrained import load_vae, encode, decode
from vae.datasets import load_cifar10, load_celeba

CONDITIONS = {
    "A": dict(loader="cifar10", upsample_to=None, label="CIFAR-10 32x32 (native)"),
    "B": dict(loader="cifar10", upsample_to=128, label="CIFAR-10 -> 128x128 (upsampled)"),
    "C": dict(loader="celeba", upsample_to=128, label="CelebA 128x128 (in-domain)"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="VAE reconstruction quality (MSE/PSNR) per resolution condition")
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=["A", "B", "C"])
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--n-show", type=int, default=8, help="how many pairs to visualize")
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--out-prefix", type=str, default="assets/vae_reconstruction")
    return parser.parse_args()


def load_condition_images(cond_key: str, n_samples: int, random_state: int) -> torch.Tensor:
    spec = CONDITIONS[cond_key]
    if spec["loader"] == "cifar10":
        return load_cifar10(n_samples, upsample_to=spec["upsample_to"], random_state=random_state)
    return load_celeba(n_samples, size=spec["upsample_to"], random_state=random_state)


def mse_psnr(original_01: torch.Tensor, recon_01: torch.Tensor):
    """MSE + PSNR, both computed on [0,1]-scale images with MAX=1.0.

    Args:
        original_01, recon_01: shape (N, 3, H, W), values nominally in [0, 1].

    Returns:
        mse: scalar float, mean squared error over all pixels/channels/images.
        psnr: scalar float, 10*log10(1/mse), in dB.
    """
    recon_01 = recon_01.clamp(0.0, 1.0)
    mse = ((original_01 - recon_01) ** 2).mean().item()
    psnr = 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()
    return mse, psnr


def visualize_pairs(original_01, recon_01, n_show, title, out_path):
    n_show = min(n_show, original_01.shape[0])
    recon_01 = recon_01.clamp(0.0, 1.0)
    fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4.2))
    for i in range(n_show):
        axes[0, i].imshow(original_01[i].permute(1, 2, 0).numpy())
        axes[0, i].axis("off")
        axes[1, i].imshow(recon_01[i].permute(1, 2, 0).numpy())
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("original", fontsize=10)
    axes[1, 0].set_ylabel("recon", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_condition(cond_key: str, n_samples: int, n_show: int, random_state: int, out_prefix: str):
    spec = CONDITIONS[cond_key]
    print(f"\n=== condition {cond_key}: {spec['label']} ===")
    try:
        images_01 = load_condition_images(cond_key, n_samples, random_state)
    except Exception as e:
        print(f"  SKIPPED -- data load failed: {type(e).__name__}: {str(e)[:200]}")
        return {"condition": cond_key, "label": spec["label"], "status": "skipped",
                "reason": f"{type(e).__name__}: {str(e)[:200]}"}

    vae = load_vae()
    t0 = time.time()
    latents = encode(vae, images_01, use_mean=True)
    recon_01 = decode(vae, latents)
    elapsed = time.time() - t0

    mse, psnr = mse_psnr(images_01, recon_01)
    print(f"  n={n_samples}  latent shape (per image)={tuple(latents.shape[1:])}"
          f"  MSE={mse:.6f}  PSNR={psnr:.2f} dB  (encode+decode: {elapsed:.1f}s total)")

    out_path = f"{out_prefix}_{cond_key}.png"
    visualize_pairs(images_01, recon_01, n_show, f"condition {cond_key}: {spec['label']} (PSNR={psnr:.2f} dB)", out_path)
    print(f"  saved visualization -> {out_path}")

    return {"condition": cond_key, "label": spec["label"], "status": "ok",
            "n_samples": n_samples, "latent_shape": list(latents.shape[1:]),
            "mse": mse, "psnr_db": psnr, "elapsed_sec": elapsed}


def main():
    args = parse_args()
    results = [run_condition(c, args.n_samples, args.n_show, args.random_state, args.out_prefix)
               for c in args.conditions]

    print("\n=== summary ===")
    print(f"{'condition':<10}{'label':<32}{'latent shape':<16}{'MSE':<12}{'PSNR (dB)':<10}")
    for r in results:
        if r["status"] != "ok":
            print(f"{r['condition']:<10}{r['label']:<32}{'-- skipped: ' + r['reason']:<40}")
            continue
        print(f"{r['condition']:<10}{r['label']:<32}{str(tuple(r['latent_shape'])):<16}"
              f"{r['mse']:<12.6f}{r['psnr_db']:<10.2f}")

    out_json = f"{args.out_prefix}_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {out_json}")


if __name__ == "__main__":
    main()
