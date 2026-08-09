"""Optional Week 5 item (1b/2): confounded VQ-f4 vs KL-f8 reconstruction
comparison. See `vae/vq_compare.py`'s module docstring for why this is NOT
a controlled f-only or VQ/KL-only comparison -- three variables change at
once (f, regularization type, training-domain resolution). Results here
answer "how do these two specific checkpoints compare on this data",
nothing more general.

Run as: python -m scripts.vae_vq_vs_kl [--n-samples 64]
"""
import argparse
import json

import torch
import matplotlib.pyplot as plt

from vae.pretrained import load_vae, encode, decode
from vae.vq_compare import load_vq_vae, encode_vq, decode_vq, VQ_DOWNSAMPLE_FACTOR, VQ_LATENT_CHANNELS
from vae.datasets import load_cifar10
from scripts.vae_reconstruction import mse_psnr


def parse_args():
    parser = argparse.ArgumentParser(description="Confounded VQ-f4 vs KL-f8 reconstruction comparison (optional)")
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--random-state", type=int, default=0,
                         help="default 0 matches vae_reconstruction.py's condition-B run, "
                              "for the closest possible apples-to-apples image set")
    parser.add_argument("--out-prefix", type=str, default="assets/vae_vq_vs_kl")
    return parser.parse_args()


def main():
    args = parse_args()
    images_01 = load_cifar10(args.n_samples, upsample_to=128, random_state=args.random_state)

    print("=== KL-f8 (stabilityai/sd-vae-ft-mse) ===")
    vae = load_vae()
    kl_latents = encode(vae, images_01, use_mean=True)
    kl_recon = decode(vae, kl_latents)
    kl_mse, kl_psnr = mse_psnr(images_01, kl_recon)
    print(f"  latent shape: {tuple(kl_latents.shape[1:])} ({kl_latents.shape[1] * kl_latents.shape[2] * kl_latents.shape[3]} elements/image)")
    print(f"  MSE={kl_mse:.6f}  PSNR={kl_psnr:.2f} dB")

    print("\n=== VQ-f4 (CompVis/ldm-celebahq-256, vqvae) ===")
    vq = load_vq_vae()
    vq_latents = encode_vq(vq, images_01)
    vq_recon = decode_vq(vq, vq_latents)
    vq_mse, vq_psnr = mse_psnr(images_01, vq_recon)
    print(f"  latent shape: {tuple(vq_latents.shape[1:])} ({vq_latents.shape[1] * vq_latents.shape[2] * vq_latents.shape[3]} elements/image)")
    print(f"  MSE={vq_mse:.6f}  PSNR={vq_psnr:.2f} dB")

    n_show = min(8, args.n_samples)
    fig, axes = plt.subplots(3, n_show, figsize=(2 * n_show, 6.3))
    for i in range(n_show):
        axes[0, i].imshow(images_01[i].permute(1, 2, 0).numpy()); axes[0, i].axis("off")
        axes[1, i].imshow(kl_recon[i].clamp(0, 1).permute(1, 2, 0).numpy()); axes[1, i].axis("off")
        axes[2, i].imshow(vq_recon[i].clamp(0, 1).permute(1, 2, 0).numpy()); axes[2, i].axis("off")
    axes[0, 0].set_ylabel("original", fontsize=10)
    axes[1, 0].set_ylabel(f"KL-f8\n{kl_psnr:.1f}dB", fontsize=9)
    axes[2, 0].set_ylabel(f"VQ-f4\n{vq_psnr:.1f}dB", fontsize=9)
    fig.suptitle("KL-f8 vs VQ-f4 -- CONFOUNDED comparison (f, regularization, and training-domain\n"
                 "resolution all differ at once -- see vae/vq_compare.py docstring), not a controlled ablation")
    fig.tight_layout()
    out_png = f"{args.out_prefix}.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\nsaved -> {out_png}")

    result = {
        "n_samples": args.n_samples,
        "kl_f8": {"model": "stabilityai/sd-vae-ft-mse", "f": 8,
                  "latent_shape": list(kl_latents.shape[1:]), "mse": kl_mse, "psnr_db": kl_psnr},
        "vq_f4": {"model": "CompVis/ldm-celebahq-256/vqvae", "f": VQ_DOWNSAMPLE_FACTOR,
                  "latent_shape": list(vq_latents.shape[1:]), "mse": vq_mse, "psnr_db": vq_psnr},
        "confounds": ["f (4 vs 8)", "regularization (VQ vs KL)",
                      "training-domain resolution (VQ native 256x256 vs KL-f8's SD mix, both evaluated at 128x128)"],
    }
    out_json = f"{args.out_prefix}_results.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved -> {out_json}")


if __name__ == "__main__":
    main()
