"""Pretrained VAE loading: `stabilityai/sd-vae-ft-mse` via
`diffusers.AutoencoderKL` (f=8 spatial downsampling, KL-regularized,
4 latent channels).

NOTATION:
    Image scale: this VAE's encoder expects input in [-1, 1] (Stable
    Diffusion's convention), NOT the [0, 1] range most image loaders
    produce. `to_vae_input` / `from_vae_output` below are the single
    place that conversion happens -- every other module in `vae/` and
    every `scripts/vae_*.py` script calls through these rather than
    re-deriving the `* 2 - 1` / `* 0.5 + 0.5` affine map, so there is one
    place to check if a reconstruction looks wrong for a scale reason.

    `vae.config.scaling_factor` loads as `0.18215`. This is a constant
    Stable Diffusion fit to *its own* training distribution (LAION, mostly
    natural photos at 512x512) so that the latent's per-channel std lands
    near 1.0 for THAT data -- it is not a property of the VAE weights
    themselves, and re-using it on CIFAR-10/CelebA would silently bake in
    a scale mismatch. This module never reads or applies
    `vae.config.scaling_factor` for that reason; `scripts/vae_latent_stats.py`
    computes the dataset-specific replacement instead (see (c) in this
    week's README section for the measured comparison).

CPU-only: `device="cpu"` and `torch_dtype=torch.float32` always -- this
project runs on an AMD Radeon 860M (no CUDA), and fp16 has no speed
benefit on CPU (large chunks of PyTorch's fp16 op coverage aren't even
implemented for the CPU backend).
"""
from functools import lru_cache

import torch
from diffusers import AutoencoderKL

DEFAULT_MODEL_NAME = "stabilityai/sd-vae-ft-mse"
DOWNSAMPLE_FACTOR = 8   # f=8: latent H,W = input H,W / 8
LATENT_CHANNELS = 4


@lru_cache(maxsize=None)
def load_vae(model_name: str = DEFAULT_MODEL_NAME) -> AutoencoderKL:
    """Load a pretrained AutoencoderKL and cache it for the lifetime of the
    process -- repeated calls with the same `model_name` return the exact
    same module instance (no re-download, no re-materializing weights).
    CPU reloads of this model take several seconds, so anything that calls
    this per-image/per-batch instead of once would dominate runtime.

    Args:
        model_name: HuggingFace Hub repo id. Default is the Week 5 choice,
            `stabilityai/sd-vae-ft-mse` (an EMA-fine-tuned KL-f8 VAE).

    Returns:
        vae: AutoencoderKL in eval mode, on CPU, float32 weights.
    """
    vae = AutoencoderKL.from_pretrained(model_name, torch_dtype=torch.float32)
    vae = vae.to("cpu")
    vae.eval()
    return vae


def to_vae_input(images_01: torch.Tensor) -> torch.Tensor:
    """Convert images from this project's [0, 1] convention to the VAE
    encoder's expected [-1, 1] range.

    Args:
        images_01: shape (N, 3, H, W), values in [0, 1].

    Returns:
        images_pm1: shape (N, 3, H, W), values in [-1, 1].
    """
    return images_01 * 2.0 - 1.0


def from_vae_output(images_pm1: torch.Tensor) -> torch.Tensor:
    """Convert images from the VAE decoder's [-1, 1] output range back to
    this project's [0, 1] convention. Does NOT clamp -- decoder output can
    overshoot slightly past [-1, 1], and callers that need a displayable
    image should clamp explicitly (e.g. for `imshow`/PNG saving) so that
    clamping is visible at the call site rather than silently hidden here.

    Args:
        images_pm1: shape (N, 3, H, W), values nominally in [-1, 1].

    Returns:
        images_01: shape (N, 3, H, W), values nominally in [0, 1].
    """
    return images_pm1 * 0.5 + 0.5


@torch.no_grad()
def encode(vae: AutoencoderKL, images_01: torch.Tensor, *, use_mean: bool = True) -> torch.Tensor:
    """Encode a batch of [0,1] images to raw (unscaled) VAE latents.

    Args:
        vae: a loaded AutoencoderKL (e.g. from `load_vae`).
        images_01: shape (N, 3, H, W), values in [0, 1].
        use_mean: if True, use `latent_dist.mean` (deterministic). If
            False, use `latent_dist.sample()` (stochastic -- draws a fresh
            Gaussian sample every call). See `vae/cache.py`'s module
            docstring for why caching uses `mean` by default.

    Returns:
        latents: shape (N, 4, H/8, W/8), NOT multiplied by any scaling
            factor -- raw VAE output, in the units `scripts/vae_latent_stats.py`
            measures.
    """
    posterior = vae.encode(to_vae_input(images_01)).latent_dist
    return posterior.mean if use_mean else posterior.sample()


@torch.no_grad()
def decode(vae: AutoencoderKL, latents: torch.Tensor) -> torch.Tensor:
    """Decode raw (unscaled) VAE latents back to [0,1] images.

    Args:
        vae: a loaded AutoencoderKL.
        latents: shape (N, 4, H/8, W/8), NOT scaled by any scaling factor
            -- must be the same units `encode()` returns.

    Returns:
        images_01: shape (N, 3, H, W), values nominally in [0, 1]
            (unclamped -- see `from_vae_output`).
    """
    images_pm1 = vae.decode(latents).sample
    return from_vae_output(images_pm1)
