"""Optional Week 5 item (1b/2): VQ-f4 vs KL-f8 reconstruction comparison.
NOT part of the required Week 6 pipeline -- `vae/pretrained.py` (KL-f8,
`stabilityai/sd-vae-ft-mse`) remains the VAE Week 6 actually uses. This
module exists only for `scripts/vae_vq_vs_kl.py`'s comparison.

WHY THIS EXISTS (see README "Week 5" (i) for the full writeup): the
original LDM `kl-f4` checkpoint (a KL-regularized, f=4 autoencoder -- the
one that would make an f=4-vs-f=8 comparison a controlled, single-variable
experiment) is only distributed by the original CompVis/LDM authors as a
`.zip` in their own format; no diffusers-format mirror was found. The only
diffusers-loadable f=4 checkpoint located was `CompVis/ldm-celebahq-256`'s
`vqvae` subfolder, which is VQ-regularized, not KL-regularized. Comparing
it against `stabilityai/sd-vae-ft-mse` (KL, f=8) therefore changes THREE
things at once, not one:
    1. f (spatial compression): 4 vs 8
    2. regularization: VQ (vector-quantized codebook) vs KL (continuous, KL-penalized)
    3. training-domain resolution: this VQ checkpoint was trained at 256x256
       (`sample_size=256` in its config); the KL-f8 checkpoint's SD training
       mix skews toward 512x512. Both are being evaluated here at 128x128 --
       out-of-domain for both, but not by the same amount.
Any PSNR/MSE gap measured here reflects some unknown mixture of these three
effects, NOT a clean "VQ vs KL" or "f=4 vs f=8" answer. This is reported as
a confounded comparison, not a controlled one -- see the spec's own
option (b) framing.

NOTATION: same [0,1]/[-1,1] image-scale convention as vae/pretrained.py.
`encode_vq`/`decode_vq` return/accept the PRE-quantization continuous
features (`VQModel.encode(x).latents`, before the codebook lookup) --
`decode_vq` runs them through the codebook internally (`VQModel.decode`'s
default `force_not_quantize=False`), matching how this checkpoint was
actually trained/intended to be used.
"""
from functools import lru_cache

import torch
from diffusers import VQModel

from vae.pretrained import to_vae_input, from_vae_output

DEFAULT_VQ_MODEL_NAME = "CompVis/ldm-celebahq-256"
DEFAULT_VQ_SUBFOLDER = "vqvae"
VQ_DOWNSAMPLE_FACTOR = 4     # confirmed via vq.config: 3 down_block_types -> 2 downsamples -> f=4
VQ_LATENT_CHANNELS = 3       # confirmed via vq.config.latent_channels


@lru_cache(maxsize=None)
def load_vq_vae(model_name: str = DEFAULT_VQ_MODEL_NAME, subfolder: str = DEFAULT_VQ_SUBFOLDER) -> VQModel:
    """Load the VQ-f4 checkpoint used for this optional comparison, cached
    for the process lifetime (see vae.pretrained.load_vae's docstring for
    why -- same reasoning, CPU reloads are slow).
    """
    vq = VQModel.from_pretrained(model_name, subfolder=subfolder, torch_dtype=torch.float32)
    vq = vq.to("cpu")
    vq.eval()
    return vq


@torch.no_grad()
def encode_vq(vq: VQModel, images_01: torch.Tensor) -> torch.Tensor:
    """Encode [0,1] images to VQModel's pre-quantization continuous
    features. Args/returns mirror vae.pretrained.encode's shape convention
    (batch-first), except the channel/spatial dims follow this VQ model's
    own f=4/3-channel geometry, not KL-f8's f=8/4-channel one.
    """
    return vq.encode(to_vae_input(images_01)).latents


@torch.no_grad()
def decode_vq(vq: VQModel, latents: torch.Tensor) -> torch.Tensor:
    """Decode pre-quantization features back to a [0,1] image, quantizing
    through the codebook internally (matches training-time behavior)."""
    images_pm1 = vq.decode(latents).sample
    return from_vae_output(images_pm1)
