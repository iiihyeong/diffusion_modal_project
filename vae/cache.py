"""Latent cache save/load, with metadata -- the artifact Week 6 reads
instead of re-encoding images through the VAE every run.

NOTATION: cached latents are RAW VAE output, shape (N, 4, H/8, W/8), NOT
multiplied by any scaling factor. `scripts/vae_latent_stats.py` computes
this dataset's scaling factor (`1 / global_std`) and writes it into the
cache's metadata (via `update_cache_metadata`) AFTER caching, rather than
baking it into the stored tensor -- that way the raw latents stay the
single source of truth, and the scaling factor can be recomputed (e.g. if
the subset changes) without re-running the VAE.

`load_latent_cache(..., flatten=True)` returns (N, C*H*W) instead of
(N, C, H, W), for backbones expecting flat vectors -- see README "Week 5"
section 8 for how `flow/training.py` consumes this.
"""
import time
from dataclasses import dataclass, asdict, field
from typing import Optional

import torch


@dataclass
class LatentCacheMeta:
    """Metadata bundled into every cache file (spec item 3: "해상도, VAE
    이름, latent shape, 샘플 수, 생성 시각")."""
    resolution: int            # input image side length (e.g. 128)
    vae_name: str               # HuggingFace repo id, e.g. "stabilityai/sd-vae-ft-mse"
    latent_shape: list          # [C, H, W] per sample, e.g. [4, 16, 16]
    n_samples: int
    created_at: str             # ISO-ish timestamp, time.strftime default
    dataset: str                # e.g. "cifar10_upsampled_128 (condition B)"
    encode_mode: str            # "mean" or "sample" -- see vae_encode_cache.py's docstring
    scaling_factor: Optional[float] = None   # filled in later by vae_latent_stats.py
    latent_mean: Optional[list] = None       # per-channel mean, filled in later
    latent_std: Optional[list] = None        # per-channel std (pre-scaling), filled in later


def save_latent_cache(path: str, latents: torch.Tensor, meta: LatentCacheMeta) -> None:
    """Save latents + metadata to a single .pt file.

    Args:
        path: output file path (typically under assets/, .pt is gitignored
            project-wide -- see .gitignore's "*.pt" -- so this is a local
            artifact, not something checked into git).
        latents: shape (N, C, H, W), raw (unscaled) VAE output.
        meta: LatentCacheMeta describing this cache.
    """
    torch.save({"latents": latents, "meta": asdict(meta)}, path)


def load_latent_cache(path: str, flatten: bool = False):
    """Load a cached latent tensor + its metadata.

    Args:
        path: path to a .pt file written by `save_latent_cache`.
        flatten: if True, return latents reshaped to (N, C*H*W) instead of
            (N, C, H, W) -- for backbones expecting flat vectors, e.g.
            `flow/training.py`'s `data_sampler(batch_size) -> (batch, data_dim)`
            contract (see this module's docstring / README "Week 5" section 8).

    Returns:
        latents: torch.Tensor, shape (N, C, H, W) or (N, C*H*W).
        meta: dict (the LatentCacheMeta fields, plus anything
            `update_cache_metadata` added afterward).

    Example (Week 6):
        >>> latents, meta = load_latent_cache("assets/vae_latents_B.pt", flatten=True)
        >>> scaled = latents * meta["scaling_factor"]
        >>> data_sampler = lambda n: scaled[torch.randint(0, scaled.shape[0], (n,))]
        >>> train_flow_matching(model, data_sampler, steps=..., batch_size=..., lr=...)
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    latents = payload["latents"]
    if flatten:
        latents = latents.reshape(latents.shape[0], -1)
    return latents, payload["meta"]


def update_cache_metadata(path: str, **kwargs) -> None:
    """Merge new keys into an existing cache's metadata and resave --
    used by `scripts/vae_latent_stats.py` to write the measured
    `scaling_factor`/`latent_mean`/`latent_std` back into the cache after
    the fact, without re-encoding.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["meta"].update(kwargs)
    torch.save(payload, path)


def now_str() -> str:
    """Timestamp string for LatentCacheMeta.created_at."""
    return time.strftime("%Y-%m-%d %H:%M:%S")
