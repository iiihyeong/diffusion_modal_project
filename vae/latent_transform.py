"""Latent normalization for Week 6 FM/DDPM training: forward/inverse pair
around the (raw VAE latent) <-> (FM training target) boundary.

Kept as its own module rather than folded into `vae/cache.py` on purpose --
that module's own docstring declares raw latents "the single source of
truth" (`vae/cache.py:6-10`), and mixing preprocessing into cache I/O would
break that. This module reads the cache's `meta` dict but never writes to
the cache file itself.

WHY `scale_and_center` IS THE DEFAULT (README Week 5 (d) caveat):
`flow/training.py`'s `x0_noise = torch.randn_like(x1_data)` pairs zero-mean
Gaussian noise with the data every training step (`flow/training.py:63`).
This project's cached latents are measurably NOT zero-mean per channel --
channel 0's mean (4.00) is comparable in magnitude to its own std (4.88),
per `scripts/vae_latent_stats.py`'s measurement. Left uncentered, the
interpolation `xt = t*x1_data + (1-t)*x0_noise` bakes that noise/data
mismatch straight into the training target. Centering removes it, so it is
the more defensible default -- but this is a hypothesis, not a proven
result: `scale_only` is kept available for the Phase 2 ablation that
actually measures whether centering helps (README Week 5 (d) deferred this
exact decision to Week 6).

Shape contract: both functions operate on (N, C, H, W) latents, NOT
flattened vectors. `meta["latent_mean"]` is a per-channel (C,) list;
reshaped to (1, C, 1, 1) it broadcasts correctly against (N, C, H, W).
Flattening a (N, C, H, W) tensor to (N, C*H*W) is channel-major
(`c*H*W + h*W + w`), so subtracting a per-channel mean from an already-
flattened vector would need a `repeat_interleave(H*W)` to line up -- easy
to get wrong. Callers should always normalize/denormalize BEFORE
flattening and AFTER unflattening (flatten only in between, for the FM
backbone's flat-vector interface).
"""
import torch

VALID_MODES = ("scale_only", "scale_and_center")
DEFAULT_MODE = "scale_and_center"


def _validate_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")


def _channel_mean(meta: dict, latents: torch.Tensor) -> torch.Tensor:
    """meta['latent_mean'] (list of C floats) as a (1, C, 1, 1) tensor,
    ready to broadcast against an (N, C, H, W) latent tensor."""
    mean = torch.as_tensor(meta["latent_mean"], dtype=latents.dtype, device=latents.device)
    return mean.reshape(1, -1, 1, 1)


def normalize_latents(latents_raw: torch.Tensor, meta: dict, mode: str = DEFAULT_MODE) -> torch.Tensor:
    """Raw VAE latents -> normalized latents for FM/DDPM training.

    Args:
        latents_raw: (N, C, H, W), raw (unscaled) VAE output -- same units
            `vae.cache.load_latent_cache(..., flatten=False)` returns.
        meta: dict from `load_latent_cache` (or `vae_latent_config.json`);
            must contain "scaling_factor", and "latent_mean" if
            mode == "scale_and_center".
        mode: "scale_only" -> `raw * scaling_factor`.
              "scale_and_center" -> `(raw - mean) * scaling_factor`.

    Returns:
        latents_norm: (N, C, H, W), same shape as latents_raw.
    """
    _validate_mode(mode)
    sf = meta["scaling_factor"]
    if mode == "scale_only":
        return latents_raw * sf
    mean = _channel_mean(meta, latents_raw)
    return (latents_raw - mean) * sf


def denormalize_latents(latents_norm: torch.Tensor, meta: dict, mode: str = DEFAULT_MODE) -> torch.Tensor:
    """Exact inverse of `normalize_latents`.

    Scale-inverse (divide) THEN centering-inverse (add mean back) -- the
    forward direction was `(raw - mean) * sf`, so undoing it in the
    opposite order gives `normalized / sf + mean`, not
    `(normalized + mean) / sf` (those are only equal because `sf` here is a
    single global scalar, not per-channel -- see TASK_BRIEF.md decision 2 --
    but the correct-order form is used regardless, since it is the one that
    actually inverts the forward op step-by-step and stays correct even if
    a future scaling_factor becomes per-channel).

    Args:
        latents_norm: (N, C, H, W), normalized latents (e.g. FM sampler
            output, already unflattened back to spatial shape).
        meta: same dict passed to `normalize_latents`.
        mode: must match the mode `normalize_latents` was called with.

    Returns:
        latents_raw: (N, C, H, W), raw-scale latents, ready for
            `vae.pretrained.decode`.
    """
    _validate_mode(mode)
    sf = meta["scaling_factor"]
    if mode == "scale_only":
        return latents_norm / sf
    mean = _channel_mean(meta, latents_norm)
    return latents_norm / sf + mean
