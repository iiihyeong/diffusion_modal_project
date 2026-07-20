"""Noise schedule for DDPM: β_t → α_t → ᾱ_t, and the closed-form forward
process q(x_t | x_0).

Reference: Ho et al. 2020, Section 2 / Eq. (4).
Cosine schedule reference: Nichol & Dhariwal 2021 (Improved DDPM), Eq. (17).

Factory usage:
    schedule = make_schedule("linear", T=1000)
    schedule = make_schedule("cosine", T=1000, s=0.008)

`Schedule` precomputes every β/α/ᾱ-derived buffer a sampler could need, so
callers (training loop, DDPM sampler, DDIM sampler) never need to know which
schedule produced it.
"""
import math
from dataclasses import dataclass

import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4,
                          beta_end: float = 0.02) -> torch.Tensor:
    """Linear schedule for β_t as used in the original DDPM paper.

    β is defined directly; ᾱ is derived from it downstream.

    Args:
        timesteps: total number of diffusion steps T. int, scalar.
        beta_start: β_1, the smallest noise variance. scalar.
        beta_end: β_T, the largest noise variance. scalar.

    Returns:
        betas: 1-D tensor of shape (timesteps,), β_1..β_T.
    """
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Improved DDPM Eq. 17).

    Definition order is reversed relative to linear: here ᾱ_t is defined
    directly as a function of t, and β_t is *derived* from consecutive ᾱ
    ratios — not the other way around.

        f(t) = cos( ((t/T + s) / (1 + s)) * pi/2 )^2 ,   t = 0..T
        ᾱ_t  = f(t) / f(0)                                (ᾱ_0 = 1 by construction)
        β_t  = 1 - ᾱ_t / ᾱ_{t-1} ,                          t = 1..T
        β_t  = clip(β_t, max=0.999)   # avoid the t→T singularity

    NOTE: s=0.008 comes from the original paper, where it was tuned so that
    sqrt(β_0) is just under the pixel bin size 1/127.5 for 8-bit images.
    There is no equivalent justification for 2D toy data here — it's kept
    only as the literature-default starting point.

    Args:
        timesteps: total number of diffusion steps T. int, scalar.
        s: small offset preventing β_t from being ~0 near t=0. scalar.

    Returns:
        betas: 1-D tensor of shape (timesteps,), β_1..β_T.
    """
    t = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((t / timesteps + s) / (1 + s)) * math.pi / 2) ** 2
    alphas_cumprod_full = f / f[0]  # index 0 is ᾱ_0 := 1

    betas = 1.0 - (alphas_cumprod_full[1:] / alphas_cumprod_full[:-1])
    betas = torch.clamp(betas, max=0.999)
    return betas.float()


_BETA_SCHEDULES = {
    "linear": linear_beta_schedule,
    "cosine": cosine_beta_schedule,
}


@dataclass
class Schedule:
    """Precomputes and stores all β/α/ᾱ-derived quantities needed by the
    forward and reverse (DDPM + DDIM) processes.

    All tensor fields are 1-D of shape (timesteps,), indexed 0..T-1
    (code index i corresponds to the paper's t = i+1):
        betas: β_t
        alphas: α_t = 1 - β_t
        alphas_cumprod: ᾱ_t = ∏_{s=1}^{t} α_s
        alphas_cumprod_prev: ᾱ_{t-1} (with ᾱ_0 := 1 prepended)
        sqrt_alphas_cumprod: √ᾱ_t
        sqrt_one_minus_alphas_cumprod: √(1-ᾱ_t)
        posterior_variance: β̃_t = β_t * (1-ᾱ_{t-1}) / (1-ᾱ_t)
        sqrt_recip_alphas: 1/√α_t
        betas_over_sqrt_one_minus: β_t / √(1-ᾱ_t)
    """
    timesteps: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    posterior_variance: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    betas_over_sqrt_one_minus: torch.Tensor

    def q_sample(self, x0, t, noise=None):
        """Closed-form sample from q(x_t | x_0):
            x_t = √ᾱ_t * x_0 + √(1-ᾱ_t) * ε,  ε ~ N(0, I)

        Args:
            x0: clean data samples. shape (batch, *data_dims).
            t: timestep indices per sample. shape (batch,), values in [0, T).
            noise: optional pre-sampled noise, same shape as x0. If None,
                sample fresh standard normal noise.

        Returns:
            x_t: noised samples at timestep t. shape (batch, *data_dims).
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_ab * x0 + sqrt_1mab * noise


def make_schedule(name: str, T: int, **kwargs) -> Schedule:
    """Factory: build a fully precomputed `Schedule` for a named β-schedule.

    Args:
        name: "linear" or "cosine".
        T: total number of diffusion steps.
        **kwargs: forwarded to the underlying beta-schedule function
            (e.g. beta_start/beta_end for "linear", s for "cosine").

    Returns:
        Schedule instance with every β/α/ᾱ buffer precomputed.
    """
    if name not in _BETA_SCHEDULES:
        raise ValueError(f"Unknown schedule '{name}'. Choose from {list(_BETA_SCHEDULES)}.")

    betas = _BETA_SCHEDULES[name](T, **kwargs)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    sqrt_recip_alphas = 1.0 / torch.sqrt(alphas)
    betas_over_sqrt_one_minus = betas / sqrt_one_minus_alphas_cumprod
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    return Schedule(
        timesteps=T,
        betas=betas,
        alphas=alphas,
        alphas_cumprod=alphas_cumprod,
        alphas_cumprod_prev=alphas_cumprod_prev,
        sqrt_alphas_cumprod=sqrt_alphas_cumprod,
        sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod,
        posterior_variance=posterior_variance,
        sqrt_recip_alphas=sqrt_recip_alphas,
        betas_over_sqrt_one_minus=betas_over_sqrt_one_minus,
    )


def NoiseSchedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> Schedule:
    """Backward-compat shim for the 1-week API (`NoiseSchedule(timesteps=...)`),
    used as-is by scripts/sample_toy.py and scripts/train_toy.py's default
    path. Internally just delegates to `make_schedule("linear", ...)`.
    """
    return make_schedule("linear", timesteps, beta_start=beta_start, beta_end=beta_end)
