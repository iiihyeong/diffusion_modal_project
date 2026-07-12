"""Noise schedule for DDPM: β_t → α_t → ᾱ_t, and the closed-form forward
process q(x_t | x_0).

Reference: Ho et al. 2020, Section 2 / Eq. (4).
"""

# TODO: 내가 구현
# import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    """Linear schedule for β_t as used in the original DDPM paper.

    Args:
        timesteps: total number of diffusion steps T. int, scalar.
        beta_start: β_1, the smallest noise variance. scalar.
        beta_end: β_T, the largest noise variance. scalar.

    Returns:
        betas: 1-D tensor of shape (timesteps,), β_1..β_T.
    """
    raise NotImplementedError


class NoiseSchedule:
    """Precomputes and stores all β/α/ᾱ-derived quantities needed by the
    forward and reverse processes.

    Attributes (all expected to be 1-D tensors of shape (timesteps,)):
        betas: β_t
        alphas: α_t = 1 - β_t
        alphas_cumprod: ᾱ_t = ∏_{s=1}^{t} α_s
        alphas_cumprod_prev: ᾱ_{t-1} (with ᾱ_0 := 1)
        sqrt_alphas_cumprod: √ᾱ_t
        sqrt_one_minus_alphas_cumprod: √(1-ᾱ_t)
        posterior_variance: β̃_t = β_t * (1-ᾱ_{t-1}) / (1-ᾱ_t)
    """

    def __init__(self, timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02):
        """
        Args:
            timesteps: total number of diffusion steps T. int, scalar.
            beta_start: β_1. scalar.
            beta_end: β_T. scalar.
        """
        # TODO: 내가 구현
        raise NotImplementedError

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
        # TODO: 내가 구현
        raise NotImplementedError
