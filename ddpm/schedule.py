"""Noise schedule for DDPM: β_t → α_t → ᾱ_t, and the closed-form forward
process q(x_t | x_0).

Reference: Ho et al. 2020, Section 2 / Eq. (4).
"""
import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, 
                         beta_end: float = 0.02):
    """Linear schedule for β_t as used in the original DDPM paper.

    Args:
        timesteps: total number of diffusion steps T. int, scalar.
        beta_start: β_1, the smallest noise variance. scalar.
        beta_end: β_T, the largest noise variance. scalar.

    Returns:
        betas: 1-D tensor of shape (timesteps,), β_1..β_T.
    """

    betas = torch.linspace(beta_start, beta_end, timesteps)
    return betas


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

    def __init__(self, timesteps: int, beta_start: float = 1e-4, 
                 beta_end: float = 0.02):
        """
        Args:
            timesteps: total number of diffusion steps T. int, scalar.
            beta_start: β_1. scalar.
            beta_end: β_T. scalar.
        """
        # TODO: 내가 구현
        self.timesteps = timesteps
        self.betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim = 0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1-self.alphas_cumprod)

        # ── reverse(p_sample)용 값들 ──
        # ᾱ_{t-1}: ᾱ_t를 한 칸 밀고 맨 앞을 1로 (ᾱ_0 := 1)
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0]),
            self.alphas_cumprod[:-1]
        ])
        # ① 1/√α_t
        self.sqrt_recip_alphas = 1.0 / torch.sqrt(self.alphas)
        # ② β_t / √(1-ᾱ_t)
        self.betas_over_sqrt_one_minus = self.betas / self.sqrt_one_minus_alphas_cumprod
        # ③ posterior variance β̃_t = (1-ᾱ_{t-1})/(1-ᾱ_t) · β_t
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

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
        if noise is None: noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alphas_cumprod[t].unsqueeze(-1)        
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_ab * x0 + sqrt_1mab * noise