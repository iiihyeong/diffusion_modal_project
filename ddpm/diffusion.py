"""DDPM training objective (Algorithm 1) and sampling procedure (Algorithm 2).

Reference: Ho et al. 2020, Algorithms 1 & 2.
"""

# TODO: 내가 구현
# import torch
# from ddpm.schedule import NoiseSchedule


def training_loss(model, schedule, x0, t=None, noise=None):
    """Compute the simplified DDPM training loss (Algorithm 1):

        L_simple = E_{t, x0, ε} [ || ε - ε_θ(x_t, t) ||^2 ]

    where x_t = √ᾱ_t * x0 + √(1-ᾱ_t) * ε.

    Args:
        model: noise-prediction network, e.g. MLPDenoiser. Callable
            (x_t, t) -> eps_pred.
        schedule: NoiseSchedule instance providing q_sample and ᾱ_t buffers.
        x0: clean data batch. shape (batch, *data_dims).
        t: optional timestep indices. shape (batch,). If None, sample
            uniformly from [0, T) per example.
        noise: optional pre-sampled noise, same shape as x0. If None,
            sample fresh standard normal noise.

    Returns:
        loss: scalar tensor, mean squared error between true and predicted
            noise over the batch.
    """
    # TODO: 내가 구현
    raise NotImplementedError


def p_sample(model, schedule, x_t, t):
    """Single reverse-process step: sample x_{t-1} from p_θ(x_{t-1} | x_t)
    (Algorithm 2, inner loop body).

        x_{t-1} = 1/√α_t * (x_t - β_t/√(1-ᾱ_t) * ε_θ(x_t, t)) + σ_t * z

    where z ~ N(0, I) if t > 0 else z = 0, and σ_t^2 is the posterior
    variance (or β_t, per the paper's discussion).

    Args:
        model: noise-prediction network. Callable (x_t, t) -> eps_pred.
        schedule: NoiseSchedule instance providing α_t, ᾱ_t, β_t buffers.
        x_t: current noised samples. shape (batch, *data_dims).
        t: current timestep (shared across the batch, or per-sample).
            shape (batch,) or scalar int.

    Returns:
        x_prev: samples at timestep t-1. shape (batch, *data_dims).
    """
    # TODO: 내가 구현
    raise NotImplementedError


def p_sample_loop(model, schedule, shape):
    """Full reverse-process sampling loop (Algorithm 2): start from pure
    noise x_T ~ N(0, I) and iteratively denoise down to x_0.

    Args:
        model: noise-prediction network. Callable (x_t, t) -> eps_pred.
        schedule: NoiseSchedule instance providing the full β/α/ᾱ schedule
            (defines T = schedule.timesteps).
        shape: shape of the samples to generate, e.g. (batch, data_dim).

    Returns:
        x0: generated samples. shape == `shape`.
        (optionally) trajectory: list/stack of intermediate x_t for
            visualization, if implemented.
    """
    # TODO: 내가 구현
    raise NotImplementedError
