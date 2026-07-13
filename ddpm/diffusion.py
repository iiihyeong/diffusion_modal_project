"""DDPM training objective (Algorithm 1) and sampling procedure (Algorithm 2).

Reference: Ho et al. 2020, Algorithms 1 & 2.
"""

# TODO: 내가 구현
import torch
from ddpm.schedule import NoiseSchedule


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
    T = schedule.timesteps          # 스케줄에 timesteps 속성이 있는지 확인 (없으면 len(schedule.betas))
    if t is None:
        t = torch.randint(0, T, (x0.shape[0],))   # (batch,) 랜덤 timestep
    if noise is None:
        noise = torch.randn_like(x0)              # (batch, *) 랜덤 노이즈
    x_t = schedule.q_sample(x0, t, noise)
    eps_pred = model(x_t, t)
    loss = ((noise - eps_pred) ** 2).mean()
    return loss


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
    eps = model(x_t, t)                      # (batch, 2)
    coef1 = schedule.sqrt_recip_alphas[t].unsqueeze(-1)                    # ① 1/√α_t
    coef2 = (schedule.betas[t] / schedule.sqrt_one_minus_alphas_cumprod[t]).unsqueeze(-1)  # ②
    mean = coef1 * (x_t - coef2 * eps)       # (A) 노이즈 걷어낸 평균

    if (t > 0).all():                        # 아직 마지막 스텝 아니면
        z = torch.randn_like(x_t)
        sigma = torch.sqrt(schedule.posterior_variance[t]).unsqueeze(-1)   # ③ σ_t
        x_prev = mean + sigma * z
    else:                                    # 마지막 스텝: 노이즈 없이 평균 그대로
        x_prev = mean
    return x_prev



@torch.no_grad()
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
    x = torch.randn(shape)
    
    trajectory = [x]                    # 시각화용으로 중간 상태 저장 
    for i in reversed(range(schedule.timesteps)):   # T-1, T-2, ..., 1, 0
        t = torch.full((shape[0],), i, dtype=torch.long)   # 배치 전체를 같은 t로
        x = p_sample(model, schedule, x, t)             # 한 스텝 denoise
        trajectory.append(x)

    return x, trajectory                # 최종 x_0 + 궤적
