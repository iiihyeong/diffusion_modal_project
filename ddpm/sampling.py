"""DDIM / DDPM unified sampler.

Reference: Song et al. 2021 (DDIM), Eq. (12) & Eq. (16).

⚠️ NOTATION TRAP: the DDIM paper's `α_t` is our (and Ho et al. 2020's)
`ᾱ_t` (alphas_cumprod) — the authors say so themselves in Appendix C.2.
To avoid silently reproducing that collision, every quantity here is named
`alpha_bar` / `ab_*`, never bare `alpha`.

`eta=0.0` gives the deterministic DDIM sampler; `eta=1.0` with the full
T-step subsequence is mathematically equivalent to DDPM ancestral sampling
(`ddpm.diffusion.p_sample_loop`).
"""
import torch

from ddpm.schedule import Schedule


def make_tau(n_steps: int, T: int, tau_type: str = "linear") -> torch.Tensor:
    """Build an increasing subsequence of code-indices (0..T-1) into
    `schedule.alphas_cumprod`, one entry per DDIM sampling step.

        "linear":    tau_i = floor(c * i)
        "quadratic": tau_i = floor(c * i**2)

    `c` is chosen so the last entry lands exactly on T-1.

    Args:
        n_steps: number of DDIM sampling steps S (S <= T).
        T: total number of diffusion steps the schedule/model was
            trained with.
        tau_type: "linear" or "quadratic".

    Returns:
        tau: 1-D long tensor of shape (<=n_steps,), strictly increasing,
            tau[0] == 0 and tau[-1] == T-1. (Duplicates from the floor()
            rounding are deduped, so the length can be < n_steps for very
            small T / large n_steps combinations.)
    """
    i = torch.arange(n_steps, dtype=torch.float64)
    denom = max(n_steps - 1, 1)
    if tau_type == "linear":
        c = (T - 1) / denom
        tau = torch.floor(c * i)
    elif tau_type == "quadratic":
        c = (T - 1) / denom ** 2
        tau = torch.floor(c * i ** 2)
    else:
        raise ValueError(f"Unknown tau_type '{tau_type}'. Choose from ['linear', 'quadratic'].")

    tau = tau.long().clamp(0, T - 1)
    return torch.unique(tau)  # sorted ascending, deduped


def make_tau_prev(tau: torch.Tensor) -> torch.Tensor:
    """Pair each step in `tau` with the previous step in the subsequence.

    tau_prev[k] = tau[k-1] for k >= 1.
    tau_prev[0] = -1, a sentinel meaning "ᾱ_prev := 1" (there is no earlier
    τ before the first one — this is the same ᾱ_0 := 1 boundary condition
    `Schedule.alphas_cumprod_prev` already uses at index 0). We use -1
    rather than a literal 0 index because 0 would look up ᾱ at code-index
    0 (≈ ᾱ_1 in paper terms), which is *not* 1 and silently breaks the
    DDPM-equivalence regression test at eta=1.

    Returns:
        tau_prev: 1-D long tensor, same shape as `tau`.
    """
    return torch.cat([torch.tensor([-1], dtype=tau.dtype), tau[:-1]])


def _alpha_bar_at(schedule: Schedule, idx: int) -> torch.Tensor:
    """ᾱ at code-index `idx`, or 1.0 if `idx < 0` (the ᾱ_0 := 1 sentinel)."""
    if idx < 0:
        return torch.tensor(1.0, dtype=schedule.alphas_cumprod.dtype)
    return schedule.alphas_cumprod[idx]


def ddim_step(model, schedule: Schedule, x_t, t_idx: int, t_prev_idx: int,
              eta: float = 0.0, noise=None):
    """Single DDIM reverse step x_t -> x_prev.

    # DDIM Eq.12 — 논문의 α_t = 우리 코드의 ᾱ_t (alpha_bar)
        pred_x0 = (x_t - sqrt(1 - ab_t) * eps) / sqrt(ab_t)
    # DDIM Eq.16
        sigma   = eta * sqrt((1 - ab_prev) / (1 - ab_t)) * sqrt(1 - ab_t / ab_prev)
        dir_xt  = sqrt(1 - ab_prev - sigma**2) * eps
        x_prev  = sqrt(ab_prev) * pred_x0 + dir_xt + sigma * noise

    Args:
        model: noise-prediction network. Callable (x_t, t) -> eps_pred.
        schedule: Schedule instance (any β-schedule).
        x_t: current samples. shape (batch, *data_dims).
        t_idx: current step's code-index into schedule.alphas_cumprod.
        t_prev_idx: previous step's code-index, or -1 for the ᾱ:=1 sentinel.
        eta: interpolates DDIM (0.0, deterministic) to DDPM (1.0, stochastic).
        noise: optional pre-sampled noise for the stochastic term.

    Returns:
        x_prev: samples at the previous step. shape == x_t.shape.
        pred_x0: the model's current clean-data estimate. shape == x_t.shape.
    """
    batch = x_t.shape[0]
    t = torch.full((batch,), t_idx, dtype=torch.long, device=x_t.device)
    eps = model(x_t, t)

    ab_t = schedule.alphas_cumprod[t_idx].to(x_t.device)
    ab_prev = _alpha_bar_at(schedule, t_prev_idx).to(x_t.device)

    pred_x0 = (x_t - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)

    if eta == 0.0:
        sigma = torch.zeros((), device=x_t.device)
    else:
        var = (1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev)
        var = torch.clamp(var, min=0.0)  # guard against fp underflow -> negative sqrt
        sigma = eta * torch.sqrt(var)

    dir_coef = torch.clamp(1 - ab_prev - sigma ** 2, min=0.0)
    dir_xt = torch.sqrt(dir_coef) * eps

    x_prev = torch.sqrt(ab_prev) * pred_x0 + dir_xt
    if eta > 0.0:
        z = noise if noise is not None else torch.randn_like(x_t)
        x_prev = x_prev + sigma * z

    return x_prev, pred_x0


@torch.no_grad()
def ddim_sample(model, schedule: Schedule, shape, n_steps: int, eta: float = 0.0,
                 tau_type: str = "linear", return_trajectory: bool = False,
                 device=None):
    """Full DDIM (or DDPM, at eta=1 + n_steps=T) reverse sampling loop.

    Args:
        model: noise-prediction network. Callable (x_t, t) -> eps_pred.
        schedule: Schedule instance the model was trained against.
        shape: shape of the samples to generate, e.g. (batch, data_dim).
        n_steps: number of sampling steps S (S <= schedule.timesteps).
        eta: 0.0 = deterministic DDIM, 1.0 = DDPM-equivalent (see module docstring).
        tau_type: "linear" or "quadratic" step subsequence (see `make_tau`).
        return_trajectory: if True, also return the list of intermediate x_t.
        device: device to sample on; inferred from model params if None.

    Returns:
        x0: generated samples. shape == `shape`.
        trajectory (only if return_trajectory): list of intermediate states,
            ordered x_T (index 0) -> x_0 (last index).
    """
    device = device or next(model.parameters()).device
    T = schedule.timesteps
    tau = make_tau(n_steps, T, tau_type).to(device)
    tau_prev = make_tau_prev(tau)

    x = torch.randn(shape, device=device)
    trajectory = [x] if return_trajectory else None

    for k in reversed(range(len(tau))):
        t_idx = int(tau[k])
        t_prev_idx = int(tau_prev[k])
        x, _ = ddim_step(model, schedule, x, t_idx, t_prev_idx, eta=eta)
        if return_trajectory:
            trajectory.append(x)

    if return_trajectory:
        return x, trajectory
    return x
