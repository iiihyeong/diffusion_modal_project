"""Euler ODE sampler for Flow Matching, t: 0 (noise) -> 1 (data), plus the
extrapolation diagnostic (paper Fig. 10).

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

Reference: Liu, Gong, Liu 2022 (Rectified Flow), Eq. (4) for the
1/(1-t) singularity of the optimal velocity field near t=1.
"""
import numpy as np
import torch


@torch.no_grad()
def euler_sample(model, x0_noise, *, S: int, t_max: float = 1.0,
                  return_trajectory: bool = False, final_extrapolate: bool = False):
    """Forward-Euler ODE sampler: z = z + v(z, t) * dt, dt = t_max / S,
    t_i = i * dt for i = 0..S-1 (left-endpoint rule).

    Do not evaluate the velocity field at t=1: the optimal v* has a
    1/(1-t) term (Eq. 4) that is singular there. The left-endpoint scheme
    above never evaluates exactly at t=1 for any finite S (the last
    evaluated t is (S-1)/S * t_max), but as S grows that last eval point
    creeps arbitrarily close to 1 -- so two explicit mitigations are
    exposed, and the one used should always be recorded alongside any
    curvature result (it can measurably shift the numbers):
      - t_max < 1.0 (e.g. 1 - 1e-3): caps the integration ceiling, so the
        last eval point stays bounded away from 1 regardless of S
      - final_extrapolate=True: replaces the last step's small Euler
        increment with the closed-form jump z_t + (1-t)*v(z_t, t) straight
        to t=1 -- this is the model's own "predicted x1" (the same
        quantity `extrapolation_diagnostic` computes at every point, not
        just the last one)

    Args:
        model: velocity network. Callable (z, t) -> v_pred, t broadcastable
            to (batch, 1). Either a flow.model.VelocityNet or a
            flow.nonparametric.KNNVelocityField (same call interface).
        x0_noise: starting samples, z_0 at t=0 (noise). shape (batch, dim).
        S: number of Euler steps.
        t_max: integration ceiling in (0, 1]. Default 1.0 (see note above).
        return_trajectory: if True, also return the recorded states.
        final_extrapolate: if True, replace the last step's Euler
            increment with the closed-form extrapolation to t=1.

    Returns:
        z: final samples (x1 estimate). shape == x0_noise.shape.
        trajectory (only if return_trajectory): list of intermediate
            states, ordered z_0 (index 0, t=0) -> z_S (last index, t=1).
            Same list convention as ddpm.sampling's return_trajectory.
    """
    dt = t_max / S
    z = x0_noise
    trajectory = [z] if return_trajectory else None

    for i in range(S):
        t_val = i * dt
        t = torch.full((z.shape[0], 1), t_val, dtype=z.dtype, device=z.device)
        v_pred = model(z, t)

        if final_extrapolate and i == S - 1:
            z = z + (1.0 - t_val) * v_pred
        else:
            z = z + v_pred * dt

        if return_trajectory:
            trajectory.append(z)

    if return_trajectory:
        return z, trajectory
    return z


@torch.no_grad()
def extrapolation_diagnostic(model, x0_noise, *, S: int) -> np.ndarray:
    """At each point z_t along an S-step Euler trajectory (t_max=1.0,
    final_extrapolate=False -- the plain trajectory), compute the
    "predicted final point":

        z_hat_1(t) = z_t + (1 - t) * v(z_t, t)

    If the flow's path is exactly straight, z_hat_1 is independent of t
    (paper Fig. 10) -- this diagnostic exists to check that directly,
    without needing to compare against ground truth.

    Args:
        model: velocity network, same interface as `euler_sample`.
        x0_noise: starting samples. shape (N, dim).
        S: number of Euler steps (trajectory points -> S+1 diagnostic
            points, t=0, 1/S, ..., (S-1)/S, 1).

    Returns:
        z_hat_1: shape (S+1, N, D).
    """
    _, trajectory = euler_sample(model, x0_noise, S=S, return_trajectory=True)
    dt = 1.0 / S

    z_hat_1_list = []
    for i, z_t in enumerate(trajectory):
        t_val = i * dt  # matches euler_sample's own t_i = i*dt grid (t_max=1.0)
        if t_val >= 1.0:
            # last point is already z_1 itself: (1-t)=0 so z_hat_1 = z_t trivially,
            # and v is never evaluated at t=1 (see module docstring).
            z_hat_1_list.append(z_t)
        else:
            t = torch.full((z_t.shape[0], 1), t_val, dtype=z_t.dtype, device=z_t.device)
            v_pred = model(z_t, t)
            z_hat_1_list.append(z_t + (1.0 - t_val) * v_pred)

    return torch.stack(z_hat_1_list, dim=0).detach().cpu().numpy()
