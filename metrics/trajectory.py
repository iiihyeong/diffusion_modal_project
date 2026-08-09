"""Canonical trajectory representation shared by DDPM/DDIM and Flow
Matching, so straightness/length_ratio/step_cv (metrics/straightness.py)
can compare them on the same footing.

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix. This module's
whole purpose is bridging the two conventions into one shared [0,1] axis.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Trajectory:
    """The one canonical trajectory format every sampler's output is
    converted to before straightness/length_ratio/step_cv are computed.

    xs: points along the trajectory. shape (S+1, N, D).
    ts: time values, one per xs entry. shape (S+1,). In [0, 1], strictly
        increasing, ts[0]=0.0 (noise), ts[-1]=1.0 (data).
    name: trajectory label (e.g. "fm", "ddim", "ddim_alpha_uniform").
    """
    xs: np.ndarray
    ts: np.ndarray
    name: str


def from_flow(xs, ts, name: str) -> Trajectory:
    """Wrap a flow.sampling.euler_sample(..., return_trajectory=True)
    trajectory as the canonical Trajectory. No reindexing needed -- FM's
    own t: 0->1, noise->data convention already matches the canonical form.

    Args:
        xs: list of (N, D) states (euler_sample's return_trajectory
            convention) or an already-stacked (S+1, N, D) array/tensor.
        ts: the S+1 time values used, ascending, ts[0]=0.0, ts[-1]=1.0.
            euler_sample doesn't return this itself -- build it to match
            its own t_i = i*dt grid, e.g. `np.linspace(0, t_max, S+1)`
            (t_max being whatever was passed to euler_sample; 1.0 default).
        name: trajectory label.

    Returns:
        Trajectory.
    """
    xs_np = _stack_to_numpy(xs)
    ts_np = np.asarray(ts, dtype=np.float64)
    if xs_np.shape[0] != ts_np.shape[0]:
        raise ValueError(f"from_flow: len(xs)={xs_np.shape[0]} != len(ts)={ts_np.shape[0]}.")
    if not np.all(np.diff(ts_np) >= 0):
        raise ValueError("from_flow: ts must be monotonically non-decreasing.")
    return Trajectory(xs=xs_np, ts=ts_np, name=name)


def from_ddpm(xs, tau, T: int, name: str) -> Trajectory:
    """Convert a ddim_sample(..., return_trajectory=True) trajectory into
    the canonical [0,1] Trajectory.

    Assumes ddim_sample's exact recording convention (ddpm/sampling.py):
        xs = [x_T, x@tau[-2], x@tau[-3], ..., x@tau[0], x_0]
    length len(tau)+1. Traced directly from ddim_sample's loop
    (`for k in reversed(range(len(tau)))`, appending the step's output
    each iteration):
      - xs[0] is TRUE pure noise (torch.randn draw). It is never itself
        indexed by a `tau` entry -- tau[-1] (=T-1) only *conditions* the
        model call that produces xs[1], it's never a materialized state.
      - xs[-1] is the model's own denoise-to-data output at the ᾱ:=1
        sentinel (t_prev_idx=-1), i.e. the sampler's x_0.
      - the len(tau)-1 interior entries xs[1:-1] are the states after
        stepping down to code-index tau[-2], tau[-3], ..., tau[0] in that
        order -- i.e. tau[:-1] (all but the largest, never-materialized
        entry), traversed in reverse (descending code-index -> ascending ts).

    ts = (T-1-tau)/T, with the true data sentinel (xs[-1]) treated as
    tau=-1 in that same formula -- i.e. tau=T-1 -> 0.0, tau=0 -> (T-1)/T,
    sentinel -> T/T = 1.0 exactly. This mapping is the MEASUREMENT itself,
    not an incidental detail: how discrete tau lands on [0,1] is exactly
    "how sampling time is allocated", which straightness/step_cv
    (metrics/straightness.py) depend on directly. Do not change it without
    re-deriving the downstream experiments that assume it.

    FIXED (spec v3.1 preflight section 1, superseding an earlier
    ts=1-tau/(T-1) version): that formula sent BOTH code-index 0 (xs[-2],
    "ᾱ_1" -- one real DDIM step short of data) and the true ᾱ:=1 sentinel
    (xs[-1]) to ts=1.0, even though they are measurably different points
    (checked against a real checkpoint: max|xs[-1]-xs[-2]| ~= 0.02, far
    above a negligible-duplicate threshold). straightness()'s DT_EPS guard
    then silently dropped that entire last, real sub-interval from the
    integral -- not a crash, but a real information loss (the secant
    velocity there is large precisely because a real state transition was
    getting assigned dt=0). The current formula gives every xs[i] (i < len)
    a distinct ts, strictly increasing, so no interval is ever silently
    discarded.

    ONLY handles ddim_sample's convention. ddim_encode's native recording
    order is data->noise (the reverse) and its noise-end entry is itself
    materialized at tau[-1] rather than a true sentinel -- reusing this
    function for ddim_encode output needs a different index
    correspondence and is intentionally NOT handled here (not needed by
    any experiment in the current spec).

    Args:
        xs: list/array from ddim_sample(..., return_trajectory=True).
            length len(tau)+1.
        tau: the code-index tensor/array ddim_sample used internally
            (from `make_tau`), ascending, tau[0]==0, tau[-1]==T-1.
        T: schedule.timesteps.
        name: trajectory label.

    Returns:
        Trajectory, ts strictly increasing, ts[0]=0.0, ts[-1]=1.0 exactly,
        xs unchanged (in particular the endpoints -- this is asserted by
        regression_fm.py's round-trip test).
    """
    xs_np = _stack_to_numpy(xs)
    tau_np = np.asarray(tau, dtype=np.float64)

    n_tau = tau_np.shape[0]
    if xs_np.shape[0] != n_tau + 1:
        raise ValueError(
            f"from_ddpm expects len(xs) == len(tau)+1 (ddim_sample's own "
            f"return_trajectory convention), got len(xs)={xs_np.shape[0]}, "
            f"len(tau)={n_tau}."
        )
    if n_tau < 2:
        raise ValueError("from_ddpm needs at least 2 tau entries to define interior points.")

    # xs[0..n_tau-1] <-> tau reversed (xs[0]<->tau[-1]=T-1, ..., xs[n_tau-1]
    # <->tau[0]=0); xs[n_tau] (last) <-> the ab:=1 sentinel, i.e. tau=-1 in
    # this same formula. See the FIXED note above -- this keeps every point
    # distinct instead of collapsing the last two onto ts=1.0.
    ts_body = (T - 1 - tau_np[::-1]) / T
    ts = np.concatenate([ts_body, [1.0]])

    if not np.all(np.diff(ts) > 0):
        raise ValueError("from_ddpm: derived ts is not strictly increasing -- check tau ordering.")
    ts[0], ts[-1] = 0.0, 1.0

    return Trajectory(xs=xs_np, ts=ts, name=name)


def _stack_to_numpy(xs) -> np.ndarray:
    """Accept a list of per-step (N, D) tensors/arrays (the
    return_trajectory convention shared by ddpm.sampling and
    flow.sampling) or an already-stacked (S+1, N, D) array/tensor, and
    return a plain (S+1, N, D) numpy array.
    """
    if isinstance(xs, np.ndarray):
        return xs
    if isinstance(xs, torch.Tensor):
        return xs.detach().cpu().numpy()
    steps = []
    for step in xs:
        if isinstance(step, torch.Tensor):
            step = step.detach().cpu().numpy()
        steps.append(np.asarray(step))
    return np.stack(steps, axis=0)
