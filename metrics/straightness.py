"""Three trajectory-curvature metrics, deliberately kept separate because
they measure three different things (spec approval doc C-1/C-2/C-3):

    length_ratio   -- geometric curvature only.        ts-independent. property of the flow.
    straightness   -- curvature + time parameterization (paper Eq. 3). ts-dependent. property of flow+ts.
    step_cv        -- step-length uniformity only.      ts-independent. property of the SAMPLER (tau placement).

Do not collapse these into one number. The unit tests in
scripts/fm_sanity.py (spec 4.1b / approval doc C-3) exist specifically to
prove they catch different failure modes: an accelerating-but-straight
path has length_ratio=1 (no geometric curvature) yet step_cv~=0.577 (very
uneven steps); a constant-angular-velocity semicircle has length_ratio=pi/2
(maximally curved) yet step_cv=0 (perfectly even steps). Either metric
alone would miss one of those two failure modes entirely.

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

Reference: Liu, Gong, Liu 2022 (Rectified Flow), Eq. (3) for straightness.
`step_cv` is not in the paper -- added per this repo's spec approval doc,
section C-2 ("straightness alone can't detect a bad time allocation that a
straight path with bad quadrature hides"; see that doc's C-1 for the
derivation of why straightness itself is near-invariant to tau reshuffling).
"""
import numpy as np

from metrics.trajectory import Trajectory

DT_EPS = 1e-9  # sub-intervals shorter than this contribute exactly 0 to the
               # straightness integral (the correct continuum-limit value
               # for a zero-length interval) instead of dividing by ~0 and
               # producing inf/NaN. This matters concretely for
               # metrics.trajectory.from_ddpm's output -- see that
               # function's CAVEAT paragraph for why one adjacent ts pair
               # can land exactly on top of each other near the data end.


def straightness(traj: Trajectory, normalize: bool = False) -> float:
    """Discrete approximation of Rectified Flow's straightness S(Z),
    paper Eq. (3):

        S(Z) = int_0^1 E|| (z_1 - z_0) - zdot_t ||^2 dt
             ~= sum_i dt_i * mean_n || (z_1-z_0) - (z_{i+1}-z_i)/dt_i ||^2

    NOT invariant to the `ts` parameterization -- that's intentional (spec
    approval doc C-1): it measures curvature *and* time allocation
    together, so `ts` must be the trajectory's own actual time axis, not
    an arbitrary re-index of the same points.

    Args:
        traj: canonical Trajectory (metrics/trajectory.py).
        normalize: if True, divide by mean||z_1-z_0||^2 (a dimension- and
            scale-free version, comparable across datasets).

    Returns:
        S(Z), a non-negative float (0 for an exactly-uniform straight line).
    """
    xs, ts = traj.xs, traj.ts
    delta = xs[-1] - xs[0]  # (N, D): the z_1 - z_0 chord, per sample

    total = 0.0
    for i in range(len(ts) - 1):
        dt_i = ts[i + 1] - ts[i]
        if dt_i < DT_EPS:
            continue  # zero-length sub-interval contributes 0 (see DT_EPS note)
        zdot_i = (xs[i + 1] - xs[i]) / dt_i  # (N, D), discrete zdot_t estimate
        residual = delta - zdot_i
        total += dt_i * float((residual ** 2).sum(axis=-1).mean())

    if normalize:
        denom = float((delta ** 2).sum(axis=-1).mean())
        if denom < 1e-12:
            raise ValueError("straightness(normalize=True): mean||z_1-z_0||^2 ~= 0, cannot normalize.")
        total = total / denom
    return total


def length_ratio(traj: Trajectory) -> float:
    """(path length) / (straight-line start-end distance), per sample,
    then averaged over the batch. Time-parameterization-INVARIANT --
    purely geometric curvature. Always >= 1 by the triangle inequality
    (==1 iff the path is a straight line, at any speed profile).
    """
    xs = traj.xs
    step_lengths = np.linalg.norm(xs[1:] - xs[:-1], axis=-1)  # (S, N)
    path_length = step_lengths.sum(axis=0)  # (N,)
    chord_length = np.linalg.norm(xs[-1] - xs[0], axis=-1)  # (N,)

    safe_chord = np.maximum(chord_length, 1e-12)
    ratio = np.where(chord_length > 1e-12, path_length / safe_chord, 1.0)
    return float(ratio.mean())


def step_cv(traj: Trajectory) -> float:
    """Coefficient of variation of per-step displacement lengths (spec
    approval doc C-2):

        d_i = ||xs[i+1] - xs[i]||     (i = 0..S-1, per sample)
        cv  = std_i(d_i) / mean_i(d_i)  (per sample, then averaged)

    Ignores `ts` entirely -- unlike `straightness`, this is a property of
    the SAMPLER's step placement (how evenly it walks the points it
    visits), not of the underlying flow. 0 for perfectly uniform-length
    steps regardless of path shape (see module docstring: a
    constant-angular-velocity semicircle gets step_cv=0 despite
    length_ratio=pi/2 -- bent but evenly walked).

    NOTE: depends on S (the number of steps) -- only compare across runs
    with the same S.
    """
    xs = traj.xs
    step_lengths = np.linalg.norm(xs[1:] - xs[:-1], axis=-1)  # (S, N)
    mean_d = step_lengths.mean(axis=0)  # (N,)
    std_d = step_lengths.std(axis=0)  # (N,), population std (ddof=0)

    safe_mean = np.maximum(mean_d, 1e-12)
    cv = np.where(mean_d > 1e-12, std_d / safe_mean, 0.0)
    return float(cv.mean())


def extrapolation_drift(z_hat_1: np.ndarray) -> float:
    """Summarize flow.sampling.extrapolation_diagnostic's (S+1, N, D)
    output as a single scalar: per sample, the largest distance any
    z_hat_1(t) wanders from its own value at t=0 (the first diagnostic
    point), averaged over samples.

    A path whose z_hat_1 is exactly t-invariant (paper Fig. 10 -- the
    signature of a perfectly straight, exactly-learned flow) drives this
    to 0.

    Args:
        z_hat_1: output of flow.sampling.extrapolation_diagnostic (or an
            analogous DDIM pred_x0 trajectory built by the caller), shape
            (S+1, N, D).

    Returns:
        Mean per-sample drift (float, >= 0).
    """
    z_hat_1 = np.asarray(z_hat_1)
    drift_per_step = np.linalg.norm(z_hat_1 - z_hat_1[0:1], axis=-1)  # (S+1, N)
    drift_per_sample = drift_per_step.max(axis=0)  # (N,)
    return float(drift_per_sample.mean())
