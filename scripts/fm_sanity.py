"""Sanity checks for Flow Matching (flow/), analogous to
scripts/metrics_sanity.py and scripts/schedule_sanity.py: compare against
closed-form answers, not just "looks plausible" (Week 4 spec section 4.1;
spec approval doc section C-3 for the extended 3-metric table).

Three independent cases:

  (a) Gaussian analytic velocity field. pi_0 = N(0, I), pi_1 = N(mu,
      sigma^2 I), independent -- (X_t, X_1-X_0) is then jointly Gaussian,
      so the optimal velocity field has a closed form (spec 4.1a):

          v*(x, t) = mu + [(t*sigma^2 - (1-t)) / (t^2*sigma^2 + (1-t)^2)] * (x - t*mu)

      Checked: t=1 -> coefficient=1 -> v*=x (== E[X1-X0|X1=x] = x-0);
               t=0 -> coefficient=-1 -> v*=mu-x (== E[X1-X0|X0=x] = mu-x).
      A `flow.model.VelocityNet` trained on this synthetic Gaussian pair is
      compared against v* on a grid; a `flow.nonparametric.KNNVelocityField`
      is checked to converge to the same v* as its bandwidth h shrinks.

  (b) Closed-form unit tests for length_ratio / straightness / step_cv on
      three synthetic trajectories (spec 4.1b, extended by approval-doc
      C-2/C-3 to include step_cv). The middle row -- a straight-but-
      accelerating path -- is the one that actually proves length_ratio and
      straightness measure different things (length_ratio=1 but
      straightness>0); the semicircle row does the same for step_cv vs
      length_ratio (step_cv=0 despite length_ratio=pi/2 -- equal-angle
      steps on a circle have EXACTLY equal chord length at any resolution,
      not just in the S->infinity limit).

  (c) KNNVelocityField's "direct" and "ratio" numerator forms (module
      docstring in flow/nonparametric.py) should agree for t <= 0.99 --
      they're the same conditional expectation, just algebraically
      rearranged, and "direct" avoids the 1/(1-t) blow-up "ratio" has
      exactly at t=1.

Usage:
    python -m scripts.fm_sanity
"""
import argparse

import numpy as np
import torch

from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.training import train_flow_matching
from flow.nonparametric import KNNVelocityField
from metrics import Trajectory, length_ratio, straightness, step_cv

T_SCALE = 999  # matches the repo's default schedule.timesteps-1 (T=1000)

# ---------------------------------------------------------------------------
# (a) Gaussian analytic velocity field
# ---------------------------------------------------------------------------
GAUSS_MU = torch.tensor([1.5, -1.0])
GAUSS_SIGMA = 0.5
GAUSS_TRAIN_STEPS = 3000
GAUSS_BATCH = 256
GAUSS_LR = 2e-3
GAUSS_GRID_N = 300
GAUSS_T_GRID = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]
GAUSS_MODEL_RELERR_TOL = 0.12  # measured ~0.075 at seed 0; margin for seed variance
KNN_H_SWEEP = [1.0, 0.5, 0.3, 0.2]  # paper's h=1 down to a reasonable value for
                                     # this pool/data scale -- NOT extended to
                                     # very small h, see run_knn_convergence_check
KNN_POOL_SIZE = 20000
KNN_M = 200


def analytic_velocity_gaussian(x, t, mu, sigma):
    """v*(x, t) for pi_0=N(0,I), pi_1=N(mu, sigma^2 I), independent
    (spec 4.1a). x: (N, D), t: (N, 1) or (N,), mu: (D,), sigma: scalar.
    """
    t = t.reshape(-1, 1)
    coef = (t * sigma ** 2 - (1 - t)) / (t ** 2 * sigma ** 2 + (1 - t) ** 2)
    return mu[None, :] + coef * (x - t * mu[None, :])


def check_analytic_coefficients():
    """The two closed-form checks the spec calls out explicitly: the
    coefficient is exactly 1 at t=1 and exactly -1 at t=0.
    """
    t1 = torch.ones(1, 1)
    t0 = torch.zeros(1, 1)
    x = torch.tensor([[2.0, 3.0]])
    v_at_1 = analytic_velocity_gaussian(x, t1, GAUSS_MU, GAUSS_SIGMA)
    v_at_0 = analytic_velocity_gaussian(x, t0, GAUSS_MU, GAUSS_SIGMA)
    # t=1: v* should equal x itself (E[X1-X0|X1=x] = x-0)
    assert torch.allclose(v_at_1[0], x[0], atol=1e-6), f"t=1 check failed: {v_at_1[0]} != {x[0]}"
    # t=0: v* should equal mu-x (E[X1-X0|X0=x] = mu-x)
    assert torch.allclose(v_at_0[0], GAUSS_MU - x[0], atol=1e-6), f"t=0 check failed: {v_at_0[0]} != {GAUSS_MU - x[0]}"
    print("  t=1 coefficient=1 (v*=x) and t=0 coefficient=-1 (v*=mu-x): OK")


def gaussian_data_sampler(n):
    return torch.randn(n, 2) * GAUSS_SIGMA + GAUSS_MU


def run_gaussian_model_check(seed=0):
    torch.manual_seed(seed)
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)
    train_flow_matching(model, gaussian_data_sampler, steps=GAUSS_TRAIN_STEPS,
                         batch_size=GAUSS_BATCH, lr=GAUSS_LR, seed=seed, log_every=0)
    model.eval()

    torch.manual_seed(seed + 1)

    rel_errs = []
    with torch.no_grad():
        for t_val in GAUSS_T_GRID:
            # Evaluate where X_t actually lives at this t (X_t ~ N(t*mu,
            # t^2*sigma^2+(1-t)^2)), not at the t=1 data distribution --
            # off-distribution inputs (e.g. data-like x at small t, where
            # X_t is noise-dominated) is a grid-design artifact, not a
            # model/wrapper bug, and would otherwise swamp this check.
            t_marginal_var = t_val ** 2 * GAUSS_SIGMA ** 2 + (1 - t_val) ** 2
            x_grid = torch.randn(GAUSS_GRID_N, 2) * (t_marginal_var ** 0.5) + t_val * GAUSS_MU
            t = torch.full((GAUSS_GRID_N, 1), t_val)
            v_pred = model(x_grid, t)
            v_star = analytic_velocity_gaussian(x_grid, t, GAUSS_MU, GAUSS_SIGMA)
            err = (v_pred - v_star).norm(dim=-1)
            denom = v_star.norm(dim=-1).clamp_min(1e-6)
            rel_errs.append((err / denom).mean().item())

    mean_rel_err = float(np.mean(rel_errs))
    print(f"  per-t relative error: {[f'{e:.4f}' for e in rel_errs]}")
    print(f"  mean relative error = {mean_rel_err:.4f} (tolerance {GAUSS_MODEL_RELERR_TOL})")
    assert mean_rel_err < GAUSS_MODEL_RELERR_TOL, (
        f"VelocityNet trained on the analytic-Gaussian case diverged from v*: "
        f"mean relative error {mean_rel_err:.4f} >= {GAUSS_MODEL_RELERR_TOL}. "
        f"If this regresses, check flow/model.py's VelocityNet wrapper and "
        f"flow/training.py's loss -- the closed-form target means any "
        f"persistent, large error here is a real bug, not approximation noise."
    )
    return model


def run_knn_convergence_check(seed=2):
    torch.manual_seed(seed)
    x0_noise_pool = torch.randn(KNN_POOL_SIZE, 2)
    x1_data_pool = torch.randn(KNN_POOL_SIZE, 2) * GAUSS_SIGMA + GAUSS_MU

    torch.manual_seed(seed + 1)
    grids_by_t = {}
    for t_val in GAUSS_T_GRID:
        # Same in-distribution grid fix as run_gaussian_model_check.
        t_marginal_var = t_val ** 2 * GAUSS_SIGMA ** 2 + (1 - t_val) ** 2
        grids_by_t[t_val] = torch.randn(GAUSS_GRID_N, 2) * (t_marginal_var ** 0.5) + t_val * GAUSS_MU

    errs_by_h = []
    for h in KNN_H_SWEEP:
        knn = KNNVelocityField(x0_noise_pool, x1_data_pool, h=h, m=KNN_M, form="direct")
        rel_errs = []
        for t_val in GAUSS_T_GRID:
            x_grid = grids_by_t[t_val]
            t = torch.full((GAUSS_GRID_N, 1), t_val)
            v_pred = knn(x_grid, t)
            v_star = analytic_velocity_gaussian(x_grid, t, GAUSS_MU, GAUSS_SIGMA)
            err = (v_pred - v_star).norm(dim=-1)
            denom = v_star.norm(dim=-1).clamp_min(1e-6)
            rel_errs.append((err / denom).mean().item())
        errs_by_h.append(float(np.mean(rel_errs)))

    print(f"  h sweep {KNN_H_SWEEP} -> mean relative error {[f'{e:.4f}' for e in errs_by_h]}")
    assert all(errs_by_h[i + 1] <= errs_by_h[i] + 1e-6 for i in range(len(errs_by_h) - 1)), (
        f"KNNVelocityField error did not decrease monotonically across h={KNN_H_SWEEP} "
        f"(errors {errs_by_h}) -- expected the paper's oversized h=1.0 default to be "
        f"strictly worse than smaller, data-scale-appropriate h."
    )
    print("  error decreases monotonically from h=1.0 (paper default) down to h=0.2: OK")

    # Not asserted, just measured and reported: with this pool size (20000) and
    # m=200 neighbors, pushing h below ~0.15 makes the kernel narrower than the
    # pool's local point spacing, so fewer neighbors carry non-negligible
    # weight and variance starts to dominate bias again -- a genuine
    # bias-variance tradeoff, not a bug. This is *why* the spec says to sweep h
    # empirically rather than trust the paper's h=1 or assume "smaller is
    # always better": scripts/exp_reflow.py's h-sweep (Phase 3) should report
    # this same non-monotonicity rather than paper over the disagreement.
    h_small = 0.05
    knn_small = KNNVelocityField(x0_noise_pool, x1_data_pool, h=h_small, m=KNN_M, form="direct")
    rel_errs_small = []
    for t_val in GAUSS_T_GRID:
        x_grid = grids_by_t[t_val]
        t = torch.full((GAUSS_GRID_N, 1), t_val)
        v_pred = knn_small(x_grid, t)
        v_star = analytic_velocity_gaussian(x_grid, t, GAUSS_MU, GAUSS_SIGMA)
        err = (v_pred - v_star).norm(dim=-1)
        denom = v_star.norm(dim=-1).clamp_min(1e-6)
        rel_errs_small.append((err / denom).mean().item())
    err_small = float(np.mean(rel_errs_small))
    print(f"  (not asserted) h={h_small} -> {err_small:.4f} "
          f"({'worse' if err_small > errs_by_h[-1] else 'better'} than h={KNN_H_SWEEP[-1]}'s "
          f"{errs_by_h[-1]:.4f} -- variance-dominated regime for this pool size)")


# ---------------------------------------------------------------------------
# (b) Synthetic-trajectory unit tests: length_ratio / straightness / step_cv
# ---------------------------------------------------------------------------
TRAJ_S = 1000
STRAIGHTNESS_REL_TOL = 5e-3
LENGTH_RATIO_TOL = 1e-6
STEP_CV_TOL = 1e-6


def build_line_trajectory(S, z0, z1, accelerate):
    ts = np.linspace(0.0, 1.0, S + 1)
    param = ts ** 2 if accelerate else ts
    xs = z0[None, None, :] + param[:, None, None] * (z1 - z0)[None, None, :]
    return Trajectory(xs=xs.astype(np.float64), ts=ts, name="line")


def build_semicircle_trajectory(S, center, r):
    ts = np.linspace(0.0, 1.0, S + 1)
    theta = np.pi * ts
    offsets = r * np.stack([np.cos(theta), np.sin(theta)], axis=-1)  # (S+1, 2)
    xs = center[None, None, :] + offsets[:, None, :]
    return Trajectory(xs=xs.astype(np.float64), ts=ts, name="semicircle")


def run_synthetic_trajectory_checks():
    z0 = np.array([0.0, 0.0])
    z1 = np.array([3.0, 4.0])  # ||delta|| = 5
    delta_sq = float(np.sum((z1 - z0) ** 2))
    S = TRAJ_S

    # analytic step_cv for the accelerating line (spec approval doc C-3):
    # d_i ~ 2i+1, mean=S, population variance=(S^2-1)/3 -> cv = sqrt((S^2-1)/3)/S
    accel_step_cv_analytic = np.sqrt((S ** 2 - 1) / 3) / S

    cases = [
        ("uniform line", build_line_trajectory(S, z0, z1, accelerate=False),
         dict(length_ratio=1.0, straightness=0.0, step_cv=0.0)),
        ("accelerating line (t^2)", build_line_trajectory(S, z0, z1, accelerate=True),
         dict(length_ratio=1.0, straightness=delta_sq / 3.0, step_cv=accel_step_cv_analytic)),
        ("semicircle r=2", build_semicircle_trajectory(S, np.array([0.0, 0.0]), r=2.0),
         dict(length_ratio=np.pi / 2, straightness=(2.0 ** 2) * (np.pi ** 2 - 4), step_cv=0.0)),
    ]

    print(f"  {'case':26s} | {'metric':12s} | {'computed':>12s} | {'analytic':>12s} | {'reldiff':>10s}")
    for name, traj, expected in cases:
        computed = dict(
            length_ratio=length_ratio(traj),
            straightness=straightness(traj),
            step_cv=step_cv(traj),
        )
        for metric_name, expected_val in expected.items():
            got = computed[metric_name]
            if abs(expected_val) < 1e-9:
                diff = abs(got - expected_val)
                tol = LENGTH_RATIO_TOL if metric_name != "straightness" else 1e-6
                ok = diff < max(tol, 1e-6)
                reldiff_str = f"abs={diff:.2e}"
            else:
                reldiff = abs(got - expected_val) / abs(expected_val)
                tol = STRAIGHTNESS_REL_TOL if metric_name == "straightness" else LENGTH_RATIO_TOL
                ok = reldiff < tol
                reldiff_str = f"{reldiff:.2e}"
            print(f"  {name:26s} | {metric_name:12s} | {got:12.6f} | {expected_val:12.6f} | {reldiff_str:>10s}")
            assert ok, (
                f"{name}/{metric_name}: computed={got:.6f} vs analytic={expected_val:.6f} "
                f"({reldiff_str}) -- exceeds discretization tolerance. This table's whole "
                f"point (spec approval doc C-3) is proving length_ratio/straightness/step_cv "
                f"catch different failure modes; a mismatch here means the metric "
                f"implementation itself is wrong, not just discretization noise."
            )
    print("  all 3 trajectories x 3 metrics within discretization tolerance: OK")


# step_cv axis-order discriminator (spec v2.1 audit 4): the C-3 table above
# can't catch a "batch-mean-step-lengths-then-CV" bug, because every sample
# in those synthetic trajectories moves identically -- both axis orders give
# the same number. A 2-sample batch with DIFFERENT per-sample motion is
# needed to tell "per-sample CV, then average" (correct, spec C-2) apart
# from "average step lengths across the batch, then CV" (the common bug).
STEP_CV_AXIS_S = 10
STEP_CV_AXIS_TOL = 1e-3


def run_step_cv_axis_order_check():
    ts = np.linspace(0.0, 1.0, STEP_CV_AXIS_S + 1)
    delta_a = np.array([1.0, 0.0])   # sample A: uniform line -> all step lengths equal, cv_A=0
    delta_b = np.array([10.0, 0.0])  # sample B: accelerating (t^2) line -> uneven steps

    xs_a = ts[:, None] * delta_a[None, :]
    xs_b = (ts ** 2)[:, None] * delta_b[None, :]
    xs = np.stack([xs_a, xs_b], axis=1)  # (S+1, N=2, D)
    traj = Trajectory(xs=xs, ts=ts, name="step_cv_axis_order")

    computed = step_cv(traj)
    expected_correct = (0.0 + np.sqrt(33) / 10) / 2  # per-sample CV, then batch mean (correct)
    expected_buggy = 0.2872 / 0.55  # batch-mean step lengths, then CV (the common bug)

    print(f"  computed step_cv={computed:.6f}  correct-order expected={expected_correct:.6f}  "
          f"buggy-order value={expected_buggy:.6f}")
    assert abs(computed - expected_correct) < STEP_CV_AXIS_TOL, (
        f"step_cv={computed:.6f} does not match the correct per-sample-CV-then-average "
        f"value {expected_correct:.6f} (closer to the buggy batch-mean-then-CV value "
        f"{expected_buggy:.6f}?) -- check metrics/straightness.py's axis order "
        f"(spec approval doc C-2: 'per-sample, then averaged')."
    )
    print("  step_cv computes per-sample CV then averages over the batch (correct axis order): OK")


# ---------------------------------------------------------------------------
# (c) KNNVelocityField "direct" vs "ratio" form agreement, t <= 0.9 tight,
#     t -> 1 measured-divergence (spec v3 section 1-3)
# ---------------------------------------------------------------------------
FORM_AGREEMENT_T_GRID = [0.1, 0.5, 0.9]  # asserted tightly, see near-t=1 note below
FORM_AGREEMENT_RELTOL = 0.15
# spec v3 section 1-3: measure (not tightly assert) divergence at these
# points -- 0.9 is intentionally in both lists, per v3's literal request.
T_NEAR_ONE_GRID = [0.9, 0.95, 0.99, 0.999]
# Sanity bound only -- catches an actually-broken clamp (inf/NaN or an
# absurd blowup), NOT a tight accuracy target. Measured values grow with t
# (0.08 @0.9, 0.15 @0.95, 0.74 @0.99, 8.3 @0.999); 100 gives headroom above
# that trend without being a no-op.
T_NEAR_ONE_LOOSE_BOUND = 100.0


def run_knn_form_agreement_check(seed=3):
    """Measured finding, not assumed: 'direct' and 'ratio' agree well up to
    t=0.9, but the spec's literal 't <= 0.99' turned out to be over-optimistic
    at practical finite bandwidth -- at t=0.99, the 1-t=0.01 denominator in
    'ratio' amplifies each neighbor's O(h) position mismatch (x_t_i vs z) by
    up to h/(1-t) ~= 10x (measured relative disagreement ~0.86 at h=0.1,
    still ~0.24 even shrinking h to 0.02 -- bounded by finite-pool variance,
    not eliminated by smaller h). This matches flow/nonparametric.py's own
    docstring warning that 'ratio' is 'numerically unsafe as t -> 1' and is
    exactly why 'direct' (not 'ratio') is the class's default. t=0.99 is
    measured and printed below with only a loose finite-sanity bound, not
    asserted tightly -- asserting tight agreement there would contradict
    what's actually measured (see this repo's own discipline: README (a)'s
    cosine-tail caveat, (c)'s "not statistically significant" precedent).
    """
    torch.manual_seed(seed)
    x0_noise_pool = torch.randn(KNN_POOL_SIZE, 2)
    x1_data_pool = torch.randn(KNN_POOL_SIZE, 2) * GAUSS_SIGMA + GAUSS_MU

    torch.manual_seed(seed + 1)

    knn_direct = KNNVelocityField(x0_noise_pool, x1_data_pool, h=0.1, m=KNN_M, form="direct")
    knn_ratio = KNNVelocityField(x0_noise_pool, x1_data_pool, h=0.1, m=KNN_M, form="ratio")

    def reldiff_at(t_val):
        t_marginal_var = t_val ** 2 * GAUSS_SIGMA ** 2 + (1 - t_val) ** 2
        x_grid = torch.randn(100, 2) * (t_marginal_var ** 0.5) + t_val * GAUSS_MU
        t = torch.full((x_grid.shape[0], 1), t_val)
        v_direct = knn_direct(x_grid, t)
        v_ratio = knn_ratio(x_grid, t)
        return ((v_direct - v_ratio).norm(dim=-1) / v_direct.norm(dim=-1).clamp_min(1e-6)).mean().item()

    print(f"  {'t':>6s} | {'mean reldiff (direct vs ratio)':>32s}")
    for t_val in FORM_AGREEMENT_T_GRID:
        reldiff = reldiff_at(t_val)
        print(f"  {t_val:6.2f} | {reldiff:32.4f}")
        assert reldiff < FORM_AGREEMENT_RELTOL, (
            f"KNNVelocityField 'direct' and 'ratio' forms disagree at t={t_val}: "
            f"mean relative difference {reldiff:.4f} >= {FORM_AGREEMENT_RELTOL}. "
            f"These should be the same conditional expectation up to kernel-bandwidth "
            f"approximation error (see flow/nonparametric.py's module docstring)."
        )
    print("  direct/ratio forms agree within tolerance for t in {0.1, 0.5, 0.9}: OK")

    print(f"  measured divergence near t=1 (spec v3 section 1-3 -- NOT tightly asserted,"
          f" this IS the finding, not a failure):")
    for t_val in T_NEAR_ONE_GRID:
        reldiff = reldiff_at(t_val)
        print(f"  {t_val:6.3f} | {reldiff:32.4f}")
        assert np.isfinite(reldiff) and reldiff < T_NEAR_ONE_LOOSE_BOUND, (
            f"KNNVelocityField 'ratio' form exploded (non-finite or absurdly large) at "
            f"t={t_val}: {reldiff}. Expected large-but-finite disagreement here, not a "
            f"numerical blow-up -- if this is inf/NaN, the clamp in "
            f"flow/nonparametric.py's 'ratio' branch (`denom = np.clip(1-t, 1e-6, None)`) "
            f"regressed."
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    return parser.parse_args()


def main():
    parse_args()

    print("(a) Gaussian analytic velocity field")
    check_analytic_coefficients()
    run_gaussian_model_check()
    run_knn_convergence_check()
    print()

    print("(b) Synthetic-trajectory unit tests (length_ratio / straightness / step_cv)")
    run_synthetic_trajectory_checks()
    print()

    print("(b-2) step_cv axis-order discriminator (v2.1 audit 4 -- C-3 table alone can't catch this)")
    run_step_cv_axis_order_check()
    print()

    print("(c) KNNVelocityField direct vs ratio form agreement")
    run_knn_form_agreement_check()
    print()

    print("PASS")


if __name__ == "__main__":
    main()
