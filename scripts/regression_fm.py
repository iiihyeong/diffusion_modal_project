"""Regression tests for Flow Matching (flow/) and its DDPM/DDIM trajectory
adapter (metrics/trajectory.py), analogous to scripts/regression_test.py.
Three checks (Week 4 spec section 4.2), plus a fourth performed as part of
Phase 1 verification and re-reported here for the record (spec 4.2 item 4):

  1. Round-trip invariance: metrics.trajectory.from_ddpm must not change a
     ddim_sample trajectory's endpoints, and must produce ts monotonically
     increasing on [0, 1] with ts[0]=0, ts[-1]=1.
  2. 1-step Euler = conditional average: for a well-trained FM model,
     euler_sample(..., S=1) collapses toward the data mean regardless of
     the starting noise -- this is the correct behavior (paper Fig. 5's
     N=1 observation: v_theta(x0_noise, t=0) approx= E[X1] - x0_noise for
     an independent coupling, so z_1_pred = x0_noise + v approx= E[X1],
     constant), not a bug, and is asserted as such.
  3. Time-dependence diagnostic (the FM analogue of week 1's network-
     collapse check): ratio = Var_over_t(v) / Var_over_x(v) must clear a
     floor, else the model is ignoring t. A weak, model-agnostic version
     runs on a real-data-trained model; a strong version (spec 4.2 item 3:
     "가능하면 그쪽으로") checks the *shape* of v_theta(x, t)'s t-dependence
     against the closed-form analytic curve (spec 4.1a) for the Gaussian
     case, where the true t-dependence is known exactly.
  4. alpha_uniform must not have broken scripts/regression_test.py -- run
     that script separately; this file does not duplicate it.

Usage:
    python -m scripts.regression_fm
"""
import argparse

import numpy as np
import torch

from data.toy import get_toy_distribution
from ddpm.model import MLPDenoiser
from ddpm.schedule import NoiseSchedule
from ddpm.sampling import ddim_sample, make_tau
from flow.model import VelocityNet
from flow.training import train_flow_matching
from flow.sampling import euler_sample
from metrics import Trajectory, from_ddpm

T_SCALE = 999
GAUSS_MU = torch.tensor([1.5, -1.0])
GAUSS_SIGMA = 0.5


# ---------------------------------------------------------------------------
# 1. Round-trip invariance of from_ddpm
# ---------------------------------------------------------------------------
def check_from_ddpm_roundtrip(ckpt_path, dist, timesteps, n_samples, seed):
    schedule = NoiseSchedule(timesteps=timesteps)
    model = MLPDenoiser()
    model.load_state_dict(torch.load(ckpt_path))
    model.eval()

    torch.manual_seed(seed)
    n_steps = 20
    _, trajectory = ddim_sample(model, schedule, shape=(n_samples, 2), n_steps=n_steps,
                                 eta=0.0, tau_type="linear", return_trajectory=True)
    # Reproduce the exact tau ddim_sample used internally -- make_tau is
    # deterministic given (n_steps, T, tau_type, schedule), no RNG involved.
    tau = make_tau(n_steps, schedule.timesteps, "linear", schedule=schedule)

    traj = from_ddpm(trajectory, tau, schedule.timesteps, name="ddim_roundtrip")

    xs_first_orig = trajectory[0].detach().cpu().numpy()
    xs_last_orig = trajectory[-1].detach().cpu().numpy()

    assert np.array_equal(traj.xs[0], xs_first_orig), (
        "from_ddpm changed the trajectory's first point (x_T) -- endpoints must pass through unchanged."
    )
    assert np.array_equal(traj.xs[-1], xs_last_orig), (
        "from_ddpm changed the trajectory's last point (x_0) -- endpoints must pass through unchanged."
    )
    assert np.all(np.diff(traj.ts) > 0), f"from_ddpm's ts is not strictly increasing: {traj.ts}"
    assert traj.ts[0] == 0.0, f"from_ddpm's ts[0] should be exactly 0.0, got {traj.ts[0]}"
    assert traj.ts[-1] == 1.0, f"from_ddpm's ts[-1] should be exactly 1.0, got {traj.ts[-1]}"
    assert traj.xs.shape[0] == len(tau) + 1, (
        f"from_ddpm's output length {traj.xs.shape[0]} != len(tau)+1={len(tau) + 1}"
    )
    print(f"  endpoints unchanged, ts monotonic in [0,1] (ts[0]={traj.ts[0]}, ts[-1]={traj.ts[-1]}), "
          f"len(xs)={traj.xs.shape[0]} == len(tau)+1={len(tau) + 1}: OK")


# ---------------------------------------------------------------------------
# 2. 1-step Euler = conditional average
# ---------------------------------------------------------------------------
ONE_STEP_TRAIN_STEPS = 3000
ONE_STEP_BATCH = 256
ONE_STEP_LR = 2e-3
ONE_STEP_N_EVAL = 2000
ONE_STEP_MEAN_TOL = 0.15  # |mean(z_1_pred) - mean(real)|, absolute (data lives in ~[-1,1])
ONE_STEP_STD_RATIO_MAX = 0.5  # std(z_1_pred)/std(real) per-dim must be well below 1


def train_toy_fm_model(dist, seed=0, steps=ONE_STEP_TRAIN_STEPS):
    torch.manual_seed(seed)
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)

    def data_sampler(n):
        return torch.as_tensor(get_toy_distribution(dist, n, random_state=None), dtype=torch.float32)

    train_flow_matching(model, data_sampler, steps=steps, batch_size=ONE_STEP_BATCH,
                         lr=ONE_STEP_LR, seed=seed, log_every=0)
    model.eval()
    return model


def check_one_step_euler_collapses_to_mean(model, dist, seed):
    torch.manual_seed(seed + 100)
    x0_noise = torch.randn(ONE_STEP_N_EVAL, 2)
    with torch.no_grad():
        z_1_pred = euler_sample(model, x0_noise, S=1)

    x_real = torch.as_tensor(get_toy_distribution(dist, ONE_STEP_N_EVAL, random_state=seed + 200), dtype=torch.float32)

    mean_pred = z_1_pred.mean(dim=0)
    mean_real = x_real.mean(dim=0)
    std_pred = z_1_pred.std(dim=0)
    std_real = x_real.std(dim=0)
    mean_diff = (mean_pred - mean_real).abs().max().item()
    std_ratio = (std_pred / std_real.clamp_min(1e-6)).max().item()

    print(f"  mean(z_1_pred)={mean_pred.tolist()}  mean(real)={mean_real.tolist()}  "
          f"max|diff|={mean_diff:.4f} (tolerance {ONE_STEP_MEAN_TOL})")
    print(f"  std(z_1_pred)={std_pred.tolist()}  std(real)={std_real.tolist()}  "
          f"max ratio={std_ratio:.4f} (tolerance {ONE_STEP_STD_RATIO_MAX})")

    # NOT a bug: S=1 Euler literally computes x0_noise + v_theta(x0_noise, 0),
    # and for an independent coupling v_theta(x,0) approx= E[X1]-x, so the
    # x0_noise terms cancel and every sample lands near the same point
    # (paper Fig. 5, N=1). A collapsed, low-variance cluster near the data
    # mean is the CORRECT one-step behavior, not underfitting.
    assert mean_diff < ONE_STEP_MEAN_TOL, (
        f"S=1 Euler samples' mean is too far from the real data mean "
        f"(max|diff|={mean_diff:.4f} >= {ONE_STEP_MEAN_TOL}) -- expected them to "
        f"cluster near E[X1] per paper Fig. 5's N=1 observation."
    )
    assert std_ratio < ONE_STEP_STD_RATIO_MAX, (
        f"S=1 Euler samples are not tightly clustered (std ratio {std_ratio:.4f} >= "
        f"{ONE_STEP_STD_RATIO_MAX}) -- expected them to collapse toward a point mass "
        f"at E[X1], much tighter than the real data spread."
    )
    print("  S=1 Euler samples cluster near the data mean with low variance: OK (expected, not a bug)")


# ---------------------------------------------------------------------------
# 3. Time-dependence diagnostic (FM collapse detector)
# ---------------------------------------------------------------------------
COLLAPSE_T_GRID = np.linspace(0.05, 0.95, 19)
COLLAPSE_RATIO_MIN = 0.02  # weak/model-agnostic floor: near 0 means v ignores t
GAUSS_SHAPE_TRAIN_STEPS = 3000
GAUSS_SHAPE_RELERR_TOL = 0.3  # shape-tracking, looser than fm_sanity's pointwise check


def check_time_dependence_weak(model, dist, seed):
    """Model-agnostic collapse check: does v_theta actually vary with t by
    more than it varies with x, on a fixed set of query points? Works for
    any FM model, no analytic ground truth required.
    """
    torch.manual_seed(seed + 300)
    x_grid = torch.as_tensor(get_toy_distribution(dist, 50, random_state=seed + 300), dtype=torch.float32)

    v_by_t = []
    with torch.no_grad():
        for t_val in COLLAPSE_T_GRID:
            t = torch.full((x_grid.shape[0], 1), float(t_val))
            v_by_t.append(model(x_grid, t))
    v_stack = torch.stack(v_by_t, dim=0)  # (n_t, n_x, D)

    var_over_t = v_stack.var(dim=0, unbiased=False).mean().item()  # var across t, avg over (x, D)
    var_over_x = v_stack.var(dim=1, unbiased=False).mean().item()  # var across x, avg over (t, D)
    ratio = var_over_t / max(var_over_x, 1e-12)

    print(f"  Var_over_t(v)={var_over_t:.4f}  Var_over_x(v)={var_over_x:.4f}  ratio={ratio:.4f} "
          f"(floor {COLLAPSE_RATIO_MIN})")
    assert ratio > COLLAPSE_RATIO_MIN, (
        f"Time-dependence ratio {ratio:.4f} <= floor {COLLAPSE_RATIO_MIN} -- the model's "
        f"velocity output barely varies with t at all, i.e. it has collapsed to ignoring "
        f"t (the FM analogue of week 1's network-collapse bug -- see flow/model.py's "
        f"per-layer time injection, which this test exists to catch a regression of)."
    )
    print("  weak/model-agnostic t-dependence check: OK")


def check_time_dependence_strong_analytic(seed):
    """Strong version (spec 4.2 item 3, 'possible where the ground truth is
    known'): train on the Gaussian case (spec 4.1a) and compare the model's
    v_theta(x, t)'s SHAPE as t varies, at a fixed x, against the exact
    analytic curve v*(x, t) -- not just "does it vary at all" (the weak
    version) but "does it vary the RIGHT way".
    """
    torch.manual_seed(seed + 400)
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)

    def data_sampler(n):
        return torch.randn(n, 2) * GAUSS_SIGMA + GAUSS_MU

    train_flow_matching(model, data_sampler, steps=GAUSS_SHAPE_TRAIN_STEPS, batch_size=256,
                         lr=2e-3, seed=seed + 400, log_every=0)
    model.eval()

    # Evaluate at a fixed representative point (the data mean is a natural
    # choice: it's on-distribution across the whole t range, since
    # E[X_t] = t*mu + (1-t)*0 -- close to mu itself is a reasonable query
    # for all t, unlike an arbitrary fixed point that would be off-distribution
    # for some t (see fm_sanity.py's per-t grid fix for the same issue).
    x_fixed = GAUSS_MU.unsqueeze(0)
    with torch.no_grad():
        v_pred_by_t, v_star_by_t = [], []
        for t_val in COLLAPSE_T_GRID:
            t = torch.full((1, 1), float(t_val))
            v_pred_by_t.append(model(x_fixed, t)[0])
            coef = (t_val * GAUSS_SIGMA ** 2 - (1 - t_val)) / (t_val ** 2 * GAUSS_SIGMA ** 2 + (1 - t_val) ** 2)
            v_star_by_t.append(GAUSS_MU + coef * (x_fixed[0] - t_val * GAUSS_MU))

    v_pred = torch.stack(v_pred_by_t, dim=0)  # (n_t, D)
    v_star = torch.stack(v_star_by_t, dim=0)  # (n_t, D)

    # Compare the *shape* of the t-dependence: subtract each curve's own
    # mean-over-t before comparing, so a small constant offset (bias) doesn't
    # mask whether the model tracks the analytic curve's actual variation.
    pred_centered = v_pred - v_pred.mean(dim=0, keepdim=True)
    star_centered = v_star - v_star.mean(dim=0, keepdim=True)
    shape_relerr = (pred_centered - star_centered).norm() / star_centered.norm().clamp_min(1e-6)

    print(f"  shape relative error (v_theta(x_fixed,t) vs analytic v*(x_fixed,t), t-mean removed) "
          f"= {shape_relerr.item():.4f} (tolerance {GAUSS_SHAPE_RELERR_TOL})")
    assert shape_relerr.item() < GAUSS_SHAPE_RELERR_TOL, (
        f"Model's v_theta(x,t) t-dependence shape diverges from the known analytic curve: "
        f"relative error {shape_relerr.item():.4f} >= {GAUSS_SHAPE_RELERR_TOL}. In the "
        f"Gaussian case the true t-dependence is known exactly (spec 4.1a), so a large "
        f"mismatch here is a real regression, not approximation noise."
    )
    print("  strong/analytic t-dependence-shape check: OK")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default="assets/model.pth",
                         help="existing DDPM checkpoint, used only for the from_ddpm round-trip check")
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    print("(1) from_ddpm round-trip invariance")
    check_from_ddpm_roundtrip(args.ckpt, args.dist, args.timesteps, args.n_samples, args.seed)
    print()

    print(f"(2) 1-step Euler = conditional average (training a fresh FM model on {args.dist})")
    fm_model = train_toy_fm_model(args.dist, seed=args.seed)
    check_one_step_euler_collapses_to_mean(fm_model, args.dist, args.seed)
    print()

    print("(3) time-dependence diagnostic (collapse detection)")
    check_time_dependence_weak(fm_model, args.dist, args.seed)
    check_time_dependence_strong_analytic(args.seed)
    print()

    print("(4) alpha_uniform regression -- run `python -m scripts.regression_test` "
          "separately and confirm it still PASSes (not duplicated here).")
    print()
    print("PASS")


if __name__ == "__main__":
    main()
