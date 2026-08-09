"""Experiment: trajectory curvature comparison across DDPM/DDIM/DDIM-alpha
uniform/FM (spec v3 section 3). Two separate measurements (v3 section 2-3 --
length_ratio/straightness are only ever compared at fixed S=1000, since the
discrete polygon length is always <= the true arc length and biases toward
1.0 at small S; step_cv is compared across the S grid instead):

  Measurement 1 (fixed S=1000): length_ratio + straightness for ddim (linear,
    eta=0) and fm. ddpm excluded (stochastic, not a flow); ddim_alpha_uniform
    is ALSO evaluated here (see NOTE below) even though v3's own measurement-1
    table lists only {ddim, fm} -- needed to test prediction 2, which
    compares ddim_alpha_uniform's length_ratio/straightness against ddim's,
    and section 2-3 says those two metrics are only ever read at S=1000.

  Measurement 2 (S grid): step_cv only, for ddim / ddim_alpha_uniform / fm.
    ddpm reported in a separate table (never compared on the same axis, per
    v3 section 3's prediction 4 / this repo's own precedent for stochastic
    vs ODE samplers).

3 train seeds x 3 sampling seeds throughout (v3 section 2-2): training
variance = std across train seeds, holding each sampling seed fixed then
averaged; sampling variance = std across sampling seeds, holding each train
seed fixed then averaged. A condition difference only counts as real if it
clears both.

--tau-clip-start sensitivity (v3 section 2-5) is run for ddim_alpha_uniform
on both linear and cosine schedules.

Usage:
    python -m scripts.exp_curvature
"""
import argparse
import itertools
import json
import time

import numpy as np

from metrics import length_ratio, straightness, step_cv
from scripts._curvature_common import sample_trajectory, TIMESTEPS

TRAIN_SEEDS = [0, 1, 2]
SAMPLING_SEEDS = [100, 101, 102]
N_SAMPLES = 1000
S_GRID = [5, 10, 20, 50, 100]
S_FIXED = 1000
CLIP_START_GRID = [None, 1e-3, 1e-2]


def variance_decomposition(values_by_seed_pair):
    """values_by_seed_pair: dict[(train_seed, sampling_seed)] -> float.
    Returns (mean, training_std, sampling_std) per v3 section 2-2:
    training_std = mean over sampling_seeds of (std across train_seeds);
    sampling_std = mean over train_seeds of (std across sampling_seeds).
    """
    all_vals = list(values_by_seed_pair.values())
    mean = float(np.mean(all_vals))

    train_stds = []
    for sseed in SAMPLING_SEEDS:
        col = [values_by_seed_pair[(tseed, sseed)] for tseed in TRAIN_SEEDS]
        train_stds.append(np.std(col))
    training_std = float(np.mean(train_stds))

    sampling_stds = []
    for tseed in TRAIN_SEEDS:
        row = [values_by_seed_pair[(tseed, sseed)] for sseed in SAMPLING_SEEDS]
        sampling_stds.append(np.std(row))
    sampling_std = float(np.mean(sampling_stds))

    return mean, training_std, sampling_std


def _chord_and_path(traj):
    """spec v4 section 1-1: length_ratio's numerator/denominator, reported
    separately, plus E||z1-z0||^2 (paper Theorem 3.5's transport-cost
    quantity) computed as mean_n ||z_S-z_0||^2 -- NOT (mean chord)^2."""
    xs = traj.xs
    step_lengths = np.linalg.norm(xs[1:] - xs[:-1], axis=-1)  # (S, N)
    path_length_per_n = step_lengths.sum(axis=0)  # (N,)
    chord_per_n = np.linalg.norm(xs[-1] - xs[0], axis=-1)  # (N,)
    return dict(mean_path_length=float(path_length_per_n.mean()),
                mean_chord_length=float(chord_per_n.mean()),
                e_chord_sq=float((chord_per_n ** 2).mean()))


def measurement_1(n_samples):
    """Fixed S=1000: length_ratio / straightness (+normalized) for ddim and
    fm (primary table), plus ddim_alpha_uniform and ddim_angle_uniform
    (prediction-2/2' support, see module docstring NOTE). Also reports the
    section-1-1 decomposition (path length / chord length / E||z1-z0||^2)
    since length_ratio's numerator and denominator both vary by condition
    (spec v4 section 1-1)."""
    print(f"=== Measurement 1: flow-level curvature, S={S_FIXED} ===")
    conditions = ["ddim", "ddim_alpha_uniform", "ddim_angle_uniform", "fm"]
    results = {}
    for cond in conditions:
        per_pair = {"length_ratio": {}, "straightness": {}, "straightness_norm": {}}
        decomp_pair = {"mean_path_length": {}, "mean_chord_length": {}, "e_chord_sq": {}}
        for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
            traj = sample_trajectory(cond, tseed, sseed, n_samples, S=S_FIXED)
            per_pair["length_ratio"][(tseed, sseed)] = length_ratio(traj)
            per_pair["straightness"][(tseed, sseed)] = straightness(traj)
            per_pair["straightness_norm"][(tseed, sseed)] = straightness(traj, normalize=True)
            decomp = _chord_and_path(traj)
            for k, v in decomp.items():
                decomp_pair[k][(tseed, sseed)] = v
        results[cond] = {}
        for metric_name, vals in per_pair.items():
            mean, tr_std, sm_std = variance_decomposition(vals)
            results[cond][metric_name] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
            print(f"  {cond:20s} {metric_name:18s} mean={mean:.4f}  train_std={tr_std:.4f}  sampling_std={sm_std:.4f}")
        for metric_name, vals in decomp_pair.items():
            mean, tr_std, sm_std = variance_decomposition(vals)
            results[cond][metric_name] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
            print(f"  {cond:20s} {metric_name:18s} mean={mean:.4f}  train_std={tr_std:.4f}  sampling_std={sm_std:.4f}")
    return results


def measurement_2(n_samples):
    """S grid: step_cv only, for ddim / ddim_alpha_uniform / ddim_angle_uniform / fm; ddpm separate."""
    print(f"=== Measurement 2: sampler-level step_cv, S in {S_GRID} ===")
    conditions = ["ddim", "ddim_alpha_uniform", "ddim_angle_uniform", "fm"]
    results = {cond: {} for cond in conditions}
    for cond, S in itertools.product(conditions, S_GRID):
        per_pair = {}
        for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
            traj = sample_trajectory(cond, tseed, sseed, n_samples, S=S)
            per_pair[(tseed, sseed)] = step_cv(traj)
        mean, tr_std, sm_std = variance_decomposition(per_pair)
        results[cond][S] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
        print(f"  {cond:20s} S={S:4d}  step_cv mean={mean:.4f}  train_std={tr_std:.4f}  sampling_std={sm_std:.4f}")

    print("  --- ddpm (separate table, NOT comparable to the ODE conditions above) ---")
    ddpm_results = {}
    for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
        traj = sample_trajectory("ddpm", tseed, sseed, n_samples, S=None)
        ddpm_results[(tseed, sseed)] = dict(length_ratio=length_ratio(traj), straightness=straightness(traj))
    lr_vals = {k: v["length_ratio"] for k, v in ddpm_results.items()}
    s_vals = {k: v["straightness"] for k, v in ddpm_results.items()}
    lr_mean, lr_tr, lr_sm = variance_decomposition(lr_vals)
    s_mean, s_tr, s_sm = variance_decomposition(s_vals)
    print(f"  ddpm  length_ratio mean={lr_mean:.4f} (train_std={lr_tr:.4f} sampling_std={lr_sm:.4f})")
    print(f"  ddpm  straightness mean={s_mean:.4f} (train_std={s_tr:.4f} sampling_std={s_sm:.4f})")

    return results, dict(length_ratio=dict(mean=lr_mean, training_std=lr_tr, sampling_std=lr_sm),
                          straightness=dict(mean=s_mean, training_std=s_tr, sampling_std=s_sm))


def tau_clip_sensitivity(n_samples):
    """v3 section 2-5: --tau-clip-start sensitivity for alpha_uniform, both
    linear and cosine schedules, at S=20 (small S, where the cosine tail's
    extreme sqrt(ab) is most likely to dominate the linspace) and S=100
    (larger S, sanity check that the effect shrinks)."""
    print("=== --tau-clip-start sensitivity (ddim_alpha_uniform, linear vs cosine) ===")
    results = {}
    for schedule_name, S in itertools.product(["linear", "cosine"], [20, 100]):
        cond = "ddim_alpha_uniform" if schedule_name == "linear" else "ddim_alpha_uniform_cosine"
        for clip in CLIP_START_GRID:
            vals_lr, vals_s = [], []
            for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
                traj = sample_trajectory(cond, tseed, sseed, n_samples, S=S, tau_clip_start=clip)
                vals_lr.append(length_ratio(traj))
                vals_s.append(straightness(traj))
            key = f"{schedule_name}_S{S}_clip{clip}"
            results[key] = dict(length_ratio_mean=float(np.mean(vals_lr)),
                                 straightness_mean=float(np.mean(vals_s)))
            print(f"  {schedule_name:8s} S={S:4d} clip={str(clip):8s} "
                  f"length_ratio={np.mean(vals_lr):10.4f}  straightness={np.mean(vals_s):14.4f}")
    return results


def clears_variance(a, b):
    diff = abs(a["mean"] - b["mean"])
    floor = max(a["training_std"], a["sampling_std"], b["training_std"], b["sampling_std"])
    return diff, floor, diff > floor


def _step_cv_comparison(m2_step_cv, cond, baseline="ddim"):
    diffs = {}
    for S in S_GRID:
        a, b = m2_step_cv[cond][S], m2_step_cv[baseline][S]
        diff, floor, sig = clears_variance(a, b)
        diffs[S] = (diff, floor, sig, a["mean"] < b["mean"])
    return diffs


def predictions_report(m1, m2_step_cv, m2_ddpm):
    print("=== Predictions (spec v4) ===")
    ddim_lr, ddim_s = m1["ddim"]["length_ratio"], m1["ddim"]["straightness"]
    fm_lr, fm_s = m1["fm"]["length_ratio"], m1["fm"]["straightness"]
    au_lr, au_s = m1["ddim_alpha_uniform"]["length_ratio"], m1["ddim_alpha_uniform"]["straightness"]
    ang_lr, ang_s = m1["ddim_angle_uniform"]["length_ratio"], m1["ddim_angle_uniform"]["straightness"]

    # --- Prediction 1 (revised, v4 section 1): straightness should be much
    # lower for fm (k=1 buys constant-speed, per the paper's own Fig 2(b)/
    # Fig 3 progression -- NOT straightness geometry at k=1). length_ratio is
    # NOT expected to be lower yet; report the chord/path decomposition
    # (section 1-1) to show WHY, rather than treating it as a pass/fail.
    p1_s_diff, p1_s_floor, p1_s_sig = clears_variance(fm_s, ddim_s)
    p1_verdict = fm_s["mean"] < ddim_s["mean"] and p1_s_sig
    print(f"  Prediction 1 (revised -- fm's straightness << ddim's; length_ratio NOT expected "
          f"lower at k=1 per paper Fig 2(b)/3, reserved for reflow/3-B): "
          f"fm_s={fm_s['mean']:.4f} ddim_s={ddim_s['mean']:.4f} (diff={p1_s_diff:.4f} vs floor={p1_s_floor:.4f}) "
          f"-> {'CONFIRMED' if p1_verdict else 'NOT CONFIRMED'}")
    print(f"  Section 1-1 decomposition (path length / chord length / E||z1-z0||^2):")
    for cond in ["ddim", "fm"]:
        pl, cl, e2 = m1[cond]["mean_path_length"], m1[cond]["mean_chord_length"], m1[cond]["e_chord_sq"]
        print(f"    {cond:6s} path={pl['mean']:.4f}  chord={cl['mean']:.4f}  E||z1-z0||^2={e2['mean']:.4f}")
    thm35_diff, thm35_floor, thm35_sig = clears_variance(m1["fm"]["e_chord_sq"], m1["ddim"]["e_chord_sq"])
    thm35_lower = m1["fm"]["e_chord_sq"]["mean"] < m1["ddim"]["e_chord_sq"]["mean"]
    print(f"    Theorem 3.5 check (fm's E||z1-z0||^2 < ddim's, transport cost): "
          f"diff={thm35_diff:.4f} vs floor={thm35_floor:.4f} -> "
          f"{'CONFIRMED (fm lower)' if (thm35_sig and thm35_lower) else 'NOT CONFIRMED'}")

    # --- Prediction 2' (v4 section 2): angle_uniform should LOWER step_cv
    # vs linear (opposite direction from alpha_uniform); length_ratio/
    # straightness ~unchanged (same flow, different quadrature).
    p2_lr_diff, p2_lr_floor, p2_lr_sig = clears_variance(ang_lr, ddim_lr)
    p2_geometry_unchanged = not p2_lr_sig
    ang_step_cv_diffs = _step_cv_comparison(m2_step_cv, "ddim_angle_uniform", "ddim")
    ang_all_sig_lower = all(sig and lower for _, _, sig, lower in ang_step_cv_diffs.values())
    print(f"  Prediction 2' (angle_uniform vs ddim -- length_ratio ~unchanged, step_cv LOWER): "
          f"length_ratio diff={p2_lr_diff:.4f} vs floor={p2_lr_floor:.4f} "
          f"({'unchanged' if p2_geometry_unchanged else 'CHANGED'})")
    for S, (diff, floor, sig, lower) in ang_step_cv_diffs.items():
        print(f"    S={S:4d}: step_cv diff={diff:.4f} vs floor={floor:.4f} -> "
              f"{'significantly lower' if (sig and lower) else 'NOT significantly lower'}")
    p2prime_verdict = p2_geometry_unchanged and ang_all_sig_lower
    print(f"  -> Prediction 2': {'CONFIRMED' if p2prime_verdict else 'NOT CONFIRMED (see per-S detail; likely pred_x0 amplification, not geometry -- see _step_profile_diagnostic)'}")

    # alpha_uniform kept as documented negative result (v4 section 2-4).
    au_step_cv_diffs = _step_cv_comparison(m2_step_cv, "ddim_alpha_uniform", "ddim")
    au_all_sig_higher = all(sig and not lower for _, _, sig, lower in au_step_cv_diffs.values())
    print(f"  alpha_uniform negative result (v4 2-4): step_cv significantly HIGHER than ddim at every S: "
          f"{au_all_sig_higher}")

    print(f"  Prediction 4 (ddpm length_ratio very large, noise-dominated, not comparable): "
          f"ddpm length_ratio mean={m2_ddpm['length_ratio']['mean']:.4f} "
          f"vs ddim={ddim_lr['mean']:.4f} / fm={fm_lr['mean']:.4f} -> "
          f"{'CONFIRMED (much larger)' if m2_ddpm['length_ratio']['mean'] > 3 * max(ddim_lr['mean'], fm_lr['mean']) else 'CHECK MANUALLY'}")

    return dict(p1_verdict=p1_verdict, p2prime_verdict=p2prime_verdict,
                p1_detail=dict(s_diff=p1_s_diff, s_floor=p1_s_floor,
                                thm35_diff=thm35_diff, thm35_floor=thm35_floor, thm35_sig=thm35_sig and thm35_lower),
                p2prime_detail=dict(lr_diff=p2_lr_diff, lr_floor=p2_lr_floor, step_cv=ang_step_cv_diffs),
                alpha_uniform_negative_result=au_all_sig_higher)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    m1 = measurement_1(args.n_samples)
    m2_step_cv, m2_ddpm = measurement_2(args.n_samples)
    clip_sensitivity = tau_clip_sensitivity(args.n_samples)
    predictions = predictions_report(m1, m2_step_cv, m2_ddpm)

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    out = dict(
        S_fixed=S_FIXED, S_grid=S_GRID, train_seeds=TRAIN_SEEDS, sampling_seeds=SAMPLING_SEEDS,
        n_samples=args.n_samples,
        measurement_1=m1, measurement_2_step_cv=m2_step_cv, measurement_2_ddpm=m2_ddpm,
        tau_clip_sensitivity=clip_sensitivity, predictions=predictions, elapsed_sec=elapsed,
    )
    out_path = f"{args.out_dir}/exp_curvature_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
