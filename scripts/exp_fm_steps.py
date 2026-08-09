"""Experiment: distribution-quality vs sampling-step count, across
ddim / ddim_alpha_uniform (linear schedule) / fm, with ddpm reported
separately (spec v3 section 4). Distribution metrics only -- geometric
curvature (length_ratio/straightness/step_cv) is exp_curvature.py's job
(v3 section 2-4: don't duplicate responsibilities between the two scripts).

S in {1, 2, 5, 10, 20, 50, 100}, 3 train seeds x 3 sampling seeds (same
variance-decomposition convention as exp_curvature.py), measurement-noise
floor from metrics.floor.measurement_floor at the SAME n as the sampling
runs (README section (b)'s convention -- floor is not a universal
constant, it depends on n, so n is recorded and must match).

Usage:
    python -m scripts.exp_fm_steps
"""
import argparse
import itertools
import json
import time

import numpy as np

from data.toy import get_toy_distribution
from metrics import frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd, measurement_floor
from scripts._curvature_common import sample_final, DIST

TRAIN_SEEDS = [0, 1, 2]
SAMPLING_SEEDS = [100, 101, 102]
N_SAMPLES = 1000
S_GRID = [1, 2, 5, 10, 20, 50, 100, 1000]  # 1000 added per spec v4 section 3:
# a model-quality control point -- if the fm-vs-ddim gap survives at S=1000
# (where discretization/sampler error is ~gone for both), the gap is a
# model-convergence difference, not a sampler/path advantage.
CONDITIONS = ["ddim", "ddim_alpha_uniform", "ddim_angle_uniform", "fm"]
METRIC_NAMES = ["frechet", "energy", "mmd"]


def variance_decomposition(values_by_seed_pair):
    all_vals = list(values_by_seed_pair.values())
    mean = float(np.mean(all_vals))
    train_stds = [np.std([values_by_seed_pair[(t, s)] for t in TRAIN_SEEDS]) for s in SAMPLING_SEEDS]
    sampling_stds = [np.std([values_by_seed_pair[(t, s)] for s in SAMPLING_SEEDS]) for t in TRAIN_SEEDS]
    return mean, float(np.mean(train_stds)), float(np.mean(sampling_stds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--out-dir", type=str, default="assets")
    args = parser.parse_args()

    t_start = time.time()
    feat = IdentityFeatures()
    real = feat(get_toy_distribution(DIST, args.n_samples, random_state=999))

    print(f"floor (n={args.n_samples}, dist={DIST}):")
    floor = measurement_floor(DIST, args.n_samples, feat)
    for m in METRIC_NAMES:
        print(f"  {m}: {floor[m]:.6e}")

    results = {cond: {S: {} for S in S_GRID} for cond in CONDITIONS}
    for cond, S in itertools.product(CONDITIONS, S_GRID):
        per_metric = {m: {} for m in METRIC_NAMES}
        for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
            x_final = sample_final(cond, tseed, sseed, args.n_samples, S=S)
            gen = feat(x_final)
            per_metric["frechet"][(tseed, sseed)] = frechet_distance_from_samples(real, gen)
            per_metric["energy"][(tseed, sseed)] = energy_distance(real, gen)
            per_metric["mmd"][(tseed, sseed)] = mmd(real, gen)
        line = f"  {cond:20s} S={S:4d} "
        for m in METRIC_NAMES:
            mean, tr_std, sm_std = variance_decomposition(per_metric[m])
            results[cond][S][m] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
            line += f"| {m}={mean:.4e}(tr={tr_std:.1e},sm={sm_std:.1e}) "
        print(line)

    print("  --- ddpm (separate table) ---")
    ddpm_results = {}
    for tseed, sseed in itertools.product(TRAIN_SEEDS, SAMPLING_SEEDS):
        x_final = sample_final("ddpm", tseed, sseed, args.n_samples, S=None)
        gen = feat(x_final)
        for m, fn in zip(METRIC_NAMES, [frechet_distance_from_samples, energy_distance, mmd]):
            ddpm_results.setdefault(m, {})[(tseed, sseed)] = fn(real, gen)
    ddpm_summary = {}
    for m in METRIC_NAMES:
        mean, tr_std, sm_std = variance_decomposition(ddpm_results[m])
        ddpm_summary[m] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
        print(f"  ddpm {m}: mean={mean:.4e} (train_std={tr_std:.1e} sampling_std={sm_std:.1e})")

    # Prediction 5: small S favors fm; S>=50 differences wash out relative to floor.
    print("=== Prediction 5 ===")
    for S in S_GRID:
        row = {cond: results[cond][S]["frechet"]["mean"] for cond in CONDITIONS}
        best = min(row, key=row.get)
        clears_floor = {cond: row[cond] > 3 * floor["frechet"] for cond in CONDITIONS}
        print(f"  S={S:4d}: frechet {row} -> best={best}, clears 3x floor: {clears_floor}")
    small_S_best = min(CONDITIONS, key=lambda c: results[c][1]["frechet"]["mean"])
    p5_small_S = small_S_best == "fm"
    large_S_gap = abs(results["fm"][100]["frechet"]["mean"] - results["ddim"][100]["frechet"]["mean"])
    large_S_floor = 3 * floor["frechet"]
    p5_large_S_indistinguishable = large_S_gap < large_S_floor
    print(f"  small-S (S=1) best condition: {small_S_best} -> "
          f"{'CONFIRMED (fm best)' if p5_small_S else 'NOT CONFIRMED'}")
    print(f"  large-S (S=100) fm-vs-ddim frechet gap={large_S_gap:.4e} vs 3x floor={large_S_floor:.4e} -> "
          f"{'CONFIRMED (indistinguishable)' if p5_large_S_indistinguishable else 'NOT CONFIRMED (still distinguishable)'}")

    # spec v4 section 3: S=1000 control point -- does the fm-vs-ddim gap
    # survive where sampler/discretization error is ~gone for both?
    print("=== Section 3: S=1000 model-quality control point ===")
    gap_1000 = abs(results["fm"][1000]["frechet"]["mean"] - results["ddim"][1000]["frechet"]["mean"])
    floor_1000 = 3 * floor["frechet"]
    model_quality_diff = gap_1000 > floor_1000
    print(f"  frechet @ S=1000: fm={results['fm'][1000]['frechet']['mean']:.4e} "
          f"ddim={results['ddim'][1000]['frechet']['mean']:.4e}  gap={gap_1000:.4e} vs 3x floor={floor_1000:.4e}")
    print(f"  -> {'gap SURVIVES at S=1000: this is (at least partly) a MODEL-CONVERGENCE difference, not purely a sampler/path advantage' if model_quality_diff else 'gap CLOSES at S=1000: the small-S advantage is attributable to sampler/path, not model quality'}")

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    out = dict(S_grid=S_GRID, train_seeds=TRAIN_SEEDS, sampling_seeds=SAMPLING_SEEDS,
               n_samples=args.n_samples, dist=DIST, floor=floor, results=results,
               ddpm=ddpm_summary,
               predictions=dict(p5_small_S_best=small_S_best, p5_small_S_confirmed=p5_small_S,
                                 p5_large_S_gap=large_S_gap, p5_large_S_floor=large_S_floor,
                                 p5_large_S_confirmed=p5_large_S_indistinguishable,
                                 s1000_gap=gap_1000, s1000_floor=floor_1000,
                                 s1000_model_quality_diff=model_quality_diff),
               elapsed_sec=elapsed)
    out_path = f"{args.out_dir}/exp_fm_steps_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
