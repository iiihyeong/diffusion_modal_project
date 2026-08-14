"""Week 6 Phase 2 section 2-4 (TASK_BRIEF.md decision 11): trajectory
curvature (length_ratio / straightness / step_cv) for the latent-space FM
model, at the same fixed S=1000, N=1000 convention `scripts/exp_curvature.py`
established for the 2D-toy comparisons (spec v3 section 2-3: length_ratio/
straightness are only ever compared at a fixed S, since the discrete
polygon-length bias toward 1.0 at small S makes cross-S comparisons
meaningless).

Latent measurement is REQUIRED and always runs: 3 train-seed x 2 sampling-
seed variance decomposition (`scripts/exp_curvature.py`'s own
training_std/sampling_std split, reduced from 3 sampling seeds to 2 to keep
S=1000 forward-only trajectories -- still 6 combos total -- inside this
project's usual few-minutes-per-experiment budget; see this week's README
for the measured runtime).

Pixel comparison is CONDITIONAL (spec section 2-4 / TASK_BRIEF.md decision
11): only runs if `assets/flow_pixel_res*_seed*.pth` checkpoint(s) exist,
i.e. only if section 2-3 actually trained a pixel-space model (option A,
full or reduced budget). If section 2-3 abandoned option A for option B
(reduced resolution), NO pixel comparison is made -- comparing latent
curvature against a resolution-mismatched pixel model would be apples-to-
oranges (spec explicitly forbids this), so the correct move is to report
"pixel comparison: not done, see section 2-3" in that case (README does
this explicitly).

`scripts.generate_latent_samples.load_checkpoint` is reused as-is for BOTH
latent and pixel checkpoints -- `scripts/train_pixel_fm.py`'s checkpoint
saves the exact same key set (state_dict/data_dim/hidden_dim/num_layers/
t_scale), so no pixel-specific loader was needed (TASK_BRIEF.md code-check
result 1).

Usage:
    python -m scripts.exp_latent_curvature
    python -m scripts.exp_latent_curvature --pixel-ckpt assets/flow_pixel_res128_seed0.pth
"""
import argparse
import glob
import json
import re
import time

import numpy as np
import torch

from flow.sampling import euler_sample
from metrics import from_flow, length_ratio, straightness, step_cv
from scripts.generate_latent_samples import load_checkpoint

N_SAMPLES = 1000   # matches exp_curvature.py's N_SAMPLES
S_FIXED = 1000     # matches exp_curvature.py's S_FIXED

# euler_sample(..., return_trajectory=True) keeps every one of the S_FIXED+1
# intermediate states in memory -- (S_FIXED+1) * N * data_dim float32
# elements. At N_SAMPLES=1000 this is ~4.1GB for latent (data_dim=1024) and
# was fine. Pixel's data_dim is 48x larger (49152 vs 1024), so the SAME
# N_SAMPLES=1000 would need ~197GB and segfaults (observed during Phase 2:
# the first pixel measure_trajectory call crashed the process, exit 139).
# PIXEL_N_SAMPLES keeps the raw trajectory to a few GB with headroom for the
# 2-3x transient copies metric functions make on top of it. This means the
# latent-vs-pixel curvature comparison uses different N per side -- stated
# explicitly in the compare_report output/README rather than silently
# mismatched, since it affects each side's own sampling noise (not the S
# convention itself, which stays fixed at S_FIXED for both).
PIXEL_N_SAMPLES = 20
LATENT_TRAIN_SEEDS = [0, 1, 2]
LATENT_SAMPLING_SEEDS = [100, 101]   # reduced from exp_curvature.py's 3 -- see module docstring
METRIC_NAMES = ["length_ratio", "straightness", "straightness_norm", "step_cv"]

PIXEL_CKPT_GLOB = "assets/flow_pixel_res*_seed*.pth"
PIXEL_CKPT_RE = re.compile(r"flow_pixel_res(\d+)_seed(\d+)\.pth$")


def measure_trajectory(ckpt_path: str, n_samples: int, S: int, sampling_seed: int, name: str):
    model, payload = load_checkpoint(ckpt_path)
    data_dim = payload["data_dim"]
    torch.manual_seed(sampling_seed)
    x0_noise = torch.randn(n_samples, data_dim)
    t0 = time.time()
    with torch.no_grad():
        _, traj = euler_sample(model, x0_noise, S=S, return_trajectory=True)
    dt = time.time() - t0
    ts = np.linspace(0.0, 1.0, S + 1)
    trajectory = from_flow(traj, ts, name=name)
    return trajectory, dt


def trajectory_metrics(traj) -> dict:
    return dict(
        length_ratio=length_ratio(traj),
        straightness=straightness(traj),
        straightness_norm=straightness(traj, normalize=True),
        step_cv=step_cv(traj),
    )


def variance_decomposition(values_by_seed_pair: dict, train_seeds: list, sampling_seeds: list):
    """Same decomposition as scripts/exp_curvature.py's function of the same
    name: training_std = mean over sampling_seeds of (std across
    train_seeds); sampling_std = mean over train_seeds of (std across
    sampling_seeds)."""
    all_vals = list(values_by_seed_pair.values())
    mean = float(np.mean(all_vals))

    train_stds = [np.std([values_by_seed_pair[(tseed, sseed)] for tseed in train_seeds])
                  for sseed in sampling_seeds]
    training_std = float(np.mean(train_stds))

    sampling_stds = [np.std([values_by_seed_pair[(tseed, sseed)] for sseed in sampling_seeds])
                      for tseed in train_seeds]
    sampling_std = float(np.mean(sampling_stds))

    return mean, training_std, sampling_std


def measure_latent(n_samples: int, out_dir: str):
    print(f"=== latent curvature: S={S_FIXED}, N={n_samples}, "
          f"train_seeds={LATENT_TRAIN_SEEDS}, sampling_seeds={LATENT_SAMPLING_SEEDS} ===")
    per_pair = {m: {} for m in METRIC_NAMES}
    total_dt = 0.0
    for tseed in LATENT_TRAIN_SEEDS:
        ckpt = f"{out_dir}/flow_latent_scale_and_center_seed{tseed}.pth"
        for sseed in LATENT_SAMPLING_SEEDS:
            traj, dt = measure_trajectory(ckpt, n_samples, S_FIXED, sseed, name=f"latent_fm_seed{tseed}")
            total_dt += dt
            m = trajectory_metrics(traj)
            for name, val in m.items():
                per_pair[name][(tseed, sseed)] = val
            print(f"  train_seed={tseed} sampling_seed={sseed} ({dt:.1f}s): "
                  + " ".join(f"{k}={v:.4f}" for k, v in m.items()))

    results = {}
    for name in METRIC_NAMES:
        mean, tr_std, sm_std = variance_decomposition(per_pair[name], LATENT_TRAIN_SEEDS, LATENT_SAMPLING_SEEDS)
        results[name] = dict(mean=mean, training_std=tr_std, sampling_std=sm_std)
        print(f"  [{name}] mean={mean:.4f}  train_std={tr_std:.4f}  sampling_std={sm_std:.4f}")
    print(f"  total euler_sample wall time: {total_dt:.1f}s")
    return results


def discover_pixel_checkpoints(explicit: str = None) -> list:
    if explicit:
        return [explicit]
    return sorted(glob.glob(PIXEL_CKPT_GLOB))


def measure_pixel(ckpts: list, n_samples: int):
    print(f"\n=== pixel curvature: S={S_FIXED}, N={n_samples}, checkpoints={ckpts} ===")
    per_ckpt_metrics = []
    resolutions = set()
    for ckpt in ckpts:
        match = PIXEL_CKPT_RE.search(ckpt)
        res, seed = (match.group(1), match.group(2)) if match else ("?", "?")
        resolutions.add(res)
        traj, dt = measure_trajectory(ckpt, n_samples, S_FIXED, sampling_seed=100, name=f"pixel_fm_res{res}_seed{seed}")
        m = trajectory_metrics(traj)
        per_ckpt_metrics.append(m)
        print(f"  {ckpt} ({dt:.1f}s): " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))

    if len(resolutions) > 1:
        print(f"  WARNING: mixed pixel resolutions in {ckpts} ({resolutions}) -- results below average across them")

    results = {}
    for name in METRIC_NAMES:
        vals = [m[name] for m in per_ckpt_metrics]
        results[name] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)), n_seeds=len(vals))
        print(f"  [{name}] mean={results[name]['mean']:.4f}  std={results[name]['std']:.4f}  n_seeds={len(vals)}")
    return results, sorted(resolutions)


def compare_report(latent_results: dict, pixel_results: dict, pixel_resolutions: list):
    print(f"\n=== latent vs pixel: is the latent trajectory straighter? "
          f"(N differs: latent={N_SAMPLES}, pixel={PIXEL_N_SAMPLES} -- see PIXEL_N_SAMPLES "
          f"comment, S={S_FIXED} is the same for both) ===")
    # straightness_norm is included alongside raw straightness on purpose (found during
    # verification): metrics/straightness.py's own docstring says raw `straightness` is NOT
    # scale/dimension invariant, and normalize=True exists specifically to be "comparable
    # across datasets" -- latent (data_dim=1024) vs pixel (data_dim=49152, 48x larger) is
    # exactly that situation. Raw straightness and straightness_norm can (and here, do) point
    # in OPPOSITE directions; reporting only the raw number would silently pick whichever
    # answer raw happens to give, without disclosing that the dimension-appropriate metric
    # disagrees. See README Week 6 (i) for the reconciliation.
    verdicts = {}
    for name in ["length_ratio", "straightness", "straightness_norm"]:
        lat_mean = latent_results[name]["mean"]
        lat_floor = max(latent_results[name]["training_std"], latent_results[name]["sampling_std"])
        pix_mean = pixel_results[name]["mean"]
        pix_floor = pixel_results[name]["std"]
        diff = abs(lat_mean - pix_mean)
        floor = max(lat_floor, pix_floor)
        sig = diff > floor
        lower = lat_mean < pix_mean
        if not sig:
            verdict = "NOT CONFIRMED (no significant difference)"
        elif lower:
            verdict = "CONFIRMED (latent straighter)"
        else:
            verdict = "OPPOSITE (pixel straighter, significant)"
        verdicts[name] = verdict
        print(f"  [{name}] latent={lat_mean:.4f} (floor={lat_floor:.4f})  pixel(res={pixel_resolutions})="
              f"{pix_mean:.4f} (floor={pix_floor:.4f})  diff={diff:.4f}  -> {verdict}")
    return verdicts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--pixel-ckpt", type=str, default=None,
                         help="explicit pixel checkpoint path; if omitted, auto-discover "
                              "assets/flow_pixel_res*_seed*.pth and skip pixel comparison "
                              "entirely if none exist")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    latent_results = measure_latent(args.n_samples, args.out_dir)

    pixel_ckpts = discover_pixel_checkpoints(args.pixel_ckpt)
    pixel_results, pixel_resolutions, compare_verdicts = None, None, None
    if pixel_ckpts:
        pixel_results, pixel_resolutions = measure_pixel(pixel_ckpts, PIXEL_N_SAMPLES)
        compare_verdicts = compare_report(latent_results, pixel_results, pixel_resolutions)
    else:
        print("\npixel comparison: NOT DONE -- no assets/flow_pixel_res*_seed*.pth checkpoints found. "
              "See section 2-3 (scripts/exp_pixel_vs_latent_steptime.py's decision) for why: either "
              "option A was abandoned in favor of option B (resolution mismatch would make a pixel "
              "comparison apples-to-oranges, spec forbids it) or pixel training simply wasn't run.")

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    out = dict(
        S_fixed=S_FIXED, n_samples_latent=args.n_samples, n_samples_pixel=PIXEL_N_SAMPLES,
        latent_train_seeds=LATENT_TRAIN_SEEDS, latent_sampling_seeds=LATENT_SAMPLING_SEEDS,
        latent=latent_results,
        pixel=pixel_results, pixel_checkpoints=pixel_ckpts, pixel_resolutions=pixel_resolutions,
        compare_verdicts=compare_verdicts,
        elapsed_sec=elapsed,
    )
    out_path = f"{args.out_dir}/exp_latent_curvature_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
