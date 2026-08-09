"""Reflow experiment (spec v5 section 3): does reflow actually straighten
FM's path (Theorem 3.7), and is any improvement reflow-SPECIFIC or just a
byproduct of additional training? Three conditions per k:

  reflow_k : flow.reflow.reflow -- k deterministic-coupling retrain rounds
             (generate_pairs from the current model, retrain on that pairing).
  longer_k : CONTROL. Same total additional training steps as reflow_k, but
             continuing ordinary independent-coupling training
             (flow.training.train_flow_matching) on the real data pool --
             coupling never changes. If longer_k also straightens the path,
             reflow has no effect beyond extra training.
  knn_k    : flow.nonparametric.KNNVelocityField, reflowed via repeated
             generate_pairs + rebuild (no training, no approximation error
             from gradient descent) -- the "clean" theoretical curve to
             compare reflow_k's neural-net approximation error against.

k=0 baseline: the 20000-step FM checkpoints from exp_convergence.py
(spec v5 section 2-3's confirmed 3-B training budget).

Usage:
    python -m scripts.exp_reflow
    python -m scripts.exp_reflow --k-max 1   # pipeline/timing check first
"""
import argparse
import copy
import itertools
import json
import time

import numpy as np
import torch

from data.toy import get_toy_distribution
from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.training import train_flow_matching
from flow.reflow import generate_pairs, reflow as reflow_fn
from flow.nonparametric import KNNVelocityField
from flow.sampling import euler_sample
from metrics import (Trajectory, from_flow, length_ratio, straightness, step_cv,
                      frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd)

DIST = "two_moons"
T_SCALE = 999
TRAIN_SEEDS = [0, 1, 2]
N_PAIRS = 2000
PAIR_S = 100
STEPS_PER_K = 2000
BATCH_SIZE = 256
LR = 1e-3
S_EVAL_FIXED = 1000
DIST_S_GRID = [1, 2, 5, 1000]
KNN_H = 0.2
KNN_M = 200
N_EVAL_SAMPLES = 300  # reduced from 1000: KNNVelocityField's per-step cost is
                       # O(N_query * pool_size), and evaluate() calls S=1000
                       # solves repeatedly across k*condition*seed -- see
                       # evaluate()'s docstring for the timing this fixes


def load_k0_model(train_seed):
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)
    model.load_state_dict(torch.load(f"assets/flow_{DIST}_seed{train_seed}_conv20000.pth"))
    model.eval()
    return model


def make_data_sampler(train_seed_offset):
    x1_pool = torch.as_tensor(get_toy_distribution(DIST, 2000, random_state=1000 + train_seed_offset),
                               dtype=torch.float32)

    def sampler(n):
        idx = torch.randint(0, x1_pool.shape[0], (n,))
        return x1_pool[idx]
    return sampler


def build_longer_k_models(model0, train_seed, k_max):
    """Control: continue ordinary independent-coupling training for
    STEPS_PER_K more steps at each k, same total budget as reflow_k."""
    models = [model0]
    current = copy.deepcopy(model0)
    sampler = make_data_sampler(train_seed)
    for k in range(1, k_max + 1):
        train_flow_matching(current, sampler, steps=STEPS_PER_K, batch_size=BATCH_SIZE,
                             lr=LR, weight_decay=0.0, seed=1000 * train_seed + k, log_every=0)
        models.append(copy.deepcopy(current))
    return models


def build_knn_k_fields(model0, train_seed, k_max):
    """knn_k: k=0 is an independent-coupling pool (fresh noise paired with
    real data, matching the SAME notion of 'independent coupling' the FM
    model's own k=0 training used), then repeated generate_pairs+rebuild."""
    torch.manual_seed(2000 + train_seed)
    x1_data = torch.as_tensor(get_toy_distribution(DIST, N_PAIRS, random_state=2000 + train_seed),
                               dtype=torch.float32)
    x0_noise = torch.randn(N_PAIRS, 2)
    fields = [KNNVelocityField(x0_noise, x1_data, h=KNN_H, m=KNN_M)]
    current = fields[0]
    for k in range(1, k_max + 1):
        x0_new, x1_new = generate_pairs(current, N_PAIRS, S=PAIR_S, seed=3000 * train_seed + k)
        current = KNNVelocityField(x0_new, x1_new, h=KNN_H, m=KNN_M)
        fields.append(current)
    return fields


@torch.no_grad()
def evaluate(velocity_fn, sampling_seed, real_feat, feat):
    """length_ratio/straightness/step_cv at S=1000, distribution metrics at DIST_S_GRID.

    Reuses the S=1000 curvature trajectory's endpoint for the S=1000
    distribution-metric point instead of resolving it a second time --
    KNNVelocityField's O(S * N_query * pool_size) cost makes a duplicate
    1000-step solve expensive (this was the dominant cost in the k=0,1
    pipeline-timing check: ~900s for just 2 k-values, almost entirely
    KNNVelocityField's S=1000 evaluations).
    """
    torch.manual_seed(sampling_seed)
    x0_noise = torch.randn(N_EVAL_SAMPLES, 2)
    z_final, traj = euler_sample(velocity_fn, x0_noise, S=S_EVAL_FIXED, return_trajectory=True)
    ts = torch.linspace(0.0, 1.0, S_EVAL_FIXED + 1).numpy()
    trajectory = from_flow(traj, ts, name="reflow_eval")
    curvature = dict(length_ratio=length_ratio(trajectory), straightness=straightness(trajectory),
                      step_cv=step_cv(trajectory),
                      e_chord_sq=float(np.mean(np.linalg.norm(trajectory.xs[-1] - trajectory.xs[0], axis=-1) ** 2)))

    dist_metrics = {}
    for S in DIST_S_GRID:
        if S == S_EVAL_FIXED:
            x_gen = z_final  # reuse -- same seed, same S, avoid a second 1000-step solve
        else:
            torch.manual_seed(sampling_seed + S)
            x0 = torch.randn(N_EVAL_SAMPLES, 2)
            x_gen = euler_sample(velocity_fn, x0, S=S)
        gen_feat = feat(x_gen)
        dist_metrics[S] = dict(frechet=frechet_distance_from_samples(real_feat, gen_feat),
                                energy=energy_distance(real_feat, gen_feat),
                                mmd=mmd(real_feat, gen_feat))
    return curvature, dist_metrics


COST_NOTE = "backward pass costed as 2x forward when computing total_fwd_equiv (standard compute-accounting rule of thumb)"


def compute_cumulative_cost(k_max):
    """Deterministic (no seed dependence -- same hyperparameters every
    iteration/seed) cumulative compute cost through reflow depth k, in
    explicitly labeled units (spec v6 section 1, fixing the earlier bug
    where cost was accumulated per-(seed,cond) inside the evaluation loop
    and ended up recording the same marginal per-iteration value at every
    k instead of a running total).

    Returns: dict[cond][k] -> {"pair_gen_forward", "train_forward",
        "train_backward", "total_fwd_equiv", "note"}.
    """
    cost = {"reflow": {}, "longer": {}, "knn": {}}
    for k in range(k_max + 1):
        reflow_pair_fwd = k * N_PAIRS * PAIR_S
        reflow_train_fwd = k * STEPS_PER_K * BATCH_SIZE
        reflow_train_bwd = k * STEPS_PER_K * BATCH_SIZE
        cost["reflow"][k] = dict(
            pair_gen_forward=reflow_pair_fwd, train_forward=reflow_train_fwd,
            train_backward=reflow_train_bwd,
            total_fwd_equiv=reflow_pair_fwd + reflow_train_fwd + 2 * reflow_train_bwd,
            note=COST_NOTE)

        longer_train_fwd = k * STEPS_PER_K * BATCH_SIZE
        longer_train_bwd = k * STEPS_PER_K * BATCH_SIZE
        cost["longer"][k] = dict(
            pair_gen_forward=0, train_forward=longer_train_fwd, train_backward=longer_train_bwd,
            total_fwd_equiv=longer_train_fwd + 2 * longer_train_bwd,
            note=COST_NOTE)

        knn_pair_fwd = k * N_PAIRS * PAIR_S
        cost["knn"][k] = dict(
            pair_gen_forward=knn_pair_fwd, train_forward=0, train_backward=0,
            total_fwd_equiv=knn_pair_fwd, note=COST_NOTE)

    # Regression guard: cumulative cost must be non-decreasing in k for
    # every condition (this is exactly the invariant the original bug
    # violated -- it recorded the same marginal value at every k).
    for cond in cost:
        vals = [cost[cond][k]["total_fwd_equiv"] for k in range(k_max + 1)]
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), (
            f"cost['{cond}']['total_fwd_equiv'] is not monotonically non-decreasing in k: {vals}"
        )
        if k_max > 0:
            assert vals[-1] > vals[0], f"cost['{cond}'] did not increase at all from k=0 to k={k_max}: {vals}"
    return cost


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    feat = IdentityFeatures()
    real = feat(get_toy_distribution(DIST, N_EVAL_SAMPLES, random_state=999))

    results = {"reflow": {}, "longer": {}, "knn": {}}

    for train_seed in TRAIN_SEEDS:
        print(f"=== train_seed={train_seed} ===")
        model0 = load_k0_model(train_seed)

        t0 = time.time()
        reflow_models = reflow_fn(model0, k_max=args.k_max, mode="finetune", n_pairs=N_PAIRS,
                                   pair_S=PAIR_S, train_steps=STEPS_PER_K, batch_size=BATCH_SIZE,
                                   lr=LR, seed=4000 * train_seed, log_every=0)
        print(f"  reflow_k models trained in {time.time() - t0:.1f}s")

        t0 = time.time()
        longer_models = build_longer_k_models(model0, train_seed, args.k_max)
        print(f"  longer_k models trained in {time.time() - t0:.1f}s")

        t0 = time.time()
        knn_fields = build_knn_k_fields(model0, train_seed, args.k_max)
        print(f"  knn_k fields built in {time.time() - t0:.1f}s")

        for cond, objs in [("reflow", reflow_models), ("longer", longer_models), ("knn", knn_fields)]:
            for k, obj in enumerate(objs):
                curvature, dist_metrics = evaluate(obj, sampling_seed=100 + train_seed, real_feat=real, feat=feat)
                results[cond].setdefault(k, {}).setdefault("curvature", []).append(curvature)
                results[cond].setdefault(k, {}).setdefault("dist", []).append(dist_metrics)
                print(f"  {cond:8s} k={k}: length_ratio={curvature['length_ratio']:.4f} "
                      f"straightness={curvature['straightness']:.4f} step_cv={curvature['step_cv']:.4f} "
                      f"e_chord_sq={curvature['e_chord_sq']:.4f}  "
                      f"frechet@S=1={dist_metrics[1]['frechet']:.4e} @S=1000={dist_metrics[1000]['frechet']:.4e}")

    print("\n=== Summary (mean +/- std over train seeds) ===")
    summary = {}
    for cond in results:
        summary[cond] = {}
        for k in sorted(results[cond]):
            curv_list = results[cond][k]["curvature"]
            dist_list = results[cond][k]["dist"]
            curv_summary = {}
            for metric in ["length_ratio", "straightness", "step_cv", "e_chord_sq"]:
                vals = [c[metric] for c in curv_list]
                curv_summary[metric] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))
            dist_summary = {}
            for S in DIST_S_GRID:
                dist_summary[S] = {}
                for m in ["frechet", "energy", "mmd"]:
                    vals = [d[S][m] for d in dist_list]
                    dist_summary[S][m] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))
            summary[cond][k] = dict(curvature=curv_summary, distribution=dist_summary)
            print(f"  {cond:8s} k={k}: length_ratio={curv_summary['length_ratio']['mean']:.4f}"
                  f"(+-{curv_summary['length_ratio']['std']:.4f})  "
                  f"e_chord_sq={curv_summary['e_chord_sq']['mean']:.4f}(+-{curv_summary['e_chord_sq']['std']:.4f})  "
                  f"step_cv={curv_summary['step_cv']['mean']:.4f}(+-{curv_summary['step_cv']['std']:.4f})  "
                  f"frechet@1000={dist_summary[1000]['frechet']['mean']:.4e}(+-{dist_summary[1000]['frechet']['std']:.4e})")

    cost = compute_cumulative_cost(args.k_max)
    print("\n=== Cumulative cost (total_fwd_equiv, backward=2x forward) ===")
    for cond in cost:
        print(f"  {cond:8s} " + "  ".join(f"k={k}:{cost[cond][k]['total_fwd_equiv']:.3g}" for k in sorted(cost[cond])))

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    out = dict(k_max=args.k_max, train_seeds=TRAIN_SEEDS, steps_per_k=STEPS_PER_K, n_pairs=N_PAIRS,
               pair_S=PAIR_S, knn_h=KNN_H, knn_m=KNN_M, summary=summary, cost=cost, elapsed_sec=elapsed)
    out_path = f"{args.out_dir}/exp_reflow_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
