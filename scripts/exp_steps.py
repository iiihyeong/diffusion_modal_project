"""Experiment: sample quality vs sampling-step count, sweeping eta and the
tau (step-subsequence) type — DDIM's central claim in one script: **one**
trained model is reused for the entire grid below, only the sampler
(n_steps / eta / tau_type) changes between runs.

Usage:
    python -m scripts.exp_steps --ckpt assets/model_linear.pth
"""
import argparse
import itertools

import numpy as np
import torch
import matplotlib.pyplot as plt

from data.toy import get_toy_distribution
from ddpm.schedule import NoiseSchedule
from ddpm.model import MLPDenoiser
from ddpm.sampling import ddim_sample, ddim_step, make_tau, make_tau_prev
from metrics import frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd

S_GRID = [5, 10, 20, 50, 100, 1000]
ETA_GRID = [0.0, 0.2, 0.5, 1.0]
TAU_TYPES = ["linear", "quadratic"]
SAMPLE_SEEDS = [100, 101, 102]  # repeat sampling under these to get error bars
METRIC_NAMES = ["frechet", "energy", "mmd"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default="assets/model.pth",
                         help="single checkpoint reused for every (S, eta, tau_type) combo below")
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=SAMPLE_SEEDS)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def measurement_floor(dist_name: str, n_samples: int, feat, seed: int = 12345) -> dict:
    """Frechet/energy/MMD between two independent draws of the *real*
    distribution -- the noise floor a metric value has to clear before a
    difference in S/eta/tau_type means anything.
    """
    a = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed), dtype=torch.float32)
    b = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed + 1), dtype=torch.float32)
    fa, fb = feat(a), feat(b)
    return {
        "frechet": frechet_distance_from_samples(fa, fb),
        "energy": energy_distance(fa, fb),
        "mmd": mmd(fa, fb),
    }


def run_metric_grid(model, schedule, args, real_feat, feat):
    """Sweep (tau_type, eta, S), reusing `model`/`schedule` for every combo.
    Each combo is sampled under `args.sample_seeds` and reported as mean±std
    so the curves carry error bars instead of a single noisy point.
    """
    records = []
    for tau_type, eta, S in itertools.product(TAU_TYPES, ETA_GRID, S_GRID):
        per_seed = {m: [] for m in METRIC_NAMES}
        for sseed in args.sample_seeds:
            torch.manual_seed(sseed)
            x_gen = ddim_sample(model, schedule, shape=(args.n_samples, 2),
                                 n_steps=S, eta=eta, tau_type=tau_type)
            gen_feat = feat(x_gen)
            per_seed["frechet"].append(frechet_distance_from_samples(real_feat, gen_feat))
            per_seed["energy"].append(energy_distance(real_feat, gen_feat))
            per_seed["mmd"].append(mmd(real_feat, gen_feat))

        rec = dict(tau_type=tau_type, eta=eta, S=S)
        for m in METRIC_NAMES:
            arr = np.array(per_seed[m])
            rec[f"{m}_mean"] = float(arr.mean())
            rec[f"{m}_std"] = float(arr.std())
        records.append(rec)
        print(f"tau={tau_type:9s} eta={eta:.1f} S={S:4d} | "
              + "  ".join(f"{m}={rec[f'{m}_mean']:.4f}+/-{rec[f'{m}_std']:.4f}" for m in METRIC_NAMES))
    return records


def plot_metric_curves(records, floor, out_path):
    fig, axes = plt.subplots(len(TAU_TYPES), len(METRIC_NAMES),
                              figsize=(4.2 * len(METRIC_NAMES), 3.6 * len(TAU_TYPES)),
                              sharex=True)
    for i, tau_type in enumerate(TAU_TYPES):
        for j, metric in enumerate(METRIC_NAMES):
            ax = axes[i, j]
            for eta in ETA_GRID:
                rows = [r for r in records if r["tau_type"] == tau_type and r["eta"] == eta]
                xs = [r["S"] for r in rows]
                ys = [r[f"{metric}_mean"] for r in rows]
                errs = [r[f"{metric}_std"] for r in rows]
                ax.errorbar(xs, ys, yerr=errs, marker="o", markersize=4, capsize=3, label=f"eta={eta}")
            ax.axhline(floor[metric], color="gray", linestyle="--", linewidth=1,
                       label="measurement floor" if i == 0 and j == 0 else None)
            ax.set_xscale("log")
            ax.set_title(f"{metric}  ({tau_type} tau)")
            if i == len(TAU_TYPES) - 1:
                ax.set_xlabel("sampling steps S")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("DDIM sample quality vs steps (mean±std over 3 sampling seeds) — one model reused for the whole grid")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def plot_sample_grid(model, schedule, args, out_path):
    eta_subset = [0.0, 0.5, 1.0]
    s_subset = [5, 10, 20, 100]
    fig, axes = plt.subplots(len(eta_subset), len(s_subset),
                              figsize=(3 * len(s_subset), 3 * len(eta_subset)))
    for i, eta in enumerate(eta_subset):
        for j, S in enumerate(s_subset):
            torch.manual_seed(args.sample_seeds[0])
            x_gen = ddim_sample(model, schedule, shape=(args.n_samples, 2),
                                 n_steps=S, eta=eta, tau_type="linear")
            ax = axes[i, j]
            ax.scatter(x_gen[:, 0], x_gen[:, 1], s=3, alpha=0.5, color="tab:green")
            ax.set_title(f"eta={eta}, S={S}")
            ax.set_aspect("equal")
    fig.suptitle("Sample scatter grid (tau=linear)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def plot_pred_x0_amplification(model, schedule, args, out_path):
    """Diagnostic: mean ||pred_x0|| per step vs 1/sqrt(ab_t), both on a log
    axis. pred_x0 = (x_t - sqrt(1-ab_t)*eps) / sqrt(ab_t) divides by
    sqrt(ab_t), which is ~0.0063 at t=T-1 (linear schedule, T=1000) — a
    ~160x amplifier. If the two curves track each other (parallel in log
    space), the early-step pred_x0 blow-up seen in step3 is this division,
    not an unstable network. This is also why image-DDPM implementations
    clip pred_x0 to [-1, 1]; 2D toy data has no such bound so we don't.
    """
    T = schedule.timesteps
    tau = make_tau(T, T, "linear")  # full resolution: tau == [0, 1, ..., T-1]
    tau_prev = make_tau_prev(tau)

    torch.manual_seed(args.sample_seeds[0])
    x = torch.randn(args.n_samples, 2)
    t_vals, norms = [], []
    with torch.no_grad():
        for k in reversed(range(len(tau))):
            t_idx, t_prev_idx = int(tau[k]), int(tau_prev[k])
            x, pred_x0 = ddim_step(model, schedule, x, t_idx, t_prev_idx, eta=0.0)
            t_vals.append(t_idx)
            norms.append(pred_x0.norm(dim=-1).mean().item())

    t_vals = np.array(t_vals[::-1])
    norms = np.array(norms[::-1])
    inv_sqrt_ab = (1.0 / torch.sqrt(schedule.alphas_cumprod[t_vals])).numpy()

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(t_vals, norms, color="tab:blue", label="mean ||pred_x0||")
    ax1.set_yscale("log")
    ax1.set_xlabel("t")
    ax1.set_ylabel("mean ||pred_x0||", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(t_vals, inv_sqrt_ab, color="tab:red", linestyle="--", label="1/sqrt(ab_t)")
    ax2.set_yscale("log")
    ax2.set_ylabel("1/sqrt(ab_t)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("pred_x0 norm blow-up at large t tracks the 1/sqrt(alpha_bar_t) division")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def main():
    args = parse_args()

    # 모델은 이 스크립트 전체에서 단 한 번만 로드한다 — 아래 모든 (S, eta, tau_type)
    # 조합이 이 model/schedule 하나를 재사용한다는 것 자체가 DDIM 논문의 요점.
    schedule = NoiseSchedule(timesteps=args.timesteps)
    model = MLPDenoiser()
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()

    feat = IdentityFeatures()
    x_real = torch.as_tensor(get_toy_distribution(args.dist, args.n_samples), dtype=torch.float32)
    real_feat = feat(x_real)
    floor = measurement_floor(args.dist, args.n_samples, feat)
    print("measurement floor (real vs real, independent draws):", floor)

    records = run_metric_grid(model, schedule, args, real_feat, feat)
    plot_metric_curves(records, floor, f"{args.out_dir}/exp_steps_metrics.png")
    plot_sample_grid(model, schedule, args, f"{args.out_dir}/exp_steps_samples.png")
    plot_pred_x0_amplification(model, schedule, args, f"{args.out_dir}/exp_steps_predx0_amplification.png")


if __name__ == "__main__":
    main()
