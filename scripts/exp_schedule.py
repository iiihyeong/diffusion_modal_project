"""Experiment: does the cosine noise schedule (vs. linear) change sample
quality?

Unlike exp_steps.py, this *does* require retraining: the schedule is baked
into q_sample's alphas_cumprod during training, so eta/S alone can't
isolate its effect. `model_{schedule}_seed{k}.pth` is trained by shelling
out to scripts/train_toy.py once per (schedule, train_seed) pair, with
identical steps/hyperparameters -- only --schedule and --seed differ.

A single seed can't tell "the schedule matters" apart from "that one run
got lucky/unlucky", so this repeats over TRAIN_SEEDS and separates two
different sources of variance:
  - training variance: same schedule, different training seed (different
    init/data order), each scored with the same sampling seed.
  - sampling variance: same trained model, different sampling noise seed.
Both are reported against a measurement-noise floor (Frechet/energy/MMD
between two independent draws of the *real* distribution) -- if a
schedule's spread overlaps that floor, "no measurable difference" is the
correct conclusion, not evidence of a bug.

Usage:
    python -m scripts.exp_schedule
    python -m scripts.exp_schedule --skip-train   # reuse existing checkpoints
"""
import argparse
import itertools
import subprocess
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

from data.toy import get_toy_distribution
from ddpm.schedule import make_schedule
from ddpm.model import MLPDenoiser
from ddpm.sampling import ddim_sample
from metrics import frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd

SCHEDULES = ["linear", "cosine"]
METRIC_NAMES = ["frechet", "energy", "mmd"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=5000, help="training iterations (shared across all runs)")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2],
                         help="one model trained per (schedule, train_seed) pair")
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[100, 101, 102],
                         help="repeat sampling under these seeds to measure sampling variance")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--skip-train", action="store_true", help="reuse existing model_{schedule}_seed{k}.pth instead of retraining")
    return parser.parse_args()


def train_one(schedule_name: str, seed: int, args) -> str:
    ckpt_path = f"{args.out_dir}/model_{schedule_name}_seed{seed}.pth"
    if args.skip_train:
        print(f"[skip-train] reusing {ckpt_path}")
        return ckpt_path

    cmd = [
        sys.executable, "-m", "scripts.train_toy",
        "--schedule", schedule_name,
        "--dist", args.dist,
        "--timesteps", str(args.timesteps),
        "--steps", str(args.steps),
        "--seed", str(seed),
        "--out-dir", args.out_dir,
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return ckpt_path


def plot_alphas_cumprod_curves(out_path: str, T: int):
    """Improved DDPM Fig. 5 reproduction -- needs no training."""
    lin = make_schedule("linear", T)
    cos = make_schedule("cosine", T)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(lin.alphas_cumprod.numpy(), label="linear")
    ax.plot(cos.alphas_cumprod.numpy(), label="cosine")
    ax.set_xlabel("t")
    ax.set_ylabel("alpha_bar_t")
    ax.set_title("alpha_bar_t: linear vs cosine (Improved DDPM Fig.5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def measurement_floor(dist_name: str, n_samples: int, feat, seed: int = 12345) -> dict:
    """Frechet/energy/MMD between two independent draws of the *real*
    distribution -- the noise floor any genuine schedule difference has to
    clear before it means anything.
    """
    a = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed), dtype=torch.float32)
    b = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed + 1), dtype=torch.float32)
    fa, fb = feat(a), feat(b)
    return dict(
        frechet=frechet_distance_from_samples(fa, fb),
        energy=energy_distance(fa, fb),
        mmd=mmd(fa, fb),
    )


def sample_and_score(model, schedule, args, real_feat, feat, sample_seed: int) -> dict:
    torch.manual_seed(sample_seed)
    x_gen = ddim_sample(model, schedule, shape=(args.n_samples, 2),
                         n_steps=args.timesteps, eta=1.0, tau_type="linear")
    gen_feat = feat(x_gen)
    return dict(
        frechet=frechet_distance_from_samples(real_feat, gen_feat),
        energy=energy_distance(real_feat, gen_feat),
        mmd=mmd(real_feat, gen_feat),
    )


def load_model(schedule_name: str, ckpt: str, args):
    schedule = make_schedule(schedule_name, args.timesteps)
    model = MLPDenoiser()
    model.load_state_dict(torch.load(ckpt))
    model.eval()
    return model, schedule


def print_summary(records: list, label: str, floor: dict) -> dict:
    print(f"\n-- {label} --")
    header = f"{'schedule':10s} | " + " | ".join(f"{m:>16s}" for m in METRIC_NAMES)
    print(header)

    stats = {}
    for schedule_name in SCHEDULES:
        rows = [r for r in records if r["schedule"] == schedule_name]
        s = {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))) for m in METRIC_NAMES}
        stats[schedule_name] = s
        line = f"{schedule_name:10s} | " + " | ".join(f"{s[m][0]:.4f}+/-{s[m][1]:.4f}" for m in METRIC_NAMES)
        print(line)
    print(f"{'floor':10s} | " + " | ".join(f"{floor[m]:16.4f}" for m in METRIC_NAMES))

    for m in METRIC_NAMES:
        lin_mean, lin_std = stats["linear"][m]
        cos_mean, cos_std = stats["cosine"][m]
        gap = abs(lin_mean - cos_mean)
        spread_overlaps = gap < (lin_std + cos_std)
        both_near_floor = max(lin_mean, cos_mean) < 3 * floor[m]
        if spread_overlaps or both_near_floor:
            verdict = "NO SIGNIFICANT DIFFERENCE"
        else:
            verdict = f"linear vs cosine differ ({'cosine' if cos_mean < lin_mean else 'linear'} lower)"
        print(f"  [{m}] {verdict}  (|mean diff|={gap:.4f}, floor={floor[m]:.4f})")
    return stats


def plot_variance(train_records: list, sample_records: list, floor: dict, out_path: str):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, len(METRIC_NAMES), figsize=(4.2 * len(METRIC_NAMES), 3.6 * 2), sharex=True)
    colors = {"linear": "tab:orange", "cosine": "tab:green"}

    for row, (records, label) in enumerate([
        (train_records, "training variance\n(3 models/schedule, fixed sample seed)"),
        (sample_records, "sampling variance\n(1 model/schedule, 3 sample seeds)"),
    ]):
        for col, m in enumerate(METRIC_NAMES):
            ax = axes[row, col]
            for i, schedule_name in enumerate(SCHEDULES):
                vals = [r[m] for r in records if r["schedule"] == schedule_name]
                xs = i + rng.uniform(-0.06, 0.06, len(vals))
                ax.scatter(xs, vals, color=colors[schedule_name], alpha=0.8, zorder=3)
                ax.hlines(np.mean(vals), i - 0.18, i + 0.18, color="black", linewidth=2, zorder=4)
            ax.axhline(floor[m], color="gray", linestyle="--", linewidth=1, label="measurement floor" if row == 0 and col == 0 else None)
            ax.set_xticks(range(len(SCHEDULES)))
            ax.set_xticklabels(SCHEDULES)
            ax.set_title(m if row == 0 else "")
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("linear vs cosine -- seed-repeated, vs measurement-noise floor")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def compare_samples_visual(models_by_schedule: dict, args, x_real, out_path: str):
    """One representative sample scatter per schedule (first train seed),
    just for a visual gut check alongside the quantitative variance plot.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].scatter(x_real[:, 0], x_real[:, 1], s=3, alpha=0.5, color="tab:blue")
    axes[0].set_title("real")
    axes[0].set_aspect("equal")

    for ax, schedule_name in zip(axes[1:], SCHEDULES):
        model, schedule = models_by_schedule[schedule_name]
        torch.manual_seed(args.sample_seeds[0])
        x_gen = ddim_sample(model, schedule, shape=(args.n_samples, 2),
                             n_steps=args.timesteps, eta=1.0, tau_type="linear")
        ax.scatter(x_gen[:, 0], x_gen[:, 1], s=3, alpha=0.5,
                   color="tab:orange" if schedule_name == "linear" else "tab:green")
        ax.set_title(f"{schedule_name} (train_seed={args.train_seeds[0]})")
        ax.set_aspect("equal")

    fig.suptitle("linear vs cosine -- one representative sample each (see exp_schedule_variance.png for the real comparison)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)


def main():
    args = parse_args()

    plot_alphas_cumprod_curves(f"{args.out_dir}/exp_schedule_alpha_bar_curves.png", args.timesteps)

    feat = IdentityFeatures()
    x_real = torch.as_tensor(get_toy_distribution(args.dist, args.n_samples), dtype=torch.float32)
    real_feat = feat(x_real)
    floor = measurement_floor(args.dist, args.n_samples, feat)
    print("measurement floor (real vs real, independent draws):", floor)

    # ── train every (schedule, train_seed) combo ──
    ckpts = {}
    for schedule_name, seed in itertools.product(SCHEDULES, args.train_seeds):
        ckpts[(schedule_name, seed)] = train_one(schedule_name, seed, args)

    # ── training variance: one sample per model, fixed sampling seed ──
    train_records = []
    for (schedule_name, seed), ckpt in ckpts.items():
        model, schedule = load_model(schedule_name, ckpt, args)
        m = sample_and_score(model, schedule, args, real_feat, feat, sample_seed=args.sample_seeds[0])
        train_records.append(dict(schedule=schedule_name, train_seed=seed, **m))

    # ── sampling variance: one model per schedule (first train seed), multiple sample seeds ──
    sample_records = []
    models_by_schedule = {}
    for schedule_name in SCHEDULES:
        ckpt = ckpts[(schedule_name, args.train_seeds[0])]
        model, schedule = load_model(schedule_name, ckpt, args)
        models_by_schedule[schedule_name] = (model, schedule)
        for sseed in args.sample_seeds:
            m = sample_and_score(model, schedule, args, real_feat, feat, sample_seed=sseed)
            sample_records.append(dict(schedule=schedule_name, sample_seed=sseed, **m))

    print_summary(train_records, "training variance (different training seed)", floor)
    print_summary(sample_records, "sampling variance (same model, different sampling seed)", floor)

    plot_variance(train_records, sample_records, floor, f"{args.out_dir}/exp_schedule_variance.png")
    compare_samples_visual(models_by_schedule, args, x_real, f"{args.out_dir}/exp_schedule_samples.png")


if __name__ == "__main__":
    main()
