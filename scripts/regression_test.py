"""Regression test: eta=1.0, n_steps=T DDIM sampling must reproduce the
week-1 DDPM ancestral sampler (ddpm.diffusion.p_sample_loop) under the same
seed and checkpoint -- this is the correctness baseline for the whole DDIM
sampler (see ddpm/sampling.py's module docstring). If this fails, nothing
built on top of ddim_step/ddim_sample can be trusted.

Usage:
    python -m scripts.regression_test --ckpt assets/model.pth
"""
import argparse

import torch
import matplotlib.pyplot as plt

from data.toy import get_toy_distribution
from ddpm.schedule import NoiseSchedule
from ddpm.model import MLPDenoiser
from ddpm.diffusion import p_sample_loop
from ddpm.sampling import ddim_sample

MAX_DIFF_THRESHOLD = 1e-2  # loose bound -- true agreement is ~1e-4 (float32 accumulation)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default="assets/model.pth")
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()

    schedule = NoiseSchedule(timesteps=args.timesteps)
    model = MLPDenoiser()
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()

    torch.manual_seed(args.seed)
    x_ddpm, _ = p_sample_loop(model, schedule, shape=(args.n_samples, 2))

    torch.manual_seed(args.seed)
    x_ddim = ddim_sample(model, schedule, shape=(args.n_samples, 2),
                          n_steps=args.timesteps, eta=1.0, tau_type="linear")

    max_abs_diff = (x_ddpm - x_ddim).abs().max().item()
    mean_abs_diff = (x_ddpm - x_ddim).abs().mean().item()
    print(f"max |ddpm - ddim(eta=1,S=T)|  = {max_abs_diff:.6e}")
    print(f"mean|ddpm - ddim(eta=1,S=T)|  = {mean_abs_diff:.6e}")
    print(f"threshold                     = {MAX_DIFF_THRESHOLD:.1e}")

    x_real = torch.as_tensor(get_toy_distribution(args.dist, args.n_samples), dtype=torch.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].scatter(x_real[:, 0], x_real[:, 1], s=3, alpha=0.5)
    axes[0].set_title(f"real ({args.dist})")
    axes[0].set_aspect("equal")

    axes[1].scatter(x_ddpm[:, 0], x_ddpm[:, 1], s=3, alpha=0.5, color="tab:orange")
    axes[1].set_title(f"week-1 DDPM p_sample_loop\n(seed={args.seed})")
    axes[1].set_aspect("equal")

    axes[2].scatter(x_ddim[:, 0], x_ddim[:, 1], s=3, alpha=0.5, color="tab:green")
    axes[2].set_title(f"ddim_sample(eta=1.0, S=T, linear)\n(seed={args.seed})")
    axes[2].set_aspect("equal")

    fig.suptitle(f"Regression test -- max|diff|={max_abs_diff:.2e}, mean|diff|={mean_abs_diff:.2e}")
    fig.tight_layout()
    out_path = f"{args.out_dir}/regression_ddpm_vs_ddim.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)

    assert max_abs_diff < MAX_DIFF_THRESHOLD, (
        f"DDIM(eta=1, S=T) diverged from DDPM ancestral sampling: "
        f"max|diff|={max_abs_diff:.6e} >= threshold={MAX_DIFF_THRESHOLD:.1e}. "
        f"This means ddim_step's sigma/indexing no longer matches DDPM's "
        f"posterior_variance/mean -- check ddpm/sampling.py against "
        f"ddpm/diffusion.py's p_sample."
    )
    print("PASS")


if __name__ == "__main__":
    main()
