"""Experiment: DDIM encoding-decoding reconstruction (DDIM paper §5.4).

At eta=0 the reverse process is a deterministic ODE, hence invertible:
    x_0 --ddim_encode--> x_T --ddim_sample(x_T=...)--> x_0_recon

Sweeps the step count S and checks that reconstruction MSE drops
monotonically as S grows (paper Table 2) -- the encode/decode step
functions are first-order approximations of the same continuous ODE in
opposite directions, so they only agree exactly in the limit of many
steps.

Usage:
    python -m scripts.exp_reconstruction --ckpt assets/model.pth
"""
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt

from data.toy import get_toy_distribution
from ddpm.schedule import NoiseSchedule
from ddpm.model import MLPDenoiser
from ddpm.sampling import ddim_encode, ddim_sample

S_GRID = [10, 20, 50, 100, 200, 500, 1000]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default="assets/model.pth")
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    schedule = NoiseSchedule(timesteps=args.timesteps)
    model = MLPDenoiser()
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()

    x0 = torch.as_tensor(get_toy_distribution(args.dist, args.n_samples, random_state=args.seed),
                          dtype=torch.float32)

    mse_per_S = []
    recon_by_S = {}
    for S in S_GRID:
        x_T = ddim_encode(model, schedule, x0, n_steps=S, tau_type="linear")
        x0_recon = ddim_sample(model, schedule, shape=x0.shape, n_steps=S, eta=0.0,
                                tau_type="linear", x_T=x_T)
        mse = ((x0 - x0_recon) ** 2).mean().item()
        mse_per_S.append(mse)
        recon_by_S[S] = x0_recon
        print(f"S={S:4d} | per-dim MSE(x0, x0_recon) = {mse:.6f}")

    monotonic = all(mse_per_S[i] >= mse_per_S[i + 1] for i in range(len(mse_per_S) - 1))
    print(f"monotonically non-increasing in S: {monotonic}")

    # ── MSE vs S ──
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(S_GRID, mse_per_S, marker="o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("encode/decode steps S")
    ax.set_ylabel("per-dim MSE(x0, x0_recon)")
    ax.set_title("DDIM reconstruction error vs steps (eta=0)")
    fig.tight_layout()
    fig.savefig(f"{args.out_dir}/exp_reconstruction_mse.png", dpi=120)
    plt.close(fig)
    print("saved", f"{args.out_dir}/exp_reconstruction_mse.png")

    # ── original vs reconstructed overlay, worst vs best S ──
    s_worst, s_best = S_GRID[0], S_GRID[-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, S in zip(axes, [s_worst, s_best]):
        x0_recon = recon_by_S[S]
        ax.scatter(x0[:, 0], x0[:, 1], s=10, alpha=0.6, color="tab:blue", label="original x0")
        ax.scatter(x0_recon[:, 0], x0_recon[:, 1], s=10, alpha=0.6, color="tab:red", marker="x", label="reconstructed")
        ax.set_title(f"S={S}, MSE={mse_per_S[S_GRID.index(S)]:.5f}")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
    fig.suptitle("DDIM encode->decode reconstruction: original vs reconstructed")
    fig.tight_layout()
    fig.savefig(f"{args.out_dir}/exp_reconstruction_overlay.png", dpi=120)
    plt.close(fig)
    print("saved", f"{args.out_dir}/exp_reconstruction_overlay.png")


if __name__ == "__main__":
    main()
