"""Train a Flow Matching velocity model on a 2D toy distribution, with the
training setup matched to scripts/train_toy.py's DDPM setup exactly (spec
v3 section 2-1 / v3.1 preflight section 2), so any curvature/quality
difference measured against DDPM isn't just "FM trained differently":
steps=5000, batch_size=256, lr=1e-3, Adam (weight_decay=0.0), no scheduler,
MLPDenoiser(hidden_dim=128, num_layers=4, time_embed_dim=32) backbone, and
critically the SAME finite-pool data sampling scheme (train_toy.py draws
n_samples=2000 once and resamples by index every step -- NOT a fresh i.i.d.
draw per step).

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

Usage:
    python -m scripts.train_toy_fm --dist two_moons --seed 0
"""
import argparse

import torch
import matplotlib.pyplot as plt

from data.toy import get_toy_distribution
from ddpm.model import MLPDenoiser
from ddpm.utils import plot_loss_curve
from flow.model import VelocityNet
from flow.training import train_flow_matching

# Matched 1:1 to scripts/train_toy.py's defaults.
N_SAMPLES = 2000
TIMESTEPS = 1000  # T -- only used for VelocityNet's t_scale=T-1, FM itself is continuous-time
BATCH_SIZE = 256
STEPS = 5000
LR = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    x1_pool = get_toy_distribution(args.dist, N_SAMPLES)
    x1_pool = torch.as_tensor(x1_pool, dtype=torch.float32).to(args.device)

    def data_sampler(n):
        # Matches train_toy.py's x0_full[idx] scheme exactly: a FIXED pool,
        # resampled by index each step -- not a fresh i.i.d. draw per step.
        idx = torch.randint(0, x1_pool.shape[0], (n,))
        return x1_pool[idx]

    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4).to(args.device)
    model = VelocityNet(base, t_scale=TIMESTEPS - 1).to(args.device)

    losses = train_flow_matching(model, data_sampler, steps=STEPS, batch_size=BATCH_SIZE,
                                  lr=LR, weight_decay=0.0, seed=args.seed, log_every=1000)

    tag = f"{args.dist}_seed{args.seed}"
    torch.save(model.state_dict(), f"{args.out_dir}/flow_{tag}.pth")
    plot_loss_curve(losses)
    plt.savefig(f"{args.out_dir}/flow_loss_{tag}.png")
    plt.close()
    print(f"saved {args.out_dir}/flow_{tag}.pth")


if __name__ == "__main__":
    main()
