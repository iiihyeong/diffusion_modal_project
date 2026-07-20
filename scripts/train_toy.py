"""Train a DDPM noise-prediction model on a 2D toy distribution.

Usage:
    python scripts/train_toy.py --dist two_moons --steps 5000
"""

import argparse

# TODO: 내가 구현
import torch
from data.toy import get_toy_distribution
from ddpm.schedule import make_schedule
from ddpm.model import MLPDenoiser
from ddpm.diffusion import training_loss
from ddpm.utils import plot_loss_curve
import matplotlib.pyplot as plt


def parse_args():
    """Parse command-line arguments for the training script.

    Returns:
        args: argparse.Namespace with fields such as:
            dist (str): toy distribution name ("two_moons", "swiss_roll",
                "8gaussians").
            n_samples (int): size of the toy dataset.
            timesteps (int): diffusion steps T.
            batch_size (int): training batch size.
            steps (int): number of training iterations.
            lr (float): learning rate.
            seed (int): random seed.
            out_dir (str): where to save checkpoints / plots.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    """Set up data, model, schedule, and optimizer; run the training loop
    (Algorithm 1) for `args.steps` iterations; periodically log loss and
    save a checkpoint + loss curve to `args.out_dir`.
    """
    args = parse_args()

    # ── 준비 ──
    torch.manual_seed(args.seed)
    x0_full = get_toy_distribution(args.dist, args.n_samples)
    x0_full = torch.as_tensor(x0_full, dtype=torch.float32)
    schedule = make_schedule(args.schedule, args.timesteps)
    model = MLPDenoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []

    # ── 학습 루프 ──
    for step in range(args.steps):
        idx = torch.randint(0, x0_full.shape[0], (args.batch_size,))
        x0 = x0_full[idx]

        loss = training_loss(model, schedule, x0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % 500 == 0:
            print(f"step {step:5d} | loss {loss.item():.4f}")

    # ── 마무리 ──
    # 체크포인트/로스 플롯 파일명에 스케줄명+시드를 반영 (스케줄 비교 + 시드 반복 실험에서
    # 서로 덮어쓰지 않도록). 1주차 산출물 assets/model.pth는 이 이름 규칙 밖이라 안전.
    tag = f"{args.schedule}_seed{args.seed}"
    torch.save(model.state_dict(), f"{args.out_dir}/model_{tag}.pth")
    plot_loss_curve(losses)                          # 그래프 그리기 (save_path 빼기)
    plt.savefig(f"{args.out_dir}/loss_{tag}.png")     # 저장은 여기서
    plt.close()


if __name__ == "__main__":
    main()
