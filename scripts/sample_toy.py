"""Sample from a trained DDPM checkpoint and visualize the result against
the target toy distribution.

Usage:
    python scripts/sample_toy.py --ckpt assets/model.pth --dist two_moons
"""

import argparse

# TODO: 내가 구현
import torch
from data.toy import get_toy_distribution
from ddpm.schedule import NoiseSchedule
from ddpm.model import MLPDenoiser
from ddpm.diffusion import p_sample_loop
from ddpm.utils import plot_2d_scatter, plot_trajectory_grid


def parse_args():
    """Parse command-line arguments for the sampling script.

    Returns:
        args: argparse.Namespace with fields such as:
            ckpt (str): path to a trained model checkpoint (*.pth).
            dist (str): toy distribution name, for reference/overlay
                comparison against generated samples.
            timesteps (int): diffusion steps T (must match training).
            n_samples (int): number of samples to generate.
            seed (int): random seed.
            out_dir (str): where to save output plots/gifs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    """Load the trained model + schedule, run the reverse sampling loop
    (Algorithm 2), and save a scatter plot (and optionally a trajectory
    grid / gif) comparing generated samples to the target distribution.
    """
    args = parse_args()

    # TODO: 내가 구현
    torch.manual_seed(args.seed)

    schedule = NoiseSchedule(timesteps=args.timesteps)

    model = MLPDenoiser()                              # 학습 때랑 같은 구조로 빈 모델 생성
    model.load_state_dict(torch.load(args.ckpt))       # 저장한 가중치 불러오기
    model.eval()                                       # 평가 모드로 전환

    x_gen, trajectory = p_sample_loop(model, schedule, shape=(args.n_samples, 2))

    x_real = get_toy_distribution(args.dist, args.n_samples)
    x_real = torch.as_tensor(x_real, dtype=torch.float32)

    import matplotlib.pyplot as plt

    # (a) 생성 샘플 vs 원본 나란히
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].scatter(x_real[:, 0], x_real[:, 1], s=3, alpha=0.5)
    axes[0].set_title("real")
    axes[0].set_aspect("equal")
    axes[1].scatter(x_gen[:, 0], x_gen[:, 1], s=3, alpha=0.5)
    axes[1].set_title("generated")
    axes[1].set_aspect("equal")
    plt.savefig(f"{args.out_dir}/samples.png")
    plt.close()


if __name__ == "__main__":
    main()
