"""Train a DDPM noise-prediction model on a 2D toy distribution.

Usage:
    python scripts/train_toy.py --dist two_moons --steps 5000
"""

import argparse

# TODO: 내가 구현
# import torch
# from data.toy import get_toy_distribution
# from ddpm.schedule import NoiseSchedule
# from ddpm.model import MLPDenoiser
# from ddpm.diffusion import training_loss
# from ddpm.utils import plot_loss_curve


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

    # TODO: 내가 구현
    # 1. seed everything
    # 2. build toy dataset: data.toy.get_toy_distribution(...)
    # 3. build schedule: ddpm.schedule.NoiseSchedule(...)
    # 4. build model: ddpm.model.MLPDenoiser(...)
    # 5. build optimizer (e.g. torch.optim.Adam)
    # 6. training loop: sample batch -> ddpm.diffusion.training_loss(...) -> backward -> step
    # 7. log losses, save checkpoint (*.pth) and loss curve plot
    raise NotImplementedError


if __name__ == "__main__":
    main()
