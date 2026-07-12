"""Sample from a trained DDPM checkpoint and visualize the result against
the target toy distribution.

Usage:
    python scripts/sample_toy.py --ckpt assets/model.pth --dist two_moons
"""

import argparse

# TODO: 내가 구현
# import torch
# from data.toy import get_toy_distribution
# from ddpm.schedule import NoiseSchedule
# from ddpm.model import MLPDenoiser
# from ddpm.diffusion import p_sample_loop
# from ddpm.utils import plot_2d_scatter, plot_trajectory_grid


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
    # 1. seed everything
    # 2. build schedule: ddpm.schedule.NoiseSchedule(...)
    # 3. build model: ddpm.model.MLPDenoiser(...), load state dict from args.ckpt
    # 4. sample: ddpm.diffusion.p_sample_loop(...)
    # 5. compare against data.toy.get_toy_distribution(args.dist, ...)
    # 6. save plots (ddpm.utils.plot_2d_scatter / plot_trajectory_grid) to args.out_dir
    raise NotImplementedError


if __name__ == "__main__":
    main()
