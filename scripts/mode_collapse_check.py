"""Mode-collapse sensitivity check: does each metric notice one moon missing?

Fréchet distance only compares mean/covariance, so it can be fooled by a
collapsed distribution whose first two moments still look plausible.
Energy distance and MMD look at the full sample geometry, so this checks
whether they react more strongly, in relative terms, to this one specific
distortion (two_moons collapsed onto a single moon) than Fréchet distance
does -- the reason metrics/divergence.py exists alongside metrics/frechet.py.

A same-order-of-magnitude reference perturbation (X + [2.0, 0.0], the same
shift used in scripts/metrics_sanity.py) is included so "reacts more" can
be read as a relative ratio, not just raw units. This is one distortion on
one 2D toy distribution, not a general sensitivity ranking across metrics
-- don't extrapolate the exact ratio below to other distortions/datasets.

Usage:
    python -m scripts.mode_collapse_check
"""
import argparse

import numpy as np
from sklearn.datasets import make_moons

from metrics import frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd

METRIC_NAMES = ["frechet", "energy", "mmd"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def scores(a, b):
    return dict(
        frechet=frechet_distance_from_samples(a, b),
        energy=energy_distance(a, b),
        mmd=mmd(a, b),
    )


def main():
    args = parse_args()

    # Same preprocessing as data/toy.py's sample_two_moons, but keeping the
    # per-point labels (which sample_two_moons discards) so we can collapse
    # onto a single moon.
    x, labels = make_moons(n_samples=args.n_samples, noise=args.noise, random_state=args.seed)
    x = x.astype(np.float32)
    x -= x.mean(axis=0, keepdims=True)
    x /= np.abs(x).max()

    feat = IdentityFeatures()
    full = feat(x)
    one_moon = feat(x[labels == 0])
    shifted = feat(x + np.array([2.0, 0.0], dtype=np.float32))

    cases = {
        "mode collapse (one moon vs full)": scores(full, one_moon),
        "reference: X + [2.0, 0.0] shift": scores(full, shifted),
    }

    print(f"full: n={full.shape[0]}, one_moon (collapsed): n={one_moon.shape[0]}")
    print()
    print(f"{'case':38s} | {'frechet':>10s} | {'energy':>10s} | {'mmd':>10s}")
    for name, s in cases.items():
        print(f"{name:38s} | {s['frechet']:10.4f} | {s['energy']:10.4f} | {s['mmd']:10.4f}")

    mc = cases["mode collapse (one moon vs full)"]
    ref = cases["reference: X + [2.0, 0.0] shift"]

    print()
    print("relative reactivity (mode-collapse value / shift-reference value):")
    print("higher = that metric reacts more strongly to mode collapse, relative to a same-scale shift")
    reactivity = {m: mc[m] / ref[m] for m in METRIC_NAMES}
    for m in METRIC_NAMES:
        print(f"  {m:8s}: {reactivity[m]:.4f}")

    print()
    print(f"for this one distortion (one moon removed from two_moons): "
          f"energy is {reactivity['energy'] / reactivity['frechet']:.2f}x and "
          f"mmd is {reactivity['mmd'] / reactivity['frechet']:.2f}x as reactive as frechet, "
          f"relative to the same-scale shift reference.")


if __name__ == "__main__":
    main()
