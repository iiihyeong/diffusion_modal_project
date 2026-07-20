"""Sanity checks for the FID-style metrics pipeline (metrics/).

Three cases with known expected behavior:
  1. identity: frechet/energy/mmd(X, X) == 0 (up to float noise)
  2. same distribution, different draw: the measurement-noise floor any
     "real" difference has to clear before it means anything
  3. X + [2.0, 0.0] shift: a solved case, not just a smell test -- the
     shift doesn't change covariance, so the trace term in the Frechet
     formula cancels and d^2 = ||[2,0]||^2 = 4.0 exactly. Matching this
     is a correctness check on the sqrtm path, not just plausibility.

Usage:
    python -m scripts.metrics_sanity
"""
import argparse

import numpy as np

from data.toy import get_toy_distribution
from metrics import frechet_distance_from_samples, IdentityFeatures, energy_distance, mmd

SHIFT_ANALYTIC_VALUE = 4.0
SHIFT_TOLERANCE = 1e-6
IDENTITY_TOLERANCE = 1e-9


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=str, default="two_moons", choices=["two_moons", "swiss_roll", "8gaussians"])
    parser.add_argument("--n-samples", type=int, default=1000)
    return parser.parse_args()


def scores(a, b):
    return dict(
        frechet=frechet_distance_from_samples(a, b),
        energy=energy_distance(a, b),
        mmd=mmd(a, b),
    )


def main():
    args = parse_args()
    feat = IdentityFeatures()

    real = feat(get_toy_distribution(args.dist, args.n_samples, random_state=0))
    other_draw = feat(get_toy_distribution(args.dist, args.n_samples, random_state=1))
    shifted = real + np.array([2.0, 0.0])

    cases = {
        "identity (X vs X)": scores(real, real),
        "same-dist, different draw (floor)": scores(real, other_draw),
        "X + [2.0, 0.0] shift": scores(real, shifted),
    }

    print(f"{'case':38s} | {'frechet':>12s} | {'energy':>10s} | {'mmd':>10s}")
    for name, s in cases.items():
        print(f"{name:38s} | {s['frechet']:12.6f} | {s['energy']:10.6f} | {s['mmd']:10.6f}")

    identity = cases["identity (X vs X)"]
    shift_frechet = cases["X + [2.0, 0.0] shift"]["frechet"]
    shift_diff = abs(shift_frechet - SHIFT_ANALYTIC_VALUE)

    print()
    print(f"shift case: |frechet - {SHIFT_ANALYTIC_VALUE}| = {shift_diff:.3e} (tolerance {SHIFT_TOLERANCE:.0e})")

    assert abs(identity["frechet"]) < IDENTITY_TOLERANCE, \
        f"frechet(X,X) should be ~0, got {identity['frechet']}"
    assert abs(identity["energy"]) < IDENTITY_TOLERANCE, \
        f"energy(X,X) should be ~0, got {identity['energy']}"
    assert abs(identity["mmd"]) < IDENTITY_TOLERANCE, \
        f"mmd(X,X) should be ~0, got {identity['mmd']}"
    assert shift_diff < SHIFT_TOLERANCE, (
        f"frechet(X, X+[2,0]) should equal the analytic value {SHIFT_ANALYTIC_VALUE} exactly "
        f"(same covariance -> trace term cancels, d^2 = ||[2,0]||^2), "
        f"got {shift_frechet} (diff {shift_diff:.3e} >= tolerance {SHIFT_TOLERANCE:.0e})"
    )
    print("PASS")


if __name__ == "__main__":
    main()
