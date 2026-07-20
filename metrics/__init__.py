"""FID-style evaluation pipeline.

Split into three independent pieces so the whole thing carries over
unchanged when this project moves from 2D toy data to images:
    frechet.py  — pure linear algebra (Fréchet distance), data-agnostic.
    features.py — what turns raw samples into feature vectors
                  (IdentityFeatures now, InceptionFeatures later).
    divergence.py — energy distance / MMD, auxiliary metrics that are
                  sensitive to distribution *shape*, not just mean/cov
                  (Fréchet distance alone can miss mode collapse).
"""
from metrics.frechet import frechet_distance, frechet_distance_from_samples
from metrics.features import IdentityFeatures, InceptionFeatures
from metrics.divergence import energy_distance, mmd

__all__ = [
    "frechet_distance",
    "frechet_distance_from_samples",
    "IdentityFeatures",
    "InceptionFeatures",
    "energy_distance",
    "mmd",
]
