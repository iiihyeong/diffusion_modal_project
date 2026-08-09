"""FID-style evaluation pipeline, plus (Week 4) trajectory-curvature
metrics shared across DDPM/DDIM/Flow Matching.

Split into independent pieces so the whole thing carries over unchanged
when this project moves from 2D toy data to images:
    frechet.py     — pure linear algebra (Fréchet distance), data-agnostic.
    features.py    — what turns raw samples into feature vectors
                     (IdentityFeatures now, InceptionFeatures later).
    divergence.py  — energy distance / MMD, auxiliary metrics that are
                     sensitive to distribution *shape*, not just mean/cov
                     (Fréchet distance alone can miss mode collapse).
    floor.py       — measurement-noise floor (Fréchet/energy/MMD between
                     two independent real-data draws); promoted from
                     scripts/exp_steps.py, see that module's docstring.
    trajectory.py  — canonical Trajectory representation + DDPM/DDIM and
                     Flow Matching adapters (Week 4).
    straightness.py — length_ratio / straightness / step_cv trajectory
                     curvature metrics (Week 4).
"""
from metrics.frechet import frechet_distance, frechet_distance_from_samples
from metrics.features import IdentityFeatures, InceptionFeatures
from metrics.divergence import energy_distance, mmd
from metrics.floor import measurement_floor
from metrics.trajectory import Trajectory, from_flow, from_ddpm
from metrics.straightness import straightness, length_ratio, extrapolation_drift, step_cv

__all__ = [
    "frechet_distance",
    "frechet_distance_from_samples",
    "IdentityFeatures",
    "InceptionFeatures",
    "energy_distance",
    "mmd",
    "measurement_floor",
    "Trajectory",
    "from_flow",
    "from_ddpm",
    "straightness",
    "length_ratio",
    "extrapolation_drift",
    "step_cv",
]
