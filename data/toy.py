"""2D toy data distributions for sanity-checking the diffusion pipeline:
two moons, swiss roll, and 8-gaussians.

Not diffusion-core logic, so these are implemented directly (unlike
ddpm/*.py, which are left as stubs).
"""

import numpy as np
from sklearn.datasets import make_moons, make_swiss_roll


def sample_two_moons(n_samples: int = 1000, noise: float = 0.05, random_state=None):
    """Sample from the two-moons distribution, centered and scaled.

    Args:
        n_samples: number of points to sample. int, scalar.
        noise: Gaussian noise std added to each point. scalar.
        random_state: optional int/np.random.RandomState for reproducibility.

    Returns:
        x: samples, roughly zero-mean and unit-scale. shape (n_samples, 2).
    """
    x, _ = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    x = x.astype(np.float32)
    x -= x.mean(axis=0, keepdims=True)
    x /= np.abs(x).max()
    return x


def sample_swiss_roll(n_samples: int = 1000, noise: float = 0.5, random_state=None):
    """Sample from a 2D projection of the swiss-roll distribution,
    centered and scaled.

    Args:
        n_samples: number of points to sample. int, scalar.
        noise: Gaussian noise std added to each point. scalar.
        random_state: optional int/np.random.RandomState for reproducibility.

    Returns:
        x: samples, roughly zero-mean and unit-scale. shape (n_samples, 2).
    """
    x, _ = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    # keep the (x, z) plane -- this is the classic 2D "swiss roll" toy set
    x = x[:, [0, 2]].astype(np.float32)
    x -= x.mean(axis=0, keepdims=True)
    x /= np.abs(x).max()
    return x


def sample_8gaussians(n_samples: int = 1000, std: float = 0.05, radius: float = 1.0, random_state=None):
    """Sample from a mixture of 8 Gaussians arranged evenly on a circle.

    Args:
        n_samples: number of points to sample. int, scalar.
        std: standard deviation of each Gaussian component. scalar.
        radius: radius of the circle the component means lie on. scalar.
        random_state: optional int seed, or np.random.Generator/RandomState,
            for reproducibility.

    Returns:
        x: samples. shape (n_samples, 2).
    """
    rng = np.random.default_rng(random_state)

    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    centers = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)

    component_idx = rng.integers(0, 8, size=n_samples)
    means = centers[component_idx]
    noise = rng.normal(scale=std, size=(n_samples, 2))

    x = (means + noise).astype(np.float32)
    return x


_DISTRIBUTIONS = {
    "two_moons": sample_two_moons,
    "swiss_roll": sample_swiss_roll,
    "8gaussians": sample_8gaussians,
}


def get_toy_distribution(name: str, n_samples: int = 1000, random_state=None, **kwargs):
    """Dispatch helper to sample from a named toy distribution.

    Args:
        name: one of "two_moons", "swiss_roll", "8gaussians".
        n_samples: number of points to sample. int, scalar.
        random_state: optional seed for reproducibility.
        **kwargs: forwarded to the underlying sampler (e.g. noise, std).

    Returns:
        x: samples. shape (n_samples, 2).
    """
    if name not in _DISTRIBUTIONS:
        raise ValueError(f"Unknown toy distribution '{name}'. Choose from {list(_DISTRIBUTIONS)}.")
    return _DISTRIBUTIONS[name](n_samples=n_samples, random_state=random_state, **kwargs)
