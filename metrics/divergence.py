"""Auxiliary distributional distances that are sensitive to distribution
*shape*, not just mean/covariance — unlike Fréchet distance, so they can
catch mode collapse it misses (e.g. two_moons collapsing onto one moon can
still leave mean/covariance looking plausible).
"""
import numpy as np
from scipy.spatial.distance import cdist


def energy_distance(x, y) -> float:
    """Székely-Rizzo energy distance between two empirical samples.

        E = 2*E||X-Y|| - E||X-X'|| - E||Y-Y'||

    Args:
        x, y: samples. shape (n, d) and (m, d).

    Returns:
        Energy distance (float, >= 0, 0 iff same distribution).
    """
    x, y = np.asarray(x), np.asarray(y)
    dxy = cdist(x, y).mean()
    dxx = cdist(x, x).mean()
    dyy = cdist(y, y).mean()
    return float(2 * dxy - dxx - dyy)


def mmd(x, y, sigma: float = 1.0) -> float:
    """Maximum Mean Discrepancy with an RBF kernel (biased estimator).

    Args:
        x, y: samples. shape (n, d) and (m, d).
        sigma: RBF kernel bandwidth.

    Returns:
        MMD^2 estimate (float, >= 0 in expectation, 0 iff same distribution).
    """
    x, y = np.asarray(x), np.asarray(y)
    rbf = lambda a, b: np.exp(-cdist(a, b, "sqeuclidean") / (2 * sigma ** 2))
    kxx, kyy, kxy = rbf(x, x).mean(), rbf(y, y).mean(), rbf(x, y).mean()
    return float(kxx + kyy - 2 * kxy)
