"""Fréchet distance between two feature distributions, approximated as
Gaussians via their sample mean/covariance.

    d² = ||mu1 - mu2||² + Tr(S1 + S2 - 2*(S1 @ S2)^(1/2))

Reference: Heusel et al. 2017 (FID). Pure linear algebra — agnostic to what
produced mu/S. Feeding it 2D toy coordinates (via `IdentityFeatures`) today
and InceptionV3 activations (via `InceptionFeatures`) later requires no
changes here.

Note: both functions below return the *squared* Fréchet distance (as in
the FID formula above) — not its square root.
"""
import numpy as np
from scipy.linalg import sqrtm


def _sqrtm(a):
    """scipy's sqrtm returns (result, errest) on older versions and just
    `result` on newer ones (>=1.15) — normalize to always return the array.
    """
    result = sqrtm(a)
    return result[0] if isinstance(result, tuple) else result


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """
    Args:
        mu1, mu2: mean feature vectors. shape (d,).
        sigma1, sigma2: feature covariance matrices. shape (d, d).
        eps: diagonal jitter added if `sqrtm` fails to converge to a finite
            result (near-singular covariance, e.g. too few samples).

    Returns:
        Squared Fréchet distance (float).
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    covmean = _sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = _sqrtm((sigma1 + offset) @ (sigma2 + offset))

    if np.iscomplexobj(covmean):
        max_imag = np.max(np.abs(covmean.imag))
        if max_imag > 1e-3:
            raise ValueError(
                f"sqrtm produced a significant imaginary component ({max_imag:.4g}); "
                "the covariance estimate is likely degenerate (too few samples?)."
            )
        covmean = covmean.real

    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean))


def frechet_distance_from_samples(x1, x2, eps: float = 1e-6) -> float:
    """Convenience wrapper: estimate mean/covariance from raw feature
    samples, then compute the Fréchet distance between them.

    Args:
        x1, x2: feature samples. shape (n, d).

    Returns:
        Squared Fréchet distance (float).
    """
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    mu1, sigma1 = x1.mean(axis=0), np.cov(x1, rowvar=False)
    mu2, sigma2 = x2.mean(axis=0), np.cov(x2, rowvar=False)
    return frechet_distance(mu1, sigma1, mu2, sigma2, eps=eps)
