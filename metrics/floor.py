"""Measurement-noise floor: Frechet/energy/MMD between two independent
draws of the *same real* distribution -- the baseline any comparison of
generated samples has to clear before a difference means anything (see
README sections (b)/(c)).

Promoted here from its original home as a local function in
scripts/exp_steps.py (spec approval doc B-1), so Week 4 experiment
scripts can reuse the exact same definition instead of duplicating it.
Logic is unchanged from the original -- see scripts/exp_steps.py's git
history for the pre-promotion version.
"""
import torch

from data.toy import get_toy_distribution
from metrics.frechet import frechet_distance_from_samples
from metrics.divergence import energy_distance, mmd

DEFAULT_FLOOR_SEED = 12345


def measurement_floor(dist_name: str, n_samples: int, feat, seed: int = DEFAULT_FLOOR_SEED) -> dict:
    """Frechet/energy/MMD between two independent draws of the *real*
    distribution -- the noise floor a metric value has to clear before a
    difference in sampler settings (S/eta/tau_type/...) means anything.

    Args:
        dist_name: toy distribution name (data.toy.get_toy_distribution).
        n_samples: draw size per side. The floor value depends on n (it is
            not a universal constant) -- always report n alongside it.
        feat: a metrics.features.FeatureExtractor instance.
        seed: base seed; the two draws use `seed` and `seed + 1`.

    Returns:
        dict with keys "frechet", "energy", "mmd".
    """
    a = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed), dtype=torch.float32)
    b = torch.as_tensor(get_toy_distribution(dist_name, n_samples, random_state=seed + 1), dtype=torch.float32)
    fa, fb = feat(a), feat(b)
    return {
        "frechet": frechet_distance_from_samples(fa, fb),
        "energy": energy_distance(fa, fb),
        "mmd": mmd(fa, fb),
    }
