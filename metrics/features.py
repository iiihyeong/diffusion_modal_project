"""Feature-extraction abstraction for FID-style metrics.

Decouples the Fréchet-distance math (frechet.py) from what produces the
feature vectors it's fed, so the same evaluation pipeline works for 2D toy
coordinates now and image features (InceptionV3) later.
"""
from abc import ABC, abstractmethod

import numpy as np
import torch


class FeatureExtractor(ABC):
    """x: (n, *data_dims) samples -> (n, feature_dim) numpy array."""

    @abstractmethod
    def __call__(self, x):
        raise NotImplementedError


class IdentityFeatures(FeatureExtractor):
    """2D toy data: the coordinates themselves are the features."""

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.asarray(x)


class InceptionFeatures(FeatureExtractor):
    """Image data: InceptionV3 pool3 activations (the standard FID setup).

    Interface only — no InceptionV3 forward pass is implemented yet. Wire
    this up when this project is extended from 2D toy data to images;
    `frechet.py` and anything consuming `FeatureExtractor` needs no changes.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def __call__(self, x):
        raise NotImplementedError(
            "InceptionFeatures is not implemented yet - use IdentityFeatures for 2D toy data."
        )
