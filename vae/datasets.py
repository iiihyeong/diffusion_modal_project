"""Image sources for Week 5's resolution conditions A/B/C. New module,
additive -- `data/toy.py` (2D toy distributions, used by ddpm/flow) is
untouched; this is a separate, VAE-specific data path.

NOTATION: every loader here returns `images_01`, shape (N, 3, H, W),
dtype float32, values in [0, 1] -- pass through
`vae.pretrained.to_vae_input` before calling `.encode()`.

Condition reference (see README "Week 5" section for the measured
decision):
    A: CIFAR-10 32x32 native            -> load_cifar10(n, upsample_to=None)
    B: CIFAR-10 upsampled to 128x128    -> load_cifar10(n, upsample_to=128)
    C: CelebA-HQ/FFHQ 128x128 in-domain -> load_celeba(n, size=128)
"""
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
import numpy as np

CIFAR10_ROOT = "datasets/cifar10"      # gitignored via "datasets/" in .gitignore
CELEBA_ROOT = "datasets/celeba"        # gitignored via "datasets/" in .gitignore


def load_cifar10(n_samples: int, *, upsample_to: int = None, split: str = "train",
                  random_state: int = 0) -> torch.Tensor:
    """Load a reproducible subset of CIFAR-10, optionally upsampled.

    Args:
        n_samples: number of images to return.
        upsample_to: if given, bilinearly upsample from the native 32x32
            to (upsample_to, upsample_to). None (default) keeps 32x32 --
            condition A. 128 is condition B.
        split: "train" or "test".
        random_state: seed for the (fixed, reproducible) subset selection
            -- the same seed always picks the same `n_samples` images, so
            different scripts/runs measuring "the same condition" are
            actually comparable.

    Returns:
        images_01: shape (n_samples, 3, H, W), float32, values in [0, 1].
            H=W=32 if upsample_to is None, else H=W=upsample_to.
    """
    ds = CIFAR10(root=CIFAR10_ROOT, train=(split == "train"), download=True)
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(ds), size=n_samples, replace=False)

    images = np.stack([np.asarray(ds[int(i)][0]) for i in indices])   # (n, 32, 32, 3) uint8
    images_01 = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0

    if upsample_to is not None:
        images_01 = F.interpolate(images_01, size=(upsample_to, upsample_to),
                                   mode="bilinear", align_corners=False)
    return images_01


def load_celeba(n_samples: int, *, size: int = 128, split: str = "train",
                 random_state: int = 0) -> torch.Tensor:
    """Load a reproducible subset of CelebA, resized to (size, size) --
    condition C.

    KNOWN ISSUE (measured, see README "Week 5" (b)): torchvision's CelebA
    auto-download goes through Google Drive and reliably fails in this
    environment with `FileURLRetrievalError: Too many users have viewed or
    downloaded this file recently` (a rate-limit torchvision/CelebA users
    hit widely, not specific to this machine). This function does not work
    around that -- it raises whatever torchvision raises. Callers should
    catch and treat condition C as unavailable rather than retrying.

    Args:
        n_samples: number of images to return.
        size: output resolution (both H and W). 128 is condition C.
        split: "train", "valid", or "test".
        random_state: seed for the reproducible subset selection.

    Returns:
        images_01: shape (n_samples, 3, size, size), float32, values in [0, 1].
    """
    from torchvision.datasets import CelebA
    import torchvision.transforms as T

    tfm = T.Compose([T.Resize((size, size)), T.ToTensor()])
    ds = CelebA(root=CELEBA_ROOT, split=split, target_type=[], transform=tfm, download=True)
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(ds), size=n_samples, replace=False)
    images_01 = torch.stack([ds[int(i)][0] for i in indices])
    return images_01
