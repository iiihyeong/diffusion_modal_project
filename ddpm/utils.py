"""Helper utilities: sinusoidal time embedding + visualization helpers.

Visualization helpers are plain matplotlib code (not diffusion-core logic),
so they're implemented directly. The time embedding is left for you to
implement, since it feeds directly into the model.
"""

import matplotlib.pyplot as plt

import torch
import math


def sinusoidal_time_embedding(t, dim):
    """
    Args:
        t: timestep indices. shape (batch,), 정수 텐서
        dim: 임베딩 차원 d (짝수로 가정)
    Returns:
        emb: shape (batch, dim)
    """
    half = dim // 2                              # d/2, sin·cos 각각 채울 개수
         # 1) 주파수 만들기: exp(-2i/d · log10000), i=0..half-1
    i = torch.arange(half)                       # (half,)  [0,1,...,half-1]
    freqs = torch.exp(-(2 * i / dim) * math.log(10000))   # (half,)
    #    ↑ 각 i의 주파수. i 커질수록 freq 작아짐(느린 진동)
        # 2) t와 freq 곱해서 각도 만들기 (broadcasting)
    angles = t[:, None] * freqs[None, :]         # (batch,1)*(1,half) → (batch, half)
        # 3) sin, cos 적용 후 이어붙이기
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)   # (batch, dim)
    return emb



def plot_2d_scatter(samples, title: str = "", ax=None, **scatter_kwargs):
    """Scatter-plot a batch of 2D points (e.g. toy data or generated
    samples).

    Args:
        samples: points to plot. shape (n, 2). Accepts numpy array or
            torch tensor (will be detached/moved to cpu/converted).
        title: plot title.
        ax: optional matplotlib Axes to draw on. If None, a new figure/axes
            is created.
        **scatter_kwargs: forwarded to `ax.scatter` (e.g. s, alpha, c).

    Returns:
        ax: the matplotlib Axes used for the plot.
    """
    samples = _to_numpy(samples)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    ax.scatter(samples[:, 0], samples[:, 1], **scatter_kwargs)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    return ax


def plot_trajectory_grid(trajectory, num_snapshots: int = 8, title: str = ""):
    """Plot a grid of 2D scatter snapshots showing samples evolving over
    the reverse diffusion process (x_T -> x_0).

    Args:
        trajectory: sequence of sample batches at different timesteps.
            shape (num_steps, n, 2), or a list of (n, 2) arrays/tensors,
            ordered from x_T (index 0) to x_0 (last index).
        num_snapshots: number of evenly-spaced snapshots to display.
        title: overall figure title.

    Returns:
        fig: the matplotlib Figure containing the grid of subplots.
    """
    num_steps = len(trajectory)
    num_snapshots = min(num_snapshots, num_steps)
    indices = _evenly_spaced_indices(num_steps, num_snapshots)

    fig, axes = plt.subplots(1, num_snapshots, figsize=(3 * num_snapshots, 3))
    if num_snapshots == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        samples = _to_numpy(trajectory[idx])
        ax.scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.6)
        ax.set_title(f"step {idx}")
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_loss_curve(losses, title: str = "training loss", ax=None):
    """Plot a training loss curve.

    Args:
        losses: sequence of scalar loss values, one per logged step/epoch.
        title: plot title.
        ax: optional matplotlib Axes to draw on. If None, a new figure/axes
            is created.

    Returns:
        ax: the matplotlib Axes used for the plot.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    ax.plot(losses)
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    return ax


def _to_numpy(arr):
    """Convert a numpy array or torch tensor to a detached numpy array."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return arr


def _evenly_spaced_indices(total: int, count: int):
    """Return `count` evenly spaced integer indices in [0, total - 1]."""
    if count <= 1:
        return [total - 1]
    step = (total - 1) / (count - 1)
    return [round(i * step) for i in range(count)]
