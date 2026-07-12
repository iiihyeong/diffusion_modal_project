"""Helper utilities: sinusoidal time embedding + visualization helpers.

Visualization helpers are plain matplotlib code (not diffusion-core logic),
so they're implemented directly. The time embedding is left for you to
implement, since it feeds directly into the model.
"""

import matplotlib.pyplot as plt

# TODO: 내가 구현
# import torch


def sinusoidal_time_embedding(t, dim: int):
    """Sinusoidal positional/time embedding, as in the Transformer /
    DDPM papers:

        PE(t, 2i)   = sin(t / 10000^(2i/dim))
        PE(t, 2i+1) = cos(t / 10000^(2i/dim))

    Args:
        t: timestep indices. shape (batch,).
        dim: embedding dimensionality (must be even). int, scalar.

    Returns:
        emb: time embeddings. shape (batch, dim).
    """
    # TODO: 내가 구현
    raise NotImplementedError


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
