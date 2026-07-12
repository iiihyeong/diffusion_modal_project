"""Noise-prediction network ε_θ(x_t, t).

Currently a simple MLP conditioned on a sinusoidal time embedding, sized for
2D toy data. A U-Net backbone for image data may be added later (see
README Roadmap).
"""

# TODO: 내가 구현
# import torch
# import torch.nn as nn
# from ddpm.utils import sinusoidal_time_embedding


class MLPDenoiser:
    """MLP that predicts the noise ε added to x_0 to produce x_t, given
    (x_t, t).

    Architecture sketch:
        t -> sinusoidal_time_embedding -> Linear -> activation  (time MLP)
        x_t -> concat with time embedding -> stack of Linear+activation
            -> Linear (output, same dim as x_t)
    """

    def __init__(self, data_dim: int = 2, time_embed_dim: int = 32, hidden_dim: int = 128, num_layers: int = 4):
        """
        Args:
            data_dim: dimensionality of a single data sample (2 for toy 2D
                distributions). int, scalar.
            time_embed_dim: dimensionality of the sinusoidal time embedding
                before it's projected. int, scalar.
            hidden_dim: width of the MLP hidden layers. int, scalar.
            num_layers: number of hidden Linear+activation blocks. int, scalar.
        """
        # TODO: 내가 구현
        raise NotImplementedError

    def forward(self, x_t, t):
        """Predict the noise ε that was added to produce x_t at timestep t.

        Args:
            x_t: noised input samples. shape (batch, data_dim).
            t: timestep indices per sample. shape (batch,), values in [0, T).

        Returns:
            eps_pred: predicted noise, same shape as x_t. shape (batch, data_dim).
        """
        # TODO: 내가 구현
        raise NotImplementedError
