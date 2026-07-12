"""Noise-prediction network ε_θ(x_t, t).

Currently a simple MLP conditioned on a sinusoidal time embedding, sized for
2D toy data. A U-Net backbone for image data may be added later (see
README Roadmap).
"""

# TODO: 내가 구현
import torch
import torch.nn as nn
from ddpm.utils import sinusoidal_time_embedding


class MLPDenoiser(nn.Module):
    """MLP that predicts the noise ε added to x_0 to produce x_t, given
    (x_t, t).

    Architecture sketch:
        t -> sinusoidal_time_embedding -> Linear -> activation  (time MLP)
        x_t -> concat with time embedding -> stack of Linear+activation
            -> Linear (output, same dim as x_t)
    """

    def __init__(self, data_dim: int = 2, time_embed_dim: int = 32, 
                 hidden_dim: int = 128, num_layers: int = 4):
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
        super().__init__()
        self.time_embed_dim = time_embed_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
        )

        layers = [nn.Linear(data_dim + hidden_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers += [nn.Linear(hidden_dim, data_dim)]     # 출력층, 활성화 없음
        self.net = nn.Sequential(*layers) 

    def forward(self, x_t, t):
        """Predict the noise ε that was added to produce x_t at timestep t.

        Args:
            x_t: noised input samples. shape (batch, data_dim).
            t: timestep indices per sample. shape (batch,), values in [0, T).

        Returns:
            eps_pred: predicted noise, same shape as x_t. shape (batch, data_dim).
        """
        # 1) t를 사인/코사인 임베딩 → 시간 MLP로 가공
        t_emb = sinusoidal_time_embedding(t, self.time_embed_dim)   # (batch, time_embed_dim)
        t_emb = self.time_mlp(t_emb)                                # (batch, hidden_dim)
        # 2) x_t와 시간 특징을 concat
        h = torch.cat([x_t, t_emb], dim=-1)                         # (batch, data_dim + hidden_dim)
        # 3) 본체 MLP 통과 → 노이즈 예측
        eps_pred = self.net(h) 

        return eps_pred
