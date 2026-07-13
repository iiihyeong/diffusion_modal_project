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

    def __init__(self, data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4):
        super().__init__()
        self.time_embed_dim = time_embed_dim

        # 시간 갈래: 임베딩 → hidden_dim (더하기 위해 hidden_dim 크기로)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),   # 한 층 더 (t_emb 표현력 ↑, 선택)
        )

        # 입력층: x_t(2) → hidden_dim (t_emb와 크기 맞추기)
        self.input_proj = nn.Linear(data_dim, hidden_dim)

        # 은닉층들: 각각 hidden_dim → hidden_dim. ModuleList로 들고 forward에서 직접 순회
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])

        # 출력층: hidden_dim → data_dim (노이즈 2D)
        self.output_proj = nn.Linear(hidden_dim, data_dim)

        self.act = nn.SiLU()   # 활성화 

    def forward(self, x_t, t):
        # 1) 시간 임베딩 → hidden_dim
        t_emb = sinusoidal_time_embedding(t, self.time_embed_dim)   # (batch, time_embed_dim)
        t_emb = self.time_mlp(t_emb)                                # (batch, hidden_dim)

        # 2) x_t를 hidden_dim으로 올림
        h = self.input_proj(x_t)                                    # (batch, hidden_dim)

        # 3) 각 은닉층: Linear → t_emb 더하기 → 활성화  
        for layer in self.layers:
            h = layer(h)          # Linear
            h = h + t_emb         # ★ t를 bias에 주입 (매 층마다!)
            h = self.act(h)       # SiLU

        # 4) 출력층 → 노이즈 예측
        eps_pred = self.output_proj(h)                             # (batch, data_dim)
        return eps_pred
