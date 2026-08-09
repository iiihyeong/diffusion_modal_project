"""Rectified Flow training objective (paper Algorithm 1): independent
coupling -- x0_noise and x1_data are drawn independently every step. This
is NOT the paired/coupled training flow.reflow uses from the first reflow
iteration onward (see that module's docstring for why it needs its own
training loop).

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.
"""
import torch

from flow.path import LinearPath

DEFAULT_LOG_EVERY = 500


def train_flow_matching(model, data_sampler, *, steps: int, batch_size: int,
                         lr: float, weight_decay: float = 0.0, seed: int = 0,
                         t_eps: float = 0.0, log_every: int = DEFAULT_LOG_EVERY):
    """Rectified Flow training loop (paper Algorithm 1). Plain MSE, no
    per-t loss weighting (paper's default):

        for each step:
            x1_data = data_sampler(batch_size)
            x0_noise = randn_like(x1_data)
            t = rand(batch_size, 1) * (1 - 2*t_eps) + t_eps
            xt = t*x1_data + (1-t)*x0_noise
            loss = mse(model(xt, t), x1_data - x0_noise)

    Args:
        model: velocity network. Callable (xt, t) -> v_pred, e.g. a
            flow.model.VelocityNet.
        data_sampler: callable (batch_size) -> x1_data, a torch.Tensor of
            shape (batch_size, data_dim). E.g.:
            `lambda n: torch.as_tensor(get_toy_distribution(dist, n), dtype=torch.float32)`.
        steps: number of training iterations.
        batch_size: minibatch size.
        lr: Adam learning rate.
        weight_decay: Adam weight decay -- exposed for the smoothness
            experiment (spec 4.6 / exp_smoothness.py, Phase 3). 0.0
            reproduces the paper's default (no decay).
        seed: random seed, applied once via `torch.manual_seed` at the
            start of training.
        t_eps: clamp t away from the boundary: t ~ Uniform(t_eps, 1-t_eps).
            0.0 (default) samples the full [0,1] range, matching the paper.
        log_every: print the loss every this many steps. 0 disables
            logging entirely.

    Returns:
        losses: list of per-step scalar loss values (float), one per
            training step -- same bookkeeping convention as
            scripts/train_toy.py's local `losses` list.
    """
    torch.manual_seed(seed)
    path = LinearPath()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []

    for step in range(steps):
        x1_data = data_sampler(batch_size)
        x0_noise = torch.randn_like(x1_data)
        t = torch.rand(batch_size, 1) * (1 - 2 * t_eps) + t_eps

        xt = path.interpolate(x0_noise, x1_data, t)
        v_target = path.target(x0_noise, x1_data, t)
        v_pred = model(xt, t)
        loss = ((v_pred - v_target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step:5d} | loss {loss.item():.4f}")

    return losses
