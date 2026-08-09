"""Reflow (Rectified Flow paper, Sec 3.2 / Algorithm 2): repeatedly solve
the current flow with a dense ODE solver to build a *deterministic*
coupling (x0_noise, x1_gen), then retrain against that fixed pairing
instead of a fresh independent draw each step.

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

SCOPE NOTE: `reflow()` below retrains a gradient-based model (anything
with `.parameters()`, e.g. a flow.model.VelocityNet). It deliberately does
NOT call flow.training.train_flow_matching, because that function's
training regime is independent coupling (fresh `x0_noise = randn_like(...)`
every step, correct for k=0) -- reflow's entire point is reusing the SAME
(x0_noise, x1_gen) pairing throughout the retraining run, so this module
implements its own paired-minibatch loop (`_train_on_pairs`).

For the non-parametric flow.nonparametric.KNNVelocityField, "retraining"
is not gradient-based at all -- a reflow step is just rebuilding a new
KNNVelocityField whose pool *is* the freshly generated (x0_noise, x1_gen)
pairing. `generate_pairs` below already works with a KNNVelocityField
out of the box (it only calls `velocity_fn(z, t)`, no assumption of
`.parameters()`), so that case doesn't need its own `reflow()` support --
callers can loop `generate_pairs` + `KNNVelocityField(...)` directly. This
scoping is a judgment call: the spec's own pseudocode signature
(`reflow(velocity_fn_or_model, ..., k_max, *, mode=...)`) leaves the
non-model case underspecified (literal `...`), and forcing both cases
through one function would mean either giving KNNVelocityField a fake
`.parameters()` or branching internally on type -- both add more
complexity than the two three-line call sites this replaces.
"""
import copy

import torch

from flow.path import LinearPath
from flow.sampling import euler_sample

REFLOW_MODES = ("finetune", "scratch")
DEFAULT_LOG_EVERY = 500


def generate_pairs(velocity_fn, n_pairs: int, *, S: int = 100, seed: int = 0,
                    data_dim: int = 2):
    """Solve the current flow with a dense Euler solver to build the
    deterministic (x0_noise, x1_gen) coupling used as the next reflow
    iteration's training pairs.

    Uses the flow's own generated x1_gen, never the original x1_data --
    this is the reflow mechanism, and also where estimation error starts
    to accumulate across k.

    Args:
        velocity_fn: callable (z, t) -> v, matching the model interface
            (a flow.model.VelocityNet or a flow.nonparametric.KNNVelocityField
            work equally well here).
        n_pairs: number of pairs to generate.
        S: Euler steps for the dense solve (large S -> low discretization
            error in the generated x1_gen).
        seed: sampling seed for x0_noise.
        data_dim: dimensionality of x0_noise draws.

    Returns:
        x0_noise: shape (n_pairs, data_dim).
        x1_gen: shape (n_pairs, data_dim).
    """
    torch.manual_seed(seed)
    x0_noise = torch.randn(n_pairs, data_dim)
    x1_gen = euler_sample(velocity_fn, x0_noise, S=S)
    return x0_noise, x1_gen


def _train_on_pairs(model, x0_noise_pool, x1_gen_pool, *, steps: int,
                     batch_size: int, lr: float, weight_decay: float = 0.0,
                     seed: int = 0, t_eps: float = 0.0,
                     log_every: int = DEFAULT_LOG_EVERY):
    """Paired-minibatch FM training: each step samples a random subset of
    *matched* indices from the fixed (x0_noise_pool, x1_gen_pool) coupling,
    instead of resampling x0_noise independently (see module docstring for
    why this can't just be flow.training.train_flow_matching).
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    path = LinearPath()
    n_pairs = x0_noise_pool.shape[0]
    losses = []

    for step in range(steps):
        idx = torch.randint(0, n_pairs, (batch_size,))
        x0_noise = x0_noise_pool[idx]
        x1_data = x1_gen_pool[idx]  # the "data" this iteration retrains against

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
            print(f"reflow step {step:5d} | loss {loss.item():.4f}")

    return losses


def reflow(model, *, k_max: int, mode: str = "finetune", n_pairs: int,
           pair_S: int = 100, train_steps: int, batch_size: int, lr: float,
           weight_decay: float = 0.0, seed: int = 0, t_eps: float = 0.0,
           log_every: int = DEFAULT_LOG_EVERY, model_factory=None,
           data_dim: int = 2):
    """Run k=1..k_max reflow iterations on a gradient-based model.

    for k in 1..k_max:
        pairs = generate_pairs(current_flow)
        next_model = retrain (finetune from current_flow's weights, or a
                               fresh model) against `pairs` as (x0_noise, x1_data)

    Args:
        model: the k=0 (already-trained) flow model to start from. Not
            mutated -- see the finetune/deepcopy note below.
        k_max: number of reflow iterations to run.
        mode: "finetune" (paper default -- continue from the previous
            iteration's weights) or "scratch" (reinitialize every k via
            `model_factory`; cheap enough at toy scale to be worth having).
            Record which was used alongside any result -- it changes the
            comparison.
        n_pairs: number of (x0_noise, x1_gen) pairs to solve per iteration.
        pair_S: Euler steps used by generate_pairs's dense solve.
        train_steps, batch_size, lr, weight_decay, t_eps, log_every:
            forwarded to the paired training loop (_train_on_pairs), same
            meaning as flow.training.train_flow_matching's identically
            named arguments.
        seed: base seed; iteration k uses seed + k for both pair generation
            and training, so no two iterations reuse identical randomness.
        model_factory: required if mode="scratch" -- a zero-arg callable
            returning a freshly-initialized model with the same interface
            as `model`.
        data_dim: dimensionality of x0_noise draws, forwarded to
            generate_pairs (2 for this repo's toy data; not inferred from
            `model`'s parameters since the first Linear layer encountered
            there may belong to the time-embedding trunk rather than the
            data input, e.g. in flow.model.VelocityNet).

    Returns:
        models: list of length k_max+1. models[0] is the original input
            `model` (untouched -- reflow never mutates the caller's k=0
            model in place, even in "finetune" mode, since "finetune"
            starts from a deep copy of it). models[k] is the reflow-k model.
    """
    if mode not in REFLOW_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {REFLOW_MODES}.")
    if mode == "scratch" and model_factory is None:
        raise ValueError("mode='scratch' requires model_factory=... to reinitialize each iteration.")

    models = [model]
    # "finetune" continues training the SAME weights across iterations, but
    # must not mutate the caller's original `model` object (which is also
    # models[0]) -- work on a deep copy from the start.
    current = copy.deepcopy(model) if mode == "finetune" else model

    for k in range(1, k_max + 1):
        x0_noise_pool, x1_gen_pool = generate_pairs(
            current, n_pairs, S=pair_S, seed=seed + k, data_dim=data_dim)

        target = current if mode == "finetune" else model_factory()
        _train_on_pairs(target, x0_noise_pool, x1_gen_pool,
                         steps=train_steps, batch_size=batch_size, lr=lr,
                         weight_decay=weight_decay, seed=seed + k,
                         t_eps=t_eps, log_every=log_every)

        # Snapshot before `target` gets mutated further next iteration
        # (finetune keeps training the same object in place).
        models.append(copy.deepcopy(target))
        current = target

    return models
