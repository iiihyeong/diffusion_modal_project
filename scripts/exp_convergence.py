"""Convergence control experiment (spec v5 section 2): before reflow (3-B)
can be interpreted, we need to know whether FM's advantage over DDIM is (a)
a real path/coupling effect or (b) FM just converging better than DDPM in
the same 5000-step training budget used so far. Both models are trained
once each (per seed) with checkpoints saved at steps
{1000, 2000, 5000, 10000, 20000}, and Frechet distance is measured at each
checkpoint with the SAMPLER FIXED (S=1000, eta=0 linear DDIM for the DDPM
side, Euler S=1000 for FM) so sampler effects can't explain any trend --
only model quality can.

Timing estimate (measured on this machine before running the full grid,
per spec instruction): DDPM ~1.9ms/step (38s/20000 steps), FM ~2.6ms/step
(52s/20000 steps) -> 3 seeds x (38+52)s ~= 270s training + ~30 Frechet@S=1000
evals (~2s each) ~= 60s -> ~330s (~5.5 min) total, well inside the 30-minute
budget. Proceeding with the full train_seed in {0,1,2}, no reduction needed.

Usage:
    python -m scripts.exp_convergence
"""
import time

import numpy as np
import torch

from data.toy import get_toy_distribution
from ddpm.model import MLPDenoiser
from ddpm.schedule import make_schedule
from ddpm.sampling import ddim_sample
from ddpm.diffusion import training_loss
from flow.model import VelocityNet
from flow.sampling import euler_sample
from metrics import frechet_distance_from_samples, IdentityFeatures, measurement_floor

TRAIN_SEEDS = [0, 1, 2]
CHECKPOINT_STEPS = [1000, 2000, 5000, 10000, 20000]
DIST = "two_moons"
N_POOL = 2000
BATCH_SIZE = 256
LR = 1e-3
TIMESTEPS = 1000
T_SCALE = 999
S_EVAL = 1000
N_EVAL_SAMPLES = 1000
OUT_DIR = "assets"


def train_ddpm_with_checkpoints(train_seed):
    torch.manual_seed(train_seed)
    x1_pool = torch.as_tensor(get_toy_distribution(DIST, N_POOL), dtype=torch.float32)
    schedule = make_schedule("linear", TIMESTEPS)
    model = MLPDenoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    checkpoints = {}
    max_steps = max(CHECKPOINT_STEPS)
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, x1_pool.shape[0], (BATCH_SIZE,))
        x0 = x1_pool[idx]
        loss = training_loss(model, schedule, x0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in CHECKPOINT_STEPS:
            checkpoints[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return checkpoints, schedule


def train_fm_with_checkpoints(train_seed):
    torch.manual_seed(train_seed)
    x1_pool = torch.as_tensor(get_toy_distribution(DIST, N_POOL), dtype=torch.float32)
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    from flow.path import LinearPath
    path = LinearPath()

    checkpoints = {}
    max_steps = max(CHECKPOINT_STEPS)
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, x1_pool.shape[0], (BATCH_SIZE,))
        x1_data = x1_pool[idx]
        x0_noise = torch.randn_like(x1_data)
        t = torch.rand(BATCH_SIZE, 1)
        xt = path.interpolate(x0_noise, x1_data, t)
        v_target = path.target(x0_noise, x1_data, t)
        v_pred = model(xt, t)
        loss = ((v_pred - v_target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in CHECKPOINT_STEPS:
            checkpoints[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return checkpoints


@torch.no_grad()
def eval_ddpm_frechet(state_dict, schedule, real_feat, feat, sampling_seed):
    model = MLPDenoiser()
    model.load_state_dict(state_dict)
    model.eval()
    torch.manual_seed(sampling_seed)
    x_gen = ddim_sample(model, schedule, shape=(N_EVAL_SAMPLES, 2), n_steps=S_EVAL,
                         eta=0.0, tau_type="linear")
    return frechet_distance_from_samples(real_feat, feat(x_gen))


@torch.no_grad()
def eval_fm_frechet(state_dict, real_feat, feat, sampling_seed):
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)
    model.load_state_dict(state_dict)
    model.eval()
    torch.manual_seed(sampling_seed)
    x0_noise = torch.randn(N_EVAL_SAMPLES, 2)
    x_gen = euler_sample(model, x0_noise, S=S_EVAL)
    return frechet_distance_from_samples(real_feat, feat(x_gen))


def main():
    t_start = time.time()
    feat = IdentityFeatures()
    real = feat(get_toy_distribution(DIST, N_EVAL_SAMPLES, random_state=999))
    floor = measurement_floor(DIST, N_EVAL_SAMPLES, feat)
    print(f"floor (frechet, n={N_EVAL_SAMPLES}): {floor['frechet']:.4e}")

    curves = {"ddpm": {s: [] for s in CHECKPOINT_STEPS}, "fm": {s: [] for s in CHECKPOINT_STEPS}}

    for train_seed in TRAIN_SEEDS:
        print(f"--- train_seed={train_seed}: training DDPM to {max(CHECKPOINT_STEPS)} steps ---")
        ddpm_ckpts, schedule = train_ddpm_with_checkpoints(train_seed)
        for step, sd in ddpm_ckpts.items():
            f = eval_ddpm_frechet(sd, schedule, real, feat, sampling_seed=100)
            curves["ddpm"][step].append(f)
            print(f"  ddpm  seed={train_seed} step={step:6d} frechet={f:.4e}")
        # persist the largest-budget checkpoint for reuse in 3-B
        torch.save(ddpm_ckpts[max(CHECKPOINT_STEPS)], f"{OUT_DIR}/model_linear_seed{train_seed}_conv{max(CHECKPOINT_STEPS)}.pth")

        print(f"--- train_seed={train_seed}: training FM to {max(CHECKPOINT_STEPS)} steps ---")
        fm_ckpts = train_fm_with_checkpoints(train_seed)
        for step, sd in fm_ckpts.items():
            f = eval_fm_frechet(sd, real, feat, sampling_seed=100)
            curves["fm"][step].append(f)
            print(f"  fm    seed={train_seed} step={step:6d} frechet={f:.4e}")
        torch.save(fm_ckpts[max(CHECKPOINT_STEPS)], f"{OUT_DIR}/flow_{DIST}_seed{train_seed}_conv{max(CHECKPOINT_STEPS)}.pth")

    print("\n=== Learning curves (mean over train seeds) ===")
    summary = {}
    for cond in ["ddpm", "fm"]:
        summary[cond] = {}
        for step in CHECKPOINT_STEPS:
            vals = curves[cond][step]
            mean, std = float(np.mean(vals)), float(np.std(vals))
            summary[cond][step] = dict(mean=mean, std=std, vals=vals)
            print(f"  {cond:6s} step={step:6d}  frechet mean={mean:.4e}  std={std:.4e}")

    # Judgment (spec v5 section 2-2 table)
    print("\n=== Judgment ===")
    ddpm_last_two = [summary["ddpm"][CHECKPOINT_STEPS[-2]]["mean"], summary["ddpm"][CHECKPOINT_STEPS[-1]]["mean"]]
    fm_last_two = [summary["fm"][CHECKPOINT_STEPS[-2]]["mean"], summary["fm"][CHECKPOINT_STEPS[-1]]["mean"]]
    ddpm_flat = abs(ddpm_last_two[1] - ddpm_last_two[0]) < 0.1 * ddpm_last_two[0]
    fm_flat = abs(fm_last_two[1] - fm_last_two[0]) < 0.1 * fm_last_two[0]
    gap_5000 = summary["ddpm"][5000]["mean"] - summary["fm"][5000]["mean"]
    gap_last = summary["ddpm"][CHECKPOINT_STEPS[-1]]["mean"] - summary["fm"][CHECKPOINT_STEPS[-1]]["mean"]
    crossed = (summary["ddpm"][CHECKPOINT_STEPS[0]]["mean"] - summary["fm"][CHECKPOINT_STEPS[0]]["mean"]) * gap_last < 0

    print(f"  ddpm flat at {CHECKPOINT_STEPS[-2]}->{CHECKPOINT_STEPS[-1]}: {ddpm_flat} "
          f"({ddpm_last_two[0]:.4e} -> {ddpm_last_two[1]:.4e})")
    print(f"  fm   flat at {CHECKPOINT_STEPS[-2]}->{CHECKPOINT_STEPS[-1]}: {fm_flat} "
          f"({fm_last_two[0]:.4e} -> {fm_last_two[1]:.4e})")
    print(f"  gap @5000 steps  = {gap_5000:.4e}")
    print(f"  gap @{CHECKPOINT_STEPS[-1]} steps = {gap_last:.4e}")
    print(f"  curves crossed: {crossed}")

    if crossed:
        verdict = "CROSSED -- budget-dependent conclusion, must be reported as a primary finding"
        budget_for_3b = CHECKPOINT_STEPS[-1]
    elif ddpm_flat and fm_flat:
        verdict = "both flat, gap persists -- real model/path quality difference"
        budget_for_3b = max(CHECKPOINT_STEPS)
    elif not ddpm_flat:
        verdict = "ddpm still decreasing at max budget -- 5000 was underbudgeted for ddpm, gap partly convergence artifact"
        budget_for_3b = max(CHECKPOINT_STEPS)
    else:
        verdict = "see curves manually"
        budget_for_3b = max(CHECKPOINT_STEPS)
    print(f"  VERDICT: {verdict}")
    print(f"  3-B training budget: {budget_for_3b} steps")

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    import json
    out = dict(checkpoint_steps=CHECKPOINT_STEPS, train_seeds=TRAIN_SEEDS, floor=floor["frechet"],
               curves=summary, gap_5000=gap_5000, gap_last=gap_last, crossed=crossed,
               verdict=verdict, budget_for_3b=budget_for_3b, elapsed_sec=elapsed)
    with open(f"{OUT_DIR}/exp_convergence_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {OUT_DIR}/exp_convergence_results.json")


if __name__ == "__main__":
    main()
