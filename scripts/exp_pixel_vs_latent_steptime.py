"""Measure-first gate for Week 6 Phase 2 section 2-3 (TASK_BRIEF.md decision
9): before deciding how (or whether) to train a pixel-space Flow Matching
model at 128x128, actually measure ms/step on this machine and apply the
documented 15-minute/90-minute decision boundary -- do NOT decide from the
theoretical parameter-count projection alone (TASK_BRIEF.md's own table is
explicit that it is a pre-measurement estimate, not a substitute for one).

This script does NOT train a real model. It runs a short (~20-30 step)
train_flow_matching() call at the real target architecture/data_dim and
times it, for both the pixel-128 condition and (freshly, on this same
machine/run, for a fair like-for-like ratio) the latent condition.

Decision boundary (TASK_BRIEF.md section 2-3, single-seed 20000-step
projection):
    projected minutes for 20000 steps, 1 seed
    <= ~15 min  -> OPTION A, FULL BUDGET   (20000 steps x 3 seeds, unchanged)
    <= ~90 min  -> OPTION A, REDUCED BUDGET (20000 steps x 1 seed only)
    >  ~90 min  -> ABANDON OPTION A -> USE OPTION B (32x32 native CIFAR-10)

Usage:
    python -m scripts.exp_pixel_vs_latent_steptime
"""
import argparse
import json
import time

import torch

from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.training import train_flow_matching
from vae.cache import load_latent_cache
from vae.latent_transform import normalize_latents, DEFAULT_MODE
from vae.datasets import load_cifar10
from vae.pretrained import to_vae_input

# Same hidden_dim/num_layers as the latent FM production config (train_latent_fm.py) --
# TASK_BRIEF.md decision 9 requires only data_dim to differ, so the comparison
# isolates the effect of resolution, not architecture.
HIDDEN_DIM = 512
NUM_LAYERS = 4
T_SCALE = 999
BATCH_SIZE = 64
BENCH_STEPS = 30           # short: this is a timing probe, not a training run
PIXEL_BENCH_N = 256        # small pool -- timing doesn't need the full 5000
PIXEL_RESOLUTION = 128     # option A resolution
LATENT_DATA_DIM = 4 * 16 * 16
PIXEL_A_DATA_DIM = 3 * PIXEL_RESOLUTION * PIXEL_RESOLUTION

# random_state=42 matches the actual pixel-FM training data source
# (TASK_BRIEF.md code-confirmation result 9: assets/vae_latents_B.pt was built
# with vae_encode_cache.py's default random_state=42) -- even though this
# benchmark's own 256-image subset is never trained on for real, using the
# same seed means the download/subset-selection path is exercised identically
# to the eventual real run.
RANDOM_STATE = 42

STEPS_BUDGET = 20000
FULL_BUDGET_MIN_THRESHOLD = 15.0    # minutes, single-seed 20000-step projection
REDUCED_BUDGET_MAX_THRESHOLD = 90.0  # minutes, single-seed 20000-step projection


def _time_train(data_sampler, data_dim: int, steps: int) -> float:
    """Returns ms/step for a train_flow_matching() run of `steps` steps."""
    base = MLPDenoiser(data_dim=data_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    model = VelocityNet(base, t_scale=T_SCALE)
    t0 = time.time()
    train_flow_matching(model, data_sampler, steps=steps, batch_size=BATCH_SIZE,
                         lr=1e-3, seed=0, log_every=0)
    dt = time.time() - t0
    return dt / steps * 1000.0


def bench_latent(steps: int) -> float:
    latents_raw, meta = load_latent_cache("assets/vae_latents_B.pt", flatten=False)
    latents_norm = normalize_latents(latents_raw, meta, mode=DEFAULT_MODE)
    latents_flat = latents_norm.reshape(latents_norm.shape[0], -1)

    def data_sampler(n):
        idx = torch.randint(0, latents_flat.shape[0], (n,))
        return latents_flat[idx]

    return _time_train(data_sampler, LATENT_DATA_DIM, steps)


def bench_pixel(resolution: int, n_pool: int, steps: int) -> float:
    images_01 = load_cifar10(n_samples=n_pool, upsample_to=resolution, random_state=RANDOM_STATE)
    images_pm1 = to_vae_input(images_01)
    pixels_flat = images_pm1.reshape(images_pm1.shape[0], -1)
    data_dim = pixels_flat.shape[1]

    def data_sampler(n):
        idx = torch.randint(0, pixels_flat.shape[0], (n,))
        return pixels_flat[idx]

    return _time_train(data_sampler, data_dim, steps)


def projected_minutes(ms_per_step: float, steps: int, n_seeds: int = 1) -> float:
    return ms_per_step * steps * n_seeds / 1000.0 / 60.0


def decide(ms_per_step_pixel_a: float) -> str:
    """TASK_BRIEF.md section 2-3's decision boundary, single-seed projection."""
    proj_1seed_min = projected_minutes(ms_per_step_pixel_a, STEPS_BUDGET, n_seeds=1)
    if proj_1seed_min <= FULL_BUDGET_MIN_THRESHOLD:
        return "OPTION A FULL BUDGET"
    if proj_1seed_min <= REDUCED_BUDGET_MAX_THRESHOLD:
        return "OPTION A REDUCED BUDGET"
    return "OPTION A ABANDON -> USE OPTION B"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=BENCH_STEPS)
    parser.add_argument("--out", type=str, default="assets/pixel_vs_latent_steptime.json")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"=== step-time benchmark (batch_size={BATCH_SIZE}, hidden_dim={HIDDEN_DIM}, "
          f"num_layers={NUM_LAYERS}, bench_steps={args.steps}) ===")

    print("timing latent (data_dim=1024) ...")
    ms_latent = bench_latent(args.steps)
    print(f"  latent: {ms_latent:.2f} ms/step")

    print(f"timing pixel option A (128x128, data_dim={PIXEL_A_DATA_DIM}) ...")
    ms_pixel_a = bench_pixel(PIXEL_RESOLUTION, PIXEL_BENCH_N, args.steps)
    print(f"  pixel A (128x128): {ms_pixel_a:.2f} ms/step  ({ms_pixel_a / ms_latent:.1f}x latent)")

    print("timing pixel option B candidate 1 (32x32, CIFAR-10 native) ...")
    ms_pixel_b32 = bench_pixel(32, PIXEL_BENCH_N, args.steps)
    print(f"  pixel B (32x32): {ms_pixel_b32:.2f} ms/step  ({ms_pixel_b32 / ms_latent:.1f}x latent)")

    budgets = {
        "20000x3seed": (STEPS_BUDGET, 3),
        "20000x1seed": (STEPS_BUDGET, 1),
        "5000x3seed": (5000, 3),
    }
    print("\n=== projected wall time (minutes) ===")
    print(f"{'budget':16s} | {'latent':>10s} | {'pixel_A_128':>12s} | {'pixel_B_32':>12s}")
    projections = {}
    for label, (steps, n_seeds) in budgets.items():
        p_latent = projected_minutes(ms_latent, steps, n_seeds)
        p_pixel_a = projected_minutes(ms_pixel_a, steps, n_seeds)
        p_pixel_b32 = projected_minutes(ms_pixel_b32, steps, n_seeds)
        projections[label] = dict(latent_min=p_latent, pixel_a_128_min=p_pixel_a, pixel_b_32_min=p_pixel_b32)
        print(f"{label:16s} | {p_latent:10.1f} | {p_pixel_a:12.1f} | {p_pixel_b32:12.1f}")

    decision = decide(ms_pixel_a)
    proj_1seed_min = projected_minutes(ms_pixel_a, STEPS_BUDGET, n_seeds=1)
    print(f"\nsingle-seed 20000-step projection for pixel A (128x128): {proj_1seed_min:.1f} min")
    print(f"decision boundaries: <= {FULL_BUDGET_MIN_THRESHOLD} min -> FULL BUDGET | "
          f"<= {REDUCED_BUDGET_MAX_THRESHOLD} min -> REDUCED BUDGET | "
          f"> {REDUCED_BUDGET_MAX_THRESHOLD} min -> ABANDON -> OPTION B")
    print(f"\n*** DECISION: {decision} ***")

    out = dict(
        bench_steps=args.steps, batch_size=BATCH_SIZE, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
        ms_per_step=dict(latent=ms_latent, pixel_a_128=ms_pixel_a, pixel_b_32=ms_pixel_b32),
        ratio_to_latent=dict(pixel_a_128=ms_pixel_a / ms_latent, pixel_b_32=ms_pixel_b32 / ms_latent),
        projected_minutes=projections,
        decision_thresholds_min=dict(full_budget_max=FULL_BUDGET_MIN_THRESHOLD,
                                      reduced_budget_max=REDUCED_BUDGET_MAX_THRESHOLD),
        single_seed_20000step_projection_min_pixel_a=proj_1seed_min,
        decision=decision,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
