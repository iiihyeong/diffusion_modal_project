"""Week 6 Phase 2, section 2-2 (TASK_BRIEF.md decision 8): does
`scale_and_center` actually generate latents closer to the real cached
latent distribution than `scale_only`, or was Phase 1's choice of it as the
default just a plausible-sounding hypothesis that doesn't hold up?

Both modes are compared in the SAME space: denormalize every generated
batch back to raw latent units (`vae.latent_transform.denormalize_latents`)
and compare against the cache's own raw latents (`real_raw_latents`,
mode-independent -- there is only one such array, since the cache itself
was never re-encoded per mode). This avoids comparing two differently-
centered normalized spaces against each other directly, which would
conflate "which mode's own target distribution is closer to itself"
(trivial) with "which mode's generated samples reconstruct the real latent
distribution better" (the actual question).

`scale_and_center`'s 3 seeds are reused from 2-1 (`assets/flow_latent_
scale_and_center_seed{k}.pth`, `python -m scripts.train_latent_fm --mode
scale_and_center --steps 20000 --seed {k}` already run) if present;
`scale_only`'s 3 seeds are trained here directly (in-process import of
`train_flow_matching`, not subprocess) so their `losses` list is available
for the loss-summary table without needing to re-parse anything.

`metrics.floor.measurement_floor` cannot be reused (it is hardcoded to
`data.toy.get_toy_distribution`) -- this script's own `local_measurement_floor`
does the same job (two independent draws of the "real" distribution, scored
with the same frechet/energy/mmd metrics) but sources both draws from
disjoint index subsets of the one fixed latent cache, since the cache is a
fixed pool of 5000 real latents, not a re-samplable distribution.

Usage:
    python -m scripts.exp_latent_centering
    python -m scripts.exp_latent_centering --skip-train   # reuse all 6 checkpoints if present
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.sampling import euler_sample
from flow.training import train_flow_matching
from metrics import frechet_distance_from_samples, energy_distance, mmd
from vae.cache import load_latent_cache
from vae.latent_transform import normalize_latents, denormalize_latents

MODES = ["scale_only", "scale_and_center"]
SEEDS = [0, 1, 2]
STEPS = 20000            # matches 2-1's budget, so scale_only is trained under identical conditions
BATCH_SIZE = 64
LR = 1e-3
HIDDEN_DIM = 512
NUM_LAYERS = 4
T_SCALE = 999
DATA_DIM = 4 * 16 * 16
LATENT_HW = 16
SAMPLE_S = 50             # matches 2-1's generate_latent_samples.py default

N_GEN = 2000              # generated latents per checkpoint, for frechet/energy/mmd
FLOOR_SPLIT_N = 2500      # local measurement-floor split size (5000 cache / 2)
FLOOR_SEED = 12345        # index-permutation seed for the floor split

METRIC_NAMES = ["frechet", "energy", "mmd"]


def build_data_sampler(latents_flat: torch.Tensor):
    def data_sampler(n):
        idx = torch.randint(0, latents_flat.shape[0], (n,))
        return latents_flat[idx]
    return data_sampler


def ckpt_path(out_dir: str, mode: str, seed: int) -> str:
    return f"{out_dir}/flow_latent_{mode}_seed{seed}.pth"


def train_or_load(mode: str, seed: int, latents_raw: torch.Tensor, meta: dict, out_dir: str,
                   skip_train: bool):
    """Returns (model, losses_or_None). losses is None when a checkpoint was
    reused rather than trained in this process (scale_and_center, reused
    from 2-1 -- see module docstring)."""
    path = ckpt_path(out_dir, mode, seed)
    if os.path.exists(path):
        print(f"[reuse] {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        base = MLPDenoiser(data_dim=payload["data_dim"], hidden_dim=payload["hidden_dim"],
                            num_layers=payload["num_layers"])
        model = VelocityNet(base, t_scale=payload["t_scale"])
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, None

    if skip_train:
        raise FileNotFoundError(f"--skip-train given but {path} does not exist")

    print(f"[train] {path} (mode={mode} seed={seed} steps={STEPS})")
    latents_norm = normalize_latents(latents_raw, meta, mode=mode)
    latents_flat = latents_norm.reshape(latents_norm.shape[0], -1)
    data_sampler = build_data_sampler(latents_flat)

    torch.manual_seed(seed)
    base = MLPDenoiser(data_dim=DATA_DIM, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    model = VelocityNet(base, t_scale=T_SCALE)
    losses = train_flow_matching(model, data_sampler, steps=STEPS, batch_size=BATCH_SIZE,
                                  lr=LR, weight_decay=0.0, seed=seed, log_every=0)
    model.eval()

    torch.save({
        "state_dict": model.state_dict(), "mode": mode, "data_dim": DATA_DIM,
        "hidden_dim": HIDDEN_DIM, "num_layers": NUM_LAYERS, "t_scale": T_SCALE,
        "cache_path": "assets/vae_latents_B.pt",
    }, path)
    print(f"  saved {path}")
    return model, losses


@torch.no_grad()
def generate_raw_flat(model, meta: dict, mode: str, n: int, seed: int) -> np.ndarray:
    """euler_sample -> unflatten -> denormalize_latents -> flatten, i.e. the
    same pipeline as generate_latent_samples.generate_and_decode but
    stopping BEFORE the VAE decode step (2-2 compares in raw latent space,
    not pixel space).

    Drops any non-finite rows before returning. Diagnosed during Phase 2:
    the Euler ODE sampler occasionally produces a NaN sample near the
    noise-end of the trajectory (a rare, single-row event -- e.g. 1/2000
    for scale_only seed1 at this exact seed, step 47/50 -- consistent with
    the pred_x0-amplification-style instability this project has already
    documented near the noise end, see README Week 4 (e)/(g)). A single
    NaN row poisons np.cov's entire (1024,1024) covariance matrix, and
    scipy.linalg.sqrtm/np.linalg.eigvalsh do NOT fail fast on a NaN input
    -- they can churn for a very long time (observed: 50+ minutes) instead
    of raising promptly. Dropping non-finite rows here keeps the metric
    computation fast and the sample count is logged so this isn't silent."""
    torch.manual_seed(seed)
    x0_noise = torch.randn(n, DATA_DIM)
    z_flat = euler_sample(model, x0_noise, S=SAMPLE_S)
    z_spatial = z_flat.reshape(n, 4, LATENT_HW, LATENT_HW)
    raw_spatial = denormalize_latents(z_spatial, meta, mode=mode)
    raw_flat = raw_spatial.reshape(n, -1).numpy()
    finite_mask = np.isfinite(raw_flat).all(axis=1)
    n_dropped = n - finite_mask.sum()
    if n_dropped > 0:
        print(f"  [warn] dropped {n_dropped}/{n} non-finite (NaN/Inf) generated samples "
              f"(mode={mode}, sampling_seed={seed}) before scoring")
    return raw_flat[finite_mask]


def score(real: np.ndarray, gen: np.ndarray) -> dict:
    return dict(
        frechet=frechet_distance_from_samples(real, gen),
        energy=energy_distance(real, gen),
        mmd=mmd(real, gen),
    )


def local_measurement_floor(real_raw_flat: np.ndarray) -> dict:
    """metrics.floor.measurement_floor is hardcoded to data.toy's
    resamplable toy distributions (TASK_BRIEF.md code-check result 3) --
    the latent cache is a fixed pool of 5000, not resamplable, so the floor
    here comes from splitting that pool into two disjoint index subsets
    instead of drawing two independent samples from a generator."""
    n = real_raw_flat.shape[0]
    rng = np.random.default_rng(FLOOR_SEED)
    perm = rng.permutation(n)
    a_idx, b_idx = perm[:FLOOR_SPLIT_N], perm[FLOOR_SPLIT_N:2 * FLOOR_SPLIT_N]
    a, b = real_raw_flat[a_idx], real_raw_flat[b_idx]
    floor = score(a, b)
    floor["n_per_side"] = FLOOR_SPLIT_N
    return floor


def print_loss_summary(loss_records: dict):
    print("\n=== loss summary (mean of last 10% of training steps) ===")
    print(f"{'mode':20s} | {'seed':4s} | {'final_loss_mean':>16s} | source")
    for (mode, seed), losses in loss_records.items():
        if losses is None:
            print(f"{mode:20s} | {seed:<4d} | {'n/a (reused)':>16s} | reused from 2-1, "
                  f"see assets/flow_loss_latent_{mode}_seed{seed}.png")
        else:
            k = max(1, len(losses) // 10)
            final_mean = sum(losses[-k:]) / k
            print(f"{mode:20s} | {seed:<4d} | {final_mean:16.4f} | trained here")


def print_metric_summary(records: list, floor: dict):
    print("\n=== raw-latent-space frechet/energy/mmd, generated vs real cache (mode-independent real) ===")
    print(f"{'mode':20s} | " + " | ".join(f"{m:>14s}" for m in METRIC_NAMES))
    stats = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        s = {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))) for m in METRIC_NAMES}
        stats[mode] = s
        print(f"{mode:20s} | " + " | ".join(f"{s[m][0]:8.4f}+/-{s[m][1]:5.4f}" for m in METRIC_NAMES))
    print(f"{'local floor (n=' + str(floor['n_per_side']) + ')':20s} | " +
          " | ".join(f"{floor[m]:14.4f}" for m in METRIC_NAMES))

    verdicts = {}
    for m in METRIC_NAMES:
        so_mean, so_std = stats["scale_only"][m]
        sc_mean, sc_std = stats["scale_and_center"][m]
        gap = abs(so_mean - sc_mean)
        spread_overlaps = gap < (so_std + sc_std)
        both_near_floor = max(so_mean, sc_mean) < 3 * floor[m]
        if spread_overlaps or both_near_floor:
            verdict = "NO SIGNIFICANT DIFFERENCE"
        else:
            better = "scale_and_center" if sc_mean < so_mean else "scale_only"
            verdict = f"{better} is closer to real (lower {m})"
        verdicts[m] = verdict
        print(f"  [{m}] {verdict}  (|mean diff|={gap:.4f}, floor={floor[m]:.4f}, "
              f"spread_overlaps={spread_overlaps}, both_near_floor={both_near_floor})")
    return stats, verdicts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--skip-train", action="store_true",
                         help="require all 6 checkpoints to already exist, never train")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    latents_raw, meta = load_latent_cache(args.cache, flatten=False)
    real_raw_flat = latents_raw.reshape(latents_raw.shape[0], -1).numpy()
    print(f"real cache: {real_raw_flat.shape} raw latents (mode-independent)")

    floor = local_measurement_floor(real_raw_flat)
    print(f"local measurement floor (real vs real, n={floor['n_per_side']} per side): "
          f"frechet={floor['frechet']:.4f} energy={floor['energy']:.4f} mmd={floor['mmd']:.4f}")

    loss_records = {}
    records = []
    for mode in MODES:
        for seed in SEEDS:
            model, losses = train_or_load(mode, seed, latents_raw, meta, args.out_dir, args.skip_train)
            loss_records[(mode, seed)] = losses
            gen_raw_flat = generate_raw_flat(model, meta, mode, N_GEN, seed=1000 + seed)
            m = score(real_raw_flat, gen_raw_flat)
            records.append(dict(mode=mode, seed=seed, n_gen_used=int(gen_raw_flat.shape[0]), **m))
            print(f"  [{mode} seed={seed}] frechet={m['frechet']:.4f} energy={m['energy']:.4f} mmd={m['mmd']:.4f} "
                  f"(n={gen_raw_flat.shape[0]}/{N_GEN})")

    print_loss_summary(loss_records)
    stats, verdicts = print_metric_summary(records, floor)

    elapsed = time.time() - t_start
    print(f"\nTotal runtime: {elapsed:.1f}s")

    out = dict(
        modes=MODES, seeds=SEEDS, steps=STEPS, n_gen=N_GEN,
        floor=floor, records=records, stats=stats, verdicts=verdicts,
        elapsed_sec=elapsed,
    )
    out_path = f"{args.out_dir}/exp_latent_centering_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
