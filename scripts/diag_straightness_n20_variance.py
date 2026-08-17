"""Diagnostic (not a Phase 1/2 deliverable): how noisy is straightness_norm
at N=20 vs. N=1000? Week 6 (i)'s pixel-vs-latent trajectory comparison used
N=1000 for latent but only N=20 for pixel (a memory-forced reduction, see
README (i)). This subsamples latent's own N=1000 trajectory down to N=20,
repeatedly, to see how much a 20-sample straightness_norm estimate would
typically wobble -- without any new training.

Usage:
    python -m scripts.diag_straightness_n20_variance
"""
import json

import numpy as np
import torch

from flow.sampling import euler_sample
from metrics import from_flow, straightness
from scripts.generate_latent_samples import load_checkpoint

N_FULL = 1000
S_FIXED = 1000
N_SUB = 20
N_REPEATS = 200
CKPT = "assets/flow_latent_scale_and_center_seed0.pth"
SAMPLING_SEED = 100
SUBSAMPLE_SEED = 12345


def main():
    model, payload = load_checkpoint(CKPT)
    torch.manual_seed(SAMPLING_SEED)
    x0_noise = torch.randn(N_FULL, payload["data_dim"])
    with torch.no_grad():
        _, traj = euler_sample(model, x0_noise, S=S_FIXED, return_trajectory=True)
    xs_full = np.stack([t.numpy() if torch.is_tensor(t) else np.asarray(t) for t in traj], axis=0)
    print(f"full trajectory xs shape: {xs_full.shape}  (S+1, N, D)")

    ts = np.linspace(0.0, 1.0, S_FIXED + 1)
    full_traj = from_flow(xs_full, ts, name="latent_fm_full")
    full_val = straightness(full_traj, normalize=True)
    print(f"straightness_norm at full N={N_FULL}: {full_val:.4f}")

    rng = np.random.default_rng(SUBSAMPLE_SEED)
    sub_vals = []
    for _ in range(N_REPEATS):
        idx = rng.choice(N_FULL, size=N_SUB, replace=False)
        xs_sub = xs_full[:, idx, :]
        sub_traj = from_flow(xs_sub, ts, name="latent_fm_sub20")
        sub_vals.append(straightness(sub_traj, normalize=True))
    sub_vals = np.array(sub_vals)

    print(f"\nN={N_SUB} subsample straightness_norm over {N_REPEATS} repeats:")
    print(f"  mean={sub_vals.mean():.4f}  std={sub_vals.std():.4f}  "
          f"min={sub_vals.min():.4f}  max={sub_vals.max():.4f}")
    print(f"  range as fraction of full-N value: "
          f"[{sub_vals.min()/full_val:.2f}x, {sub_vals.max()/full_val:.2f}x]")

    pixel_val = 0.03752264388554803  # assets/exp_latent_curvature_results.json, pixel straightness_norm
    n_below_pixel = int((sub_vals < pixel_val).sum())
    print(f"\npixel's reported value: {pixel_val:.4f}")
    print(f"  latent N=20 subsamples that would ALSO read as < pixel's value "
          f"(i.e. the 'latent straighter' reversal disappearing just from N=20 noise): "
          f"{n_below_pixel}/{N_REPEATS}")

    out = dict(
        full_N=N_FULL, full_value=float(full_val),
        sub_N=N_SUB, n_repeats=N_REPEATS,
        sub_mean=float(sub_vals.mean()), sub_std=float(sub_vals.std()),
        sub_min=float(sub_vals.min()), sub_max=float(sub_vals.max()),
        pixel_reported_value=pixel_val,
        n_sub_below_pixel_value=n_below_pixel,
    )
    with open("assets/diag_straightness_n20_variance.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved assets/diag_straightness_n20_variance.json")


if __name__ == "__main__":
    main()
