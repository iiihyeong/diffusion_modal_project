"""Train a Flow Matching velocity model on Week 5's cached VAE latents
(`assets/vae_latents_B.pt`), following `scripts/train_toy_fm.py`'s pattern
but on latent data instead of 2D toy data (Week 6 Phase 1, spec section
1-2).

Pipeline: load_latent_cache(flatten=False) -> normalize_latents (still
(N,4,16,16)) -> flatten to (N,1024) -> data_sampler -> MLPDenoiser ->
VelocityNet -> train_flow_matching -> checkpoint + loss curve.

Network size: `data_dim` 2 -> 1024 means the input/output projections grow,
but a hidden_dim left at the 2D-toy default (128) would leave the hidden
layers themselves a 128-wide bottleneck for 1024-dim data -- see
TASK_BRIEF.md decision 3's parameter-count table. hidden_dim=512 (4x the
2D-toy default, ~27x more parameters: 2,380,288 vs 87,426) was measured on
this machine at ~10ms/step (300-step smoke run, batch_size=64, CPU) -- see
scripts/latent_fm_sanity.py's output and this week's README section --
comfortably fast enough that no further reduction (384/256) was needed.

NOTATION (Rectified Flow convention, same as flow/): t=0 -> noise,
t=1 -> data. See flow/training.py's module docstring.

Usage:
    python -m scripts.train_latent_fm --mode scale_and_center --seed 0
"""
import argparse

import torch
import matplotlib.pyplot as plt

from ddpm.model import MLPDenoiser
from ddpm.utils import plot_loss_curve
from flow.model import VelocityNet
from flow.training import train_flow_matching
from vae.cache import load_latent_cache
from vae.latent_transform import normalize_latents, VALID_MODES, DEFAULT_MODE

TIMESTEPS = 1000  # T -- only used for VelocityNet's t_scale=T-1, FM itself is continuous-time
DATA_DIM = 4 * 16 * 16  # flattened (C,H,W) = (4,16,16) latent, this week's cache shape


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str, default=DEFAULT_MODE, choices=list(VALID_MODES),
                         help="latent preprocessing mode (vae.latent_transform)")
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def build_data_sampler(latents_flat: torch.Tensor):
    """Fixed-pool resample-by-index scheme, matching train_toy_fm.py's
    x1_pool[idx] convention (see that script's module docstring)."""

    def data_sampler(n):
        idx = torch.randint(0, latents_flat.shape[0], (n,))
        return latents_flat[idx]

    return data_sampler


def main():
    args = parse_args()
    assert args.device == "cpu", "this project is CPU-only, see WEEK6_LDM_SPEC.md section 3"

    torch.manual_seed(args.seed)

    latents_raw, meta = load_latent_cache(args.cache, flatten=False)  # (N, 4, 16, 16)
    latents_norm = normalize_latents(latents_raw, meta, mode=args.mode)  # still (N, 4, 16, 16)
    latents_flat = latents_norm.reshape(latents_norm.shape[0], -1).to(args.device)  # (N, 1024)
    assert latents_flat.shape[1] == DATA_DIM, (
        f"flattened latent dim {latents_flat.shape[1]} != expected {DATA_DIM} -- "
        f"cache's latent_shape metadata may not be (4,16,16) as assumed"
    )

    data_sampler = build_data_sampler(latents_flat)

    base = MLPDenoiser(data_dim=DATA_DIM, hidden_dim=args.hidden_dim, num_layers=args.num_layers).to(args.device)
    model = VelocityNet(base, t_scale=TIMESTEPS - 1).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: data_dim={DATA_DIM} hidden_dim={args.hidden_dim} num_layers={args.num_layers} "
          f"params={n_params}")

    losses = train_flow_matching(model, data_sampler, steps=args.steps, batch_size=args.batch_size,
                                  lr=args.lr, weight_decay=0.0, seed=args.seed, log_every=args.log_every)

    tag = f"{args.mode}_seed{args.seed}"
    ckpt_path = f"{args.out_dir}/flow_latent_{tag}.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "mode": args.mode,
        "data_dim": DATA_DIM,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "t_scale": TIMESTEPS - 1,
        "cache_path": args.cache,
    }, ckpt_path)

    plot_loss_curve(losses, title=f"latent FM training loss ({args.mode})")
    loss_path = f"{args.out_dir}/flow_loss_latent_{tag}.png"
    plt.savefig(loss_path)
    plt.close()

    print(f"saved {ckpt_path}")
    print(f"saved {loss_path}")


if __name__ == "__main__":
    main()
