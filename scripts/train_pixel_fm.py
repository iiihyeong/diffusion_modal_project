"""Train a Flow Matching velocity model directly on CIFAR-10 pixels (no VAE)
-- Week 6 Phase 2 section 2-3 (TASK_BRIEF.md decisions 9/10), the pixel-space
counterpart to `scripts/train_latent_fm.py`. `--resolution` selects between
option A (128, matches the latent cache's source images) and option B
(32, CIFAR-10 native) -- see `scripts/exp_pixel_vs_latent_steptime.py` and
this week's README section for which one was actually run and why.

`random_state=42` is hardcoded as the CLI default (not just "some default"):
`assets/vae_latents_B.pt` (the latent cache pixel FM is compared against)
was built by `python -m scripts.vae_encode_cache --condition B --n-samples
5000` with no `--random-state` flag, which means `vae_encode_cache.py`'s own
argparse default of 42 is what actually produced it (confirmed by reading
that file, not assumed -- TASK_BRIEF.md code-check result 9).
`LatentCacheMeta` does not store `random_state`, so this value cannot be
read back out of the cache -- it has to be hardcoded here, matching that
default exactly, or pixel FM and latent FM would silently train on two
different 5000-image subsets and "representation" and "which images" would
be confounded.

Zero-mean normalization reuses `vae.pretrained.to_vae_input`/
`from_vae_output` (`[0,1] <-> [-1,1]`) rather than a new module -- the same
`x0_noise = torch.randn_like(x1_data)` zero-mean assumption that motivated
`vae/latent_transform.py` in Phase 1 applies here too (decision 10): CIFAR-10
pixels in `[0,1]` have a mean around 0.4-0.5, not 0.

Usage:
    python -m scripts.train_pixel_fm --resolution 128 --seed 0 --steps 20000
    python -m scripts.train_pixel_fm --resolution 32  --seed 0 --steps 20000
"""
import argparse

import torch
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from ddpm.model import MLPDenoiser
from ddpm.utils import plot_loss_curve
from flow.model import VelocityNet
from flow.sampling import euler_sample
from flow.training import train_flow_matching
from vae.datasets import load_cifar10
from vae.pretrained import to_vae_input, from_vae_output

TIMESTEPS = 1000
N_SAMPLES = 5000  # matches the latent cache's pool size (assets/vae_latents_B.pt)

# See module docstring: this is the ACTUAL random_state vae_encode_cache.py's
# own argparse default used to build assets/vae_latents_B.pt, hardcoded here
# (not re-derivable from the cache's own metadata) so pixel FM trains on the
# same 5000 CIFAR-10 images as latent FM.
RANDOM_STATE = 42


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, required=True,
                         help="128 = option A (matches latent cache's source images), 32 = option B (CIFAR-10 native)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE,
                         help="CIFAR-10 subset selection seed -- hardcoded default 42, see module docstring")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--sample-n", type=int, default=16)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def build_data_sampler(pixels_flat: torch.Tensor):
    """Same fixed-pool resample-by-index scheme as train_latent_fm.py's
    build_data_sampler."""

    def data_sampler(n):
        idx = torch.randint(0, pixels_flat.shape[0], (n,))
        return pixels_flat[idx]

    return data_sampler


def main():
    args = parse_args()
    assert args.device == "cpu", "this project is CPU-only, see WEEK6_LDM_SPEC.md section 3"

    torch.manual_seed(args.seed)

    images_01 = load_cifar10(n_samples=N_SAMPLES, upsample_to=args.resolution, random_state=args.random_state)
    images_pm1 = to_vae_input(images_01)  # zero-mean normalization (decision 10)
    data_dim = 3 * args.resolution * args.resolution
    pixels_flat = images_pm1.reshape(images_pm1.shape[0], -1).to(args.device)  # (N, data_dim)
    assert pixels_flat.shape[1] == data_dim

    data_sampler = build_data_sampler(pixels_flat)

    base = MLPDenoiser(data_dim=data_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers).to(args.device)
    model = VelocityNet(base, t_scale=TIMESTEPS - 1).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: resolution={args.resolution} data_dim={data_dim} hidden_dim={args.hidden_dim} "
          f"num_layers={args.num_layers} params={n_params} random_state={args.random_state}")

    losses = train_flow_matching(model, data_sampler, steps=args.steps, batch_size=args.batch_size,
                                  lr=args.lr, weight_decay=0.0, seed=args.seed, log_every=args.log_every)
    model.eval()

    tag = f"res{args.resolution}_seed{args.seed}"
    ckpt_path = f"{args.out_dir}/flow_pixel_{tag}.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "resolution": args.resolution,
        "data_dim": data_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "t_scale": TIMESTEPS - 1,
        "random_state": args.random_state,
    }, ckpt_path)

    plot_loss_curve(losses, title=f"pixel FM training loss (res={args.resolution})")
    loss_path = f"{args.out_dir}/flow_loss_pixel_{tag}.png"
    plt.savefig(loss_path)
    plt.close()

    print(f"saved {ckpt_path}")
    print(f"saved {loss_path}")

    # sample + decode grid (no VAE decode needed -- from_vae_output only)
    with torch.no_grad():
        torch.manual_seed(args.seed)
        x0_noise = torch.randn(args.sample_n, data_dim, device=args.device)
        z_flat = euler_sample(model, x0_noise, S=args.sample_steps)
        images_gen_pm1 = z_flat.reshape(args.sample_n, 3, args.resolution, args.resolution)
        images_gen_01 = from_vae_output(images_gen_pm1).clamp(0, 1)

    grid = vutils.make_grid(images_gen_01, nrow=int(args.sample_n ** 0.5) or 1)
    sample_path = f"{args.out_dir}/pixel_fm_samples_{tag}.png"
    vutils.save_image(grid, sample_path)
    print(f"saved {sample_path}")


if __name__ == "__main__":
    main()
