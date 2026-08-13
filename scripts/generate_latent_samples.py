"""Generate images from a latent-FM checkpoint (`scripts/train_latent_fm.py`
output): sample latents with the Euler ODE sampler, invert Week 6 Phase 1's
normalization, decode with the pretrained VAE, and save an image grid
(Week 6 spec section 1-3).

Pipeline (TASK_BRIEF.md decision 4, exact order):
    euler_sample -> (N,1024) normalized, flattened latents
    .reshape(N,4,16,16)     -- unflatten BEFORE denormalize/decode
    denormalize_latents     -- scale-inverse then centering-inverse
    vae.pretrained.decode   -- (N,3,H,W) [0,1] images (unclamped)

`generate_and_decode` is the reusable core -- `scripts/latent_fm_sanity.py`
imports it directly (with `apply_denormalize=False` for its inverse-
transform-matters check) rather than re-implementing this pipeline.

Usage:
    python -m scripts.generate_latent_samples --ckpt assets/flow_latent_scale_and_center_seed0.pth
"""
import argparse

import torch
import torchvision.utils as vutils

from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.sampling import euler_sample
from vae.cache import load_latent_cache
from vae.latent_transform import denormalize_latents
from vae.pretrained import load_vae, decode, LATENT_CHANNELS


def load_checkpoint(ckpt_path: str, device: str = "cpu"):
    """Rebuild a VelocityNet(MLPDenoiser) from a scripts.train_latent_fm
    checkpoint dict (state_dict + architecture hyperparameters, saved
    alongside it so this script never has to guess hidden_dim/num_layers).
    """
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    base = MLPDenoiser(data_dim=payload["data_dim"], hidden_dim=payload["hidden_dim"],
                        num_layers=payload["num_layers"])
    model = VelocityNet(base, t_scale=payload["t_scale"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


@torch.no_grad()
def generate_and_decode(model, meta: dict, mode: str, n: int, S: int, *,
                         latent_hw: int = 16, seed: int = None,
                         apply_denormalize: bool = True, device: str = "cpu"):
    """Sample latents from `model` and decode them to images.

    Args:
        model: trained VelocityNet, callable (xt, t) -> v_pred over flat
            (batch, data_dim) latents.
        meta: latent cache metadata dict (for denormalize_latents).
        mode: "scale_only" | "scale_and_center", must match training.
        n: number of samples to generate.
        S: number of Euler integration steps.
        latent_hw: spatial side length of the (C, H, W) latent (16 for this
            week's (4,16,16) cache).
        seed: if given, seeds torch before drawing the initial noise.
        apply_denormalize: if False, SKIP denormalize_latents and decode
            the normalized latent directly -- only used by
            scripts/latent_fm_sanity.py to confirm the inverse transform
            actually changes the output (Phase 1 sanity check 5).
        device: "cpu" only, this project has no CUDA path.

    Returns:
        images_01: (n, 3, H, W) tensor, [0,1]-nominal, unclamped (see
            vae.pretrained.decode / from_vae_output docstrings).
        latents_raw_or_norm: (n, 4, latent_hw, latent_hw) tensor, the
            (raw if apply_denormalize else normalized) latent that was
            decoded -- returned for callers (sanity checks) that want to
            inspect it directly.
    """
    if seed is not None:
        torch.manual_seed(seed)

    x0_noise = torch.randn(n, model.base_model.output_proj.out_features, device=device)
    z_flat = euler_sample(model, x0_noise, S=S)  # (n, data_dim), normalized
    z_spatial = z_flat.reshape(n, LATENT_CHANNELS, latent_hw, latent_hw)  # unflatten first

    if apply_denormalize:
        latents_for_decode = denormalize_latents(z_spatial, meta, mode=mode)
    else:
        latents_for_decode = z_spatial

    vae = load_vae()
    images_01 = decode(vae, latents_for_decode)
    return images_01, latents_for_decode


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt",
                         help="only used to read metadata (scaling_factor/latent_mean), not the latents themselves")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50, help="Euler sampler steps S")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="assets")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    assert args.device == "cpu", "this project is CPU-only, see WEEK6_LDM_SPEC.md section 3"

    model, payload = load_checkpoint(args.ckpt, device=args.device)
    _, meta = load_latent_cache(args.cache, flatten=False)

    images_01, _ = generate_and_decode(model, meta, payload["mode"], args.n, args.steps,
                                        seed=args.seed, device=args.device)

    grid = vutils.make_grid(images_01.clamp(0, 1), nrow=int(args.n ** 0.5) or 1)
    tag = f"{payload['mode']}_seed{args.seed}"
    out_path = f"{args.out_dir}/ldm_samples_{tag}.png"
    vutils.save_image(grid, out_path)
    print(f"saved {out_path} ({args.n} samples, mode={payload['mode']}, S={args.steps})")


if __name__ == "__main__":
    main()
