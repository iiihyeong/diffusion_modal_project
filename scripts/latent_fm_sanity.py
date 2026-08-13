"""Assert-based sanity checks for Week 6 Phase 1's latent FM pipeline
(WEEK6_LDM_SPEC.md section 1-4 / TASK_BRIEF.md's 5-assert list), in the
same spirit as `scripts/vae_sanity.py`: individual `check_*()` functions,
concrete thresholds justified by a real prior measurement where possible,
`[PASS]`/`[FAIL]`-style stdout.

Six checks. The first five are matched 1:1 to TASK_BRIEF.md's "Phase 1
sanity check assert 목록":
    1. shape integrity through cache -> normalize -> flatten -> sampler ->
       forward -> a full (short) train_flow_matching run
    2. loss actually decreases over the smoke run
    3. sampled latents are finite (no NaN/Inf)
    4. decoded images are finite and don't diverge
    5. denormalize_latents has a real, measurable effect on the decoded
       image (i.e. it isn't a no-op / silently skipped)
    6. normalize_latents/denormalize_latents round-trip to the identity,
       for both VALID_MODES -- added after Phase 1 verification, because
       Phase 1's verifier confirmed this by hand (a one-off REPL check),
       and this project's whole point of *_sanity.py/regression_*.py
       scripts (see schedule_sanity.py, regression_test.py) is that a
       one-off confirmation doesn't protect against someone editing
       vae/latent_transform.py next month and silently breaking the
       inverse. Check 4's IMAGE_ABS_MAX_BOUND does NOT catch a reversed
       inverse-transform order (confirmed by deliberately breaking it
       during Phase 1 verification -- the decoder just produces a
       different-but-still-bounded image), so round-trip correctness
       needed its own permanent assert rather than relying on check 4.

This is a smoke run (a few hundred steps) for pipeline correctness, not a
quality check -- see scripts/train_latent_fm.py for the real training run.

Run as: python -m scripts.latent_fm_sanity [--mode scale_and_center]
"""
import argparse
import time

import torch

from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.training import train_flow_matching
from vae.cache import load_latent_cache
from vae.latent_transform import normalize_latents, denormalize_latents, VALID_MODES, DEFAULT_MODE

# Smoke-run hyperparameters. Measured on this machine (CPU-only): hidden_dim=512,
# batch_size=64, 300 steps took ~3s (~10ms/step, see this week's README section)
# -- comfortably inside WEEK6_LDM_SPEC.md section 1-4's "수백 스텝, 몇 분 내"
# budget, so no further reduction was needed. Same hidden_dim/num_layers as
# scripts/train_latent_fm.py's own defaults, so this smoke run exercises the
# actual production architecture rather than a scaled-down stand-in.
SMOKE_STEPS = 300
SMOKE_BATCH_SIZE = 64
SMOKE_HIDDEN_DIM = 512
SMOKE_NUM_LAYERS = 4
SMOKE_LR = 1e-3
T_SCALE = 999  # matches the repo's TIMESTEPS-1 convention (T=1000)

DATA_DIM = 4 * 16 * 16  # flattened (C,H,W)=(4,16,16), this week's cache shape
LATENT_HW = 16

# Loss-decrease margin: a real run of this exact smoke config (mode=
# scale_and_center, seed=0) measured early-10%/late-10% averages of
# 1.730 -> 1.579 (~8.7% drop). 0.97 (require late < early*0.97, i.e. >=3%
# drop) is a loose margin well below that measurement -- absorbs ordinary
# seed variance while still failing a genuinely broken (flat/non-decreasing)
# training loop. Same "loose bound around a real measurement" convention as
# scripts/vae_sanity.py's PSNR threshold.
LOSS_DECREASE_MARGIN = 0.97

SAMPLE_S = 20  # Euler steps -- pipeline correctness only, not sample quality (TASK_BRIEF.md assumption)
N_SAMPLE = 8

# Decoder output is nominally ~[-1,1] pre-clamp (vae.pretrained.decode does
# not clamp); ordinary unclamped overshoot is a few tenths, not tens/hundreds
# -- 50.0 is a generous "did this actually diverge" bound, not a tight one.
IMAGE_ABS_MAX_BOUND = 50.0

# How different denormalize_latents-applied vs -skipped decoded images must
# be, on average per-pixel, to count as "the inverse transform has a real
# effect". scaling_factor alone is ~0.194 (a >5x rescale) plus, in
# scale_and_center mode, a per-channel mean shift comparable to that
# channel's own std (README Week 5 (d): ch0 mean 4.00 vs std 4.88) -- skipping
# denormalize feeds the decoder latents off by a large, non-subtle amount, so
# 1e-3 is a loose floor, not a tight one.
INVERSE_TRANSFORM_MIN_DIFF = 1e-3

# denormalize_latents(normalize_latents(x)) round-trip tolerance. Phase 1
# verification measured max|diff| = 9.5e-7 (scale_only) / 1.9e-6
# (scale_and_center) in float32 -- 1e-4 is a loose bound well above that
# float32-noise level, same "loose bound around a real measurement"
# convention as the rest of this file.
ROUND_TRIP_ATOL = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=str, default="assets/vae_latents_B.pt")
    parser.add_argument("--mode", type=str, default=DEFAULT_MODE, choices=list(VALID_MODES))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def check_shape_integrity(latents_raw: torch.Tensor, meta: dict, mode: str):
    """Cache -> normalize (shape unchanged) -> flatten -> data_sampler ->
    MLPDenoiser forward, all with the expected shapes at each stage."""
    n = latents_raw.shape[0]
    assert tuple(latents_raw.shape) == (n, 4, LATENT_HW, LATENT_HW), (
        f"cache latent shape {tuple(latents_raw.shape)} != expected (N,4,{LATENT_HW},{LATENT_HW})"
    )

    latents_norm = normalize_latents(latents_raw, meta, mode=mode)
    assert latents_norm.shape == latents_raw.shape, (
        f"normalize_latents changed shape: {latents_raw.shape} -> {latents_norm.shape}"
    )

    latents_flat = latents_norm.reshape(n, -1)
    assert tuple(latents_flat.shape) == (n, DATA_DIM), (
        f"flattened shape {tuple(latents_flat.shape)} != expected (N,{DATA_DIM})"
    )

    batch = latents_flat[torch.randint(0, n, (SMOKE_BATCH_SIZE,))]
    assert tuple(batch.shape) == (SMOKE_BATCH_SIZE, DATA_DIM), (
        f"data_sampler(batch_size) returned {tuple(batch.shape)} != expected "
        f"({SMOKE_BATCH_SIZE},{DATA_DIM})"
    )

    base = MLPDenoiser(data_dim=DATA_DIM, hidden_dim=SMOKE_HIDDEN_DIM, num_layers=SMOKE_NUM_LAYERS)
    model = VelocityNet(base, t_scale=T_SCALE)
    t = torch.rand(SMOKE_BATCH_SIZE, 1)
    v_pred = model(batch, t)
    assert tuple(v_pred.shape) == (SMOKE_BATCH_SIZE, DATA_DIM), (
        f"model forward output shape {tuple(v_pred.shape)} != input shape "
        f"({SMOKE_BATCH_SIZE},{DATA_DIM})"
    )

    print(f"[PASS] shape integrity: cache{tuple(latents_raw.shape)} -> normalize (unchanged) -> "
          f"flatten{tuple(latents_flat.shape)} -> sampler{tuple(batch.shape)} -> "
          f"forward{tuple(v_pred.shape)}")
    return latents_flat


def run_smoke_training(latents_flat: torch.Tensor, seed: int):
    """Full (short) train_flow_matching run -- completes check 1 (no shape
    error end-to-end) and produces the losses check 2 needs."""

    def data_sampler(n):
        idx = torch.randint(0, latents_flat.shape[0], (n,))
        return latents_flat[idx]

    base = MLPDenoiser(data_dim=DATA_DIM, hidden_dim=SMOKE_HIDDEN_DIM, num_layers=SMOKE_NUM_LAYERS)
    model = VelocityNet(base, t_scale=T_SCALE)

    t0 = time.time()
    losses = train_flow_matching(model, data_sampler, steps=SMOKE_STEPS, batch_size=SMOKE_BATCH_SIZE,
                                  lr=SMOKE_LR, seed=seed, log_every=0)
    dt = time.time() - t0

    assert len(losses) == SMOKE_STEPS, f"expected {SMOKE_STEPS} losses, got {len(losses)}"
    model.eval()
    print(f"[PASS] train_flow_matching completed {SMOKE_STEPS} steps with no shape error "
          f"({dt:.1f}s, {dt / SMOKE_STEPS * 1000:.1f}ms/step)")
    return model, losses


def check_loss_decreases(losses: list):
    k = max(1, len(losses) // 10)
    early_mean = sum(losses[:k]) / k
    late_mean = sum(losses[-k:]) / k
    threshold = early_mean * LOSS_DECREASE_MARGIN
    assert late_mean < threshold, (
        f"late-run mean loss {late_mean:.4f} did not drop below {threshold:.4f} "
        f"({LOSS_DECREASE_MARGIN} x early-run mean {early_mean:.4f}) -- training does not "
        f"appear to be learning anything on this smoke run"
    )
    print(f"[PASS] loss decreased: first {k}-step mean {early_mean:.4f} -> last {k}-step mean "
          f"{late_mean:.4f} (threshold {threshold:.4f})")


def check_generated_and_decoded(model, meta: dict, mode: str, seed: int):
    """Reuses scripts.generate_latent_samples.generate_and_decode (the
    TASK_BRIEF.md-mandated shared function) twice with the same seed --
    once with denormalize applied, once skipped. Same seed -> same
    torch.manual_seed -> same x0_noise -> the same deterministic
    euler_sample trajectory both times (model.eval(), no dropout in
    MLPDenoiser), so both calls decode the exact same sampled latent and
    only the denormalize step differs. This covers check 3 (latent
    finiteness, read off the apply_denormalize=False call's returned
    latent, which is the un-denormalized -- but still unflattened --
    sampled latent), check 4 (decoded image finite/bounded), and check 5
    (the two decodes must differ)."""
    from scripts.generate_latent_samples import generate_and_decode

    images_a, latents_raw = generate_and_decode(
        model, meta, mode, n=N_SAMPLE, S=SAMPLE_S, latent_hw=LATENT_HW,
        seed=seed, apply_denormalize=True,
    )
    images_b, latents_norm = generate_and_decode(
        model, meta, mode, n=N_SAMPLE, S=SAMPLE_S, latent_hw=LATENT_HW,
        seed=seed, apply_denormalize=False,
    )

    assert torch.isfinite(latents_norm).all(), "euler_sample produced non-finite (NaN/Inf) latents"
    print(f"[PASS] generated latents finite: shape {tuple(latents_norm.shape)}, "
          f"min={latents_norm.min().item():.3f} max={latents_norm.max().item():.3f}")

    assert torch.isfinite(images_a).all(), "decoded image (with denormalize) has non-finite values"
    assert images_a.abs().max().item() < IMAGE_ABS_MAX_BOUND, (
        f"decoded image max abs value {images_a.abs().max().item():.2f} exceeds sanity bound "
        f"{IMAGE_ABS_MAX_BOUND} -- looks like divergence, not ordinary unclamped overshoot"
    )
    print(f"[PASS] decoded image finite and bounded: shape {tuple(images_a.shape)}, "
          f"min={images_a.min().item():.3f} max={images_a.max().item():.3f} "
          f"(bound {IMAGE_ABS_MAX_BOUND})")

    return images_a, images_b


def check_inverse_transform_matters(images_a: torch.Tensor, images_b: torch.Tensor):
    diff = (images_a - images_b).abs().mean().item()
    assert diff > INVERSE_TRANSFORM_MIN_DIFF, (
        f"decoded images with vs without denormalize_latents differ by only {diff:.6f} "
        f"(floor {INVERSE_TRANSFORM_MIN_DIFF}) -- denormalize_latents appears to be a no-op, "
        f"which would mean the inverse transform isn't actually being applied"
    )
    print(f"[PASS] inverse transform has a real effect: mean|denorm - no_denorm| = {diff:.4f} "
          f"(floor {INVERSE_TRANSFORM_MIN_DIFF})")


def check_round_trip(latents_raw: torch.Tensor, meta: dict):
    """denormalize_latents(normalize_latents(x)) must reconstruct x, for
    BOTH VALID_MODES -- regardless of which --mode this run was invoked
    with. Cheap (no training involved), so there's no reason to only cover
    the one mode in use; a future edit to vae/latent_transform.py could
    just as easily break the mode this run *isn't* exercising. Uses the
    cache's own real meta (scaling_factor / latent_mean), not synthetic
    values, so this is exercising the actual Phase 1 pipeline's numbers."""
    x = latents_raw[:64]
    for mode in VALID_MODES:
        x_norm = normalize_latents(x, meta, mode=mode)
        x_recon = denormalize_latents(x_norm, meta, mode=mode)
        max_diff = (x_recon - x).abs().max().item()
        assert max_diff < ROUND_TRIP_ATOL, (
            f"round-trip failed for mode={mode!r}: max|denormalize(normalize(x)) - x| = "
            f"{max_diff:.2e} >= {ROUND_TRIP_ATOL:.0e} -- normalize_latents/denormalize_latents "
            f"are no longer exact inverses"
        )
        print(f"[PASS] round-trip identity (mode={mode}): max|diff| = {max_diff:.2e} "
              f"(bound {ROUND_TRIP_ATOL:.0e})")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    latents_raw, meta = load_latent_cache(args.cache, flatten=False)

    print(f"mode={args.mode}  smoke config: steps={SMOKE_STEPS} batch_size={SMOKE_BATCH_SIZE} "
          f"hidden_dim={SMOKE_HIDDEN_DIM} num_layers={SMOKE_NUM_LAYERS}\n")

    print("(1) shape integrity")
    latents_flat = check_shape_integrity(latents_raw, meta, args.mode)
    model, losses = run_smoke_training(latents_flat, args.seed)
    print()

    print("(2) loss decrease")
    check_loss_decreases(losses)
    print()

    print("(3) generated latent finiteness / (4) decoded image value range")
    images_a, images_b = check_generated_and_decoded(model, meta, args.mode, args.seed)
    print()

    print("(5) inverse transform matters")
    check_inverse_transform_matters(images_a, images_b)
    print()

    print("(6) normalize/denormalize round-trip (both modes)")
    check_round_trip(latents_raw, meta)
    print()

    print("All Week 6 Phase 1 latent-FM sanity checks passed.")


if __name__ == "__main__":
    main()
