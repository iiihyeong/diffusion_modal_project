# Diffusion from Scratch

PyTorch implementations of DDPM, DDIM, Flow Matching (Rectified Flow) and latent-space generation, written from scratch (no `diffusers` for the models) during a 6-week YBIGTA diffusion study that I co-led. Each method is checked against its paper with small, controlled experiments, and negative results are reported as they came out.

## What is implemented

| Week | Topic | Main code |
|---|---|---|
| 1 | DDPM training and ancestral sampling | `ddpm/` |
| 2 | DDIM sampler (eta, step count, step spacing), linear and cosine schedules | `ddpm/sampling.py`, `ddpm/schedule.py` |
| 3-4 | Flow Matching, Reflow, path curvature metrics | `flow/`, `metrics/` |
| 5 | Pretrained VAE latents (encoding, caching, scaling) | `vae/` |
| 6 | Flow Matching in latent space (LDM-style), pixel vs latent comparison | `scripts/train_latent_fm.py` |

Weeks 1-4 use 2D toy data (two moons, swiss roll, 8 gaussians) so every trajectory can be plotted. Weeks 5-6 use CIFAR-10 images through `stabilityai/sd-vae-ft-mse`.

## Key results

- **Sampler correctness:** DDIM with eta=1 and all T steps reproduces DDPM ancestral sampling (max abs difference 2.93e-4 after 1000 steps). Every later comparison builds on this check. See [Results (a)](#a-sanity-checks).
- **Linear vs cosine schedule (negative result):** on 2D toy data, the gap between schedules is about the size of the gap between sampling seeds. See [(c)](#c-linear-vs-cosine-schedule--a-negative-result).
- **Flow Matching vs DDIM:** Flow Matching has the lower transport cost E[||z1 - z0||^2] (0.822 vs 0.863, 3 seeds), as Rectified Flow's Theorem 3.5 predicts. See [(f)](#f-flow-matching-path-curvature-and-transport-cost).
- **Reflow:** a single reflow round already straightens the paths (length ratio 1.855 to 1.002), and further rounds add little. A control that trains for the same extra steps without reflow separates the reflow effect from extra training. See [(h)](#h-reflow-theoretical-behavior-vs-neural-network-approximation-error).
- **Latent setup chosen by measurement:** CIFAR-10 at its native 32x32 reconstructs poorly through the VAE (16.4 dB PSNR), so images are upsampled to 128x128 (36.2 dB). See [Week 5 (a)](#a-resolution-decision--measured-not-assumed).
- **A corrected conclusion:** raw path straightness first suggested latent-space paths were straighter than pixel-space paths. After normalizing for dimension, the result reversed, and the README records both the error and the fix. See [Week 6 (i)](#i-phase-2-2-4-trajectory-curvature-latent-vs-pixel).

## How to read this README

Everything below is the full week-by-week log: roadmap, structure, every experiment with its setup, tables and caveats, and the commands to reproduce them ([Usage](#usage)).

---

## Roadmap

**Week 1 — DDPM**
- [x] Forward process: β/α/ᾱ schedule (`ddpm/schedule.py`)
- [x] Forward process: closed-form q(xₜ|x₀) sampling
- [x] Noise prediction network (MLP) for 2D toy data (`ddpm/model.py`)
- [x] Sinusoidal time embedding (`ddpm/utils.py`)
- [x] Training objective — Algorithm 1 (`ddpm/diffusion.py`)
- [x] Sampling — Algorithm 2 (`ddpm/diffusion.py`)
- [x] Train on toy 2D distributions (`scripts/train_toy.py`)
- [x] Sample + visualize (`scripts/sample_toy.py`)
- [x] Forward-process sanity check notebook

**Week 2 — DDIM + noise schedules**
- [x] Cosine noise schedule (Improved DDPM Eq. 17) — `ddpm/schedule.py`
- [x] Schedule factory (`make_schedule`) + `Schedule` dataclass refactor
- [x] DDIM/DDPM unified sampler (Eq. 12 + Eq. 16, parameterized by η) — `ddpm/sampling.py`
- [x] τ subsequence selection (linear / quadratic striding)
- [x] DDIM encoding (x₀ → x_T) — `ddim_encode`
- [x] FID-style evaluation pipeline (Fréchet distance + energy distance + MMD) — `metrics/`
- [x] Three experiment scripts — `scripts/exp_*.py`

**Week 3 — Score-based SDE / Flow Matching (reading only)**
- [x] No implementation (reading week)

**Week 4 — Flow Matching (Rectified Flow)**
- [x] Linear interpolation path + velocity target (`flow/path.py`)
- [x] Velocity network reusing the week-1 MLP backbone (`flow/model.py`)
- [x] Rectified Flow training objective (`flow/training.py`)
- [x] Euler ODE sampler + trajectory recording (`flow/sampling.py`)
- [x] kNN non-parametric velocity field, paper Eq. 5 (`flow/nonparametric.py`)
- [x] Reflow (`flow/reflow.py`)
- [x] Canonical trajectory representation + DDPM/DDIM adapter (`metrics/trajectory.py`)
- [x] Straightness S(Z) + length ratio + step_cv (`metrics/straightness.py`)
- [x] `alpha_uniform` τ striding (`ddpm/sampling.py`) — negative result, see (g)
- [x] `angle_uniform` τ striding (`ddpm/sampling.py`) — not in the original plan, added
      as a closed-form fix attempt for `alpha_uniform`; also ends up a negative result (g)
- [x] Analytic-Gaussian velocity field sanity check (`scripts/fm_sanity.py`)
- [x] Regression tests incl. t-dependence / collapse check (`scripts/regression_fm.py`)
- [x] Curvature comparison across DDPM/DDIM/DDIM-α-uniform/DDIM-angle-uniform/FM
      (`scripts/exp_curvature.py`)
- [x] Step-count sweep with distribution metrics (`scripts/exp_fm_steps.py`)
- [x] Convergence control: DDPM vs FM learning curves at fixed sampler (`scripts/exp_convergence.py`)
      — not in the original plan, added after noticing the FM-vs-DDIM gap could be a training-budget
      artifact rather than a path effect; see (i)
- [x] Reflow: kNN vs MLP vs a compute-matched "just train longer" control, `k` up to 5
      (`scripts/exp_reflow.py`) — plan allowed pushing to `k=10` if time permitted; stopped at 5
- [ ] `arclength` τ (2-pass, original plan) — **superseded** by the closed-form `angle_uniform`
      before implementation (see (g)); not a gap, a deliberate substitution
- [ ] `exp_extrapolation.py` — not run (time budget)
- [ ] `exp_smoothness.py` — not run (time budget)

**Week 5 — Pretrained VAE / latent space**
- [x] Resolution decision: measured reconstruction PSNR for conditions A (CIFAR-10 32x32) and
      B (CIFAR-10 -> 128x128 upsampled) — **B chosen** (`scripts/vae_reconstruction.py`)
- [x] Condition C (CelebA-HQ/FFHQ 128x128) — **not run**, both because B already resolved the
      decision and because torchvision's CelebA auto-download is confirmed broken in this
      environment (Google Drive rate limit) — see Week 5 (a)
- [x] Encoding-speed budget measurement (`scripts/vae_bench.py`)
- [x] Pretrained VAE loader, cached, CPU/float32 (`vae/pretrained.py`)
- [x] Encode + cache latents with metadata (`vae/cache.py`, `scripts/vae_encode_cache.py`)
- [x] Decode + visualize, MSE/PSNR table (`scripts/vae_reconstruction.py`)
- [x] Latent statistics + dataset-specific `scaling_factor` (`scripts/vae_latent_stats.py`)
- [x] Latent channel visualization (`scripts/vae_latent_viz.py`)
- [x] Sanity checks (`scripts/vae_sanity.py`)
- [x] Week 6 interface contract (`vae.cache.load_latent_cache`, see Week 5 (h))
- [x] Optional: VQ-f4 vs KL-f8 comparison (`vae/vq_compare.py`, `scripts/vae_vq_vs_kl.py`) —
      confounded (f + regularization + resolution-domain all differ at once), reported as such,
      see Week 5 (h)
- [ ] Optional: latent smoothness injection, tiny MNIST VAE — not selected by user, not run

**Week 6 — LDM (latent-space generation)**
- [x] Latent preprocessing toggle, `scale_only`/`scale_and_center` (`vae/latent_transform.py`)
- [x] Flow Matching trained directly on cached VAE latents (`scripts/train_latent_fm.py`)
- [x] Generation + decode pipeline back to images (`scripts/generate_latent_samples.py`)
- [x] Phase 1 sanity checks, 6 asserts incl. round-trip regression (`scripts/latent_fm_sanity.py`)
- [x] Real training run (20000 steps x 3 seeds) + qualitative sample grids
- [x] Latent-centering ablation — negative result, no significant difference (`scripts/exp_latent_centering.py`)
- [x] Pixel-space vs. latent-space step-time measurement + trained pixel-space FM comparison (`scripts/exp_pixel_vs_latent_steptime.py`, `scripts/train_pixel_fm.py`)
- [x] Latent vs. pixel trajectory curvature (`scripts/exp_latent_curvature.py`)
- [ ] Optional: DDPM-on-latent / U-Net backbone / VQ-f4 reproduction / latent reflow — not selected

**Stretch**
- [ ] U-Net backbone for image data

## Structure

```
diffusion_modal_project/
├── README.md
├── requirements.txt
├── LICENSE
├── ddpm/
│   ├── __init__.py
│   ├── schedule.py      # make_schedule factory, Schedule dataclass, linear + cosine
│   ├── sampling.py      # DDIM/DDPM unified sampler, tau striding, ddim_encode
│   ├── model.py         # noise-prediction network (MLP)
│   ├── diffusion.py     # DDPM training objective (Alg 1) + ancestral sampling (Alg 2)
│   └── utils.py         # time embedding, visualization helpers
├── metrics/
│   ├── __init__.py
│   ├── frechet.py       # Frechet distance (pure linear algebra, data-agnostic)
│   ├── features.py      # IdentityFeatures (2D) / InceptionFeatures (image, stub)
│   └── divergence.py    # energy distance, MMD (mode-collapse-sensitive)
├── data/
│   └── toy.py           # 2D toy distributions (two moons, swiss roll, 8-gaussians)
├── vae/                  # Week 5, new package
│   ├── __init__.py
│   ├── pretrained.py    # AutoencoderKL loader (stabilityai/sd-vae-ft-mse), encode/decode
│   ├── datasets.py      # CIFAR-10 (conditions A/B) + CelebA (condition C) image loaders
│   ├── cache.py          # latent cache save/load + metadata, load_latent_cache(flatten=...)
│   └── vq_compare.py    # optional: VQModel (VQ-f4) loader, for the confounded VQ-vs-KL comparison
├── scripts/
│   ├── train_toy.py             # --schedule {linear,cosine}, checkpoint per (schedule, seed)
│   ├── sample_toy.py            # week-1 DDPM ancestral sampling + visualization
│   ├── regression_test.py       # DDPM<->DDIM(eta=1,S=T) correctness regression test
│   ├── schedule_sanity.py       # linear vs cosine alpha_bar/beta sanity check
│   ├── metrics_sanity.py        # FID pipeline sanity checks (identity/floor/analytic shift)
│   ├── mode_collapse_check.py   # frechet vs energy/MMD sensitivity to mode collapse
│   ├── exp_steps.py             # step count x eta x tau grid, with error bars
│   ├── exp_schedule.py          # linear vs cosine, seed-repeated
│   ├── exp_reconstruction.py    # DDIM encode -> decode reconstruction (paper Sec 5.4)
│   ├── vae_bench.py             # Week 5: per-image CPU encoding speed, by condition
│   ├── vae_reconstruction.py    # Week 5: decode + visualize, MSE/PSNR table (A/B/C)
│   ├── vae_encode_cache.py      # Week 5: encode + cache latents with metadata
│   ├── vae_latent_stats.py      # Week 5: per-channel/global stats, scaling_factor
│   ├── vae_latent_viz.py        # Week 5: per-channel latent visualization
│   ├── vae_sanity.py            # Week 5: assert-based sanity checks
│   └── vae_vq_vs_kl.py          # Week 5 optional: confounded VQ-f4 vs KL-f8 comparison
├── notebooks/
│   └── 01_forward_check.ipynb
└── assets/               # result images (see Results below)
```

(`flow/` and other Week 3-4 additions exist too but predate this tree diagram being updated --
see the Roadmap above and `git log` for what's actually in the repo.)

## Results

### (a) Sanity checks

**DDPM ↔ DDIM(η=1.0, S=T) regression test.** The DDIM update rule at η=1
with the full T-step subsequence is mathematically equivalent to DDPM
ancestral sampling — this is the correctness baseline for the whole
sampler: if this doesn't match, nothing downstream can be trusted.

Same seed, same checkpoint: `max|ddpm - ddim| = 2.93e-04`,
`mean|ddpm - ddim| = 5.36e-06` — floating-point-level agreement after 1000
sequential steps. Reproducible via `scripts/regression_test.py` (asserts
`max|diff| < 1e-2`, a loose bound around the true ~1e-4 agreement).

![DDPM vs DDIM regression test](assets/regression_ddpm_vs_ddim.png)

**Schedule sanity.** Cosine's ᾱ_t stays closer to 1 for longer and decays
more gently than linear's, reproducing Improved DDPM Fig. 5. Reproducible
via `scripts/schedule_sanity.py` (asserts both curves are monotonically
non-increasing). "Cosine decays more gently" holds for t <~995 of T=1000
but reverses right at the terminal end — cosine's β approaches the 0.999
clip there, so ᾱ_{T-1} ≈ 2.4e-9 vs linear's ≈ 4.0e-5 (~16,000x smaller) —
so that's a qualitative trend, not an invariant asserted in the script.

![linear vs cosine schedule sanity check](assets/schedule_sanity.png)

### (b) Step count / η / τ comparison

`exp_steps.py` reuses a **single trained model** across the entire grid
below (S × η × τ_type) — only the sampler changes, never the weights. Each
point is the mean ± std over 3 sampling seeds; the dashed line is a
measurement-noise floor (Fréchet/energy/MMD between two independent draws
of the *real* distribution, n=1000 samples per draw here — a metric value
has to clear this before a difference means anything).

Note this floor is **not a universal constant** — Fréchet distance has a
finite-sample bias that shrinks roughly as 1/n, so the floor itself
depends on n and will differ if reproduced at a different sample size.

![metric vs steps, error bars](assets/exp_steps_metrics.png)

Key observation: at an extreme step count (S=5), **quadratic τ clearly
beats linear τ** (Fréchet ≈0.02–0.06 vs ≈0.11–0.15, non-overlapping error
bars) — quadratic striding puts more of its steps near t=0, which matters
most when there are almost none to spare. By S≥50 all curves have
flattened well above the noise floor and the remaining gaps between η/τ
settings are not interpretable — the model's own approximation error
dominates at that point, not the sampler choice.

![sample scatter grid](assets/exp_steps_samples.png)

### (c) Linear vs cosine schedule — a negative result

Unlike (b), comparing schedules requires retraining (the schedule is baked
into `q_sample` during training). `exp_schedule.py` trains 3 models per
schedule (`train_seed ∈ {0,1,2}`, identical steps/hyperparameters
otherwise) and separates two sources of variance (measurement floor from
n=1000 samples per draw, same setup as (b)):

| | Fréchet | Energy | MMD |
|---|---|---|---|
| **training variance** — linear | 0.0050 ± 0.0027 | 0.0071 ± 0.0030 | 0.0031 ± 0.0016 |
| **training variance** — cosine | 0.0028 ± 0.0012 | 0.0039 ± 0.0010 | 0.0014 ± 0.0005 |
| **sampling variance** — linear | 0.0039 ± 0.0014 | 0.0062 ± 0.0021 | 0.0025 ± 0.0011 |
| **sampling variance** — cosine | 0.0034 ± 0.0018 | 0.0049 ± 0.0019 | 0.0020 ± 0.0010 |
| measurement floor | 0.00007 | 0.00019 | 0.00003 |

![linear vs cosine, seed-repeated, vs measurement floor](assets/exp_schedule_variance.png)

**Conclusion: on 2D toy data, the difference between linear and cosine
schedules is not statistically significant** — for every metric, the two
schedules' mean ± std ranges overlap.

Training variance and sampling variance are roughly the **same order of
magnitude** for both schedules (e.g. Fréchet: linear 0.0050 vs 0.0039,
cosine 0.0028 vs 0.0034) — picking a different training seed moves the
result about as much as picking a different sampling seed on a *fixed*
model does. That's exactly why the variance is split out in the first
place: if schedule choice mattered here, its effect would need to clear
noise of this size from two independent sources, and it doesn't. (With
only 3 training seeds, the std estimates above are themselves fairly
uncertain — enough to establish the overlap, not enough to pin down either
variance precisely.)

This is a legitimate result, not a failed experiment. Cosine's original
motivation (Nichol & Dhariwal, 2021) is that in high-resolution images,
the linear schedule drives ᾱ_t to ~0 too quickly, so the last portion of
the reverse process operates on latents that have already lost most of
their information. 2D data has far lower intrinsic dimensionality, so that
failure mode doesn't really arise — "no measurable difference" is the
expected outcome here, not a bug. The offset `s=0.008` in the cosine
schedule is itself evidence of this mismatch: the original paper tuned it
to the pixel bin width (1/127.5) of 8-bit images, a constant with no
equivalent meaning for unconstrained 2D coordinates.

**Caveat worth remembering**: a single-seed run gave linear=0.0045 vs
cosine=0.0003 — a 15x gap that looked like a clear win for cosine. It
disappeared entirely once repeated over seeds. Establishing the
measurement-noise floor *before* trusting a single-run comparison is what
caught this.

### (d) DDIM encoding-decoding reconstruction (paper §5.4)

At η=0 the reverse process is a deterministic ODE, hence invertible:
`x_0 --ddim_encode--> x_T --ddim_sample--> x_0_recon`.

| S | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| per-dim MSE | 0.0330 | 0.00693 | 0.000900 | 0.000257 | 0.0000803 | 0.0000108 | 0.0000031 |

![reconstruction MSE vs steps](assets/exp_reconstruction_mse.png)

The log-log slope is **≈ -1.995** (R² = 0.998, fit over all 7 points) —
essentially exactly -2. DDIM's update rule is a first-order (Euler)
integrator of the underlying probability-flow ODE (paper §4.3), so global
integration error scales as O(1/S); squared error (MSE) then scales as
O(1/S²), i.e. a slope of -2 on a log-log plot. This is a direct numerical
confirmation of that claim, not just a qualitative "more steps is better."

![original vs reconstructed overlay](assets/exp_reconstruction_overlay.png)

### (e) Bonus observation: `pred_x0` amplification at large t

```
pred_x0 = (x_t - sqrt(1 - ab_t) * eps) / sqrt(ab_t)
```

![pred_x0 norm vs 1/sqrt(alpha_bar_t)](assets/exp_steps_predx0_amplification.png)

For t<400, ᾱ_t ≈ 1 so the division is nearly a no-op and `pred_x0`'s norm
tracks the real data scale. From t>500 on, the two curves (mean `‖pred_x0‖`
and `1/√ᾱ_t`) become parallel in log space — the division starts to
dominate. At t=T-1 (linear schedule, T=1000), √ᾱ_t ≈ 0.0063, roughly a
**160x amplifier**: even a well-trained network's small errors in `eps_θ`
get blown up by that factor. This is structural ill-conditioning at large
t, not undertrained weights — and it's exactly why image-space DDPM
implementations clip `pred_x0` to `[-1, 1]`. 2D toy data has no such bound,
so this implementation deliberately doesn't clip.

### (f) Flow Matching: path curvature and transport cost

**Reused**: week-1 `MLPDenoiser` backbone, wrapped (not modified) by `flow.model.VelocityNet`.
**Retrained**: both the DDPM(linear) and FM checkpoints in this section used the *same* budget
(5000 steps, batch 256, lr 1e-3, `train_seed ∈ {0,1,2}`, identical toy-data pool size) — this is
the config-matching step, not yet the convergence-controlled budget from (i). Reproducible via
`scripts/exp_curvature.py` (measurement 1, S=1000 fixed — see the caveat in Notes about why
`length_ratio`/`straightness` are only ever compared at a single, large, fixed S).

| condition | mean path length | mean chord length | E‖z₁−z₀‖² (Thm 3.5) | length_ratio | straightness |
|---|---|---|---|---|---|
| ddim (η=0, linear τ) | 1.003 ± 0.101 | 0.772 ± 0.017 | 0.863 ± 0.013 | 1.704 ± 0.119 | 1.371 ± 0.454 |
| fm | 0.940 ± 0.004 | 0.740 ± 0.010 | **0.822 ± 0.011** | 1.875 ± 0.218 | **0.401 ± 0.006** |

(std = max of training-seed std and sampling-seed std, 3×3 seeds, `scripts/exp_curvature.py`)

![length_ratio decomposition: path / chord / transport cost](assets/exp_curvature_decomposition.png)

**Theorem 3.5, confirmed on 2D toy data.** `E‖z₁−z₀‖²` (the paper's transport-cost quantity) is
significantly lower for `fm` than `ddim` (diff 0.042, more than 3× the larger of the two
variances, 0.013) — rectification already reduces transport cost at `k=1`, before any reflow.

**`length_ratio` is *higher* for `fm`, and that is not a contradiction.** `length_ratio`'s
numerator (path length) *and* denominator (chord length) both differ by condition — `fm`'s chord
is shorter (0.740 vs 0.772, exactly the Theorem 3.5 effect above), and it shrinks by more than the
path length does, so the ratio goes up even though both raw lengths go down. This matches the
paper's own Figure 2(b)/Figure 3(a): **1-rectified flow is not straight yet — it only removes
trajectory crossings.** Genuine straightening is a `k≥2` reflow effect (→ (h)).

**`S=1` behavior, corrected** (an earlier internal report overclaimed "FM does not collapse at
S=1" by comparing FM's `S=1` value against DDIM's `S=2` value — corrected here to matched `S`):
at `S=1`, `ddim`=0.719 and `fm`=0.279 (Fréchet, `scripts/exp_fm_steps.py`) — both far above the
floor (6.9e-5), both collapsed toward their own conditional mean (paper Fig. 5's `N=1`
observation — `scripts/regression_fm.py` asserts this is expected, not a bug), `fm` about 2.6×
better. This is the same *shape* of result as the paper's Table 1(a) 1-step numbers (1-RF 378 vs
VP-ODE 451 — both bad, neither collapse-free). At matched `S=2`, the gap is far more dramatic:
`ddim`=125.0 vs `fm`=0.122 (~1025×) — `ddim` (and every DDIM-family τ, alpha/angle_uniform
included) genuinely blows up at `S=2`, because a 2-step subsequence's tau always includes the
extreme code-index `T-1`, landing exactly in the `pred_x0` amplification regime from (e).

**Caveat**: (f)'s checkpoints use the *original* 5000-step training budget. (i) shows this budget
may not be enough for DDPM to have converged — treat the `fm`-vs-`ddim` gap size here as an upper
bound that includes some unknown amount of convergence-difference confound, not a pure path effect.

### (g) τ reallocation as an attempt to isolate the "velocity component" — a negative result

The paper decomposes VP-ODE's problems into (i) path curvature and (ii) uneven time allocation,
and Figure 5's `α_t = t` condition removes (ii) alone. The discrete-DDIM analogue of "reallocate
`α_t`" is choosing where τ lands. Two closed-form τ choices were implemented in
`ddpm/sampling.py` (purely additive, `regression_test.py` reconfirmed unaffected both times) to
try to isolate (ii):

- `alpha_uniform`: `√ᾱ` evenly spaced (v2's reasoning: RF's `α_t` is DDPM's data-signal
  coefficient `√ᾱ`)
- `angle_uniform`: `φ = arccos(√ᾱ)` evenly spaced (v4's correction to the above — VP's path is an
  ellipse arc in `(x̂₀, ε̂)`-coordinates, so `φ`, not `√ᾱ` itself, is the arc-length-like angle
  parameter)

**Both made things worse, not better**, by far more than sampling variance:

| τ type | Fréchet @ S=10 | step_cv @ S=20 |
|---|---|---|
| linear | 0.0282 | 0.758 |
| alpha_uniform | 0.0539 | 1.558 |
| angle_uniform | 0.0906 | 1.775 |

![step_cv vs S, three tau types](assets/exp_curvature_tau_negative_result.png)

**Diagnosis** (`scripts/_step_profile_diagnostic.py`, S=20, per-step displacement profile):
variance is concentrated at the **noise end** for both `alpha_uniform` and `angle_uniform`
(`tau[-2]`: linear picks 946, angle_uniform picks 691 — a much bigger jump right next to `T-1`),
not the data end where a pure-geometry account would put it, and `‖Δz‖/Δφ` has CV 1.5–1.8 (an
ellipse-arc-length model would predict this ratio stays roughly constant). Both findings point the
same direction: **the cause is `pred_x0` amplification** ((e)'s `1/√ᾱ_t` blow-up, up to ~160×
at the noise end for the linear schedule), not path geometry. Evenly spacing `√ᾱ` or `φ`
necessarily jumps over the region where `√ᾱ` changes slowly (the noise end) in large code-index
strides — and that region is exactly where the network's output is least reliable.

**Continuous-time `α_t` reallocation (the paper's Figure 5) and discrete-timestep reallocation are
not the same operation.** In this setting, the velocity/curvature decomposition the original plan
wanted (`gap(linear→angle_uniform)` = velocity component, `gap(angle_uniform→fm)` = curvature
component) does not work — `gap(linear→angle_uniform)` and `gap(linear→alpha_uniform)` are both
**negative** (S=10 Fréchet: 0.0282 → 0.0906 and → 0.0539, i.e. worse, not better). This is reported
as a closed, negative result, not an unfinished experiment — no third τ variant was attempted.

`cosine` schedule makes this far more extreme: `alpha_uniform` at `S=20` gives `straightness` ≈
660,000 (`cosine`'s `ᾱ_{T-1} ≈ 2.4e-9` dominates the `√ᾱ` linspace's lower endpoint). The
`--tau-clip-start` option added to `make_tau`/`ddim_sample` (purely additive, keyword-only)
brings this down to 6.2 at `--tau-clip-start=0.01` — confirming the risk v2's B-2 section
predicted, and giving a concrete, reproducible fix for anyone who needs `alpha_uniform`/
`angle_uniform` usable on `cosine`.

### (h) Reflow: theoretical behavior vs. neural-network approximation error

**Reused**: the 20000-step FM checkpoints from (i) as the `k=0` baseline (the convergence-control
budget, confirmed before running this so `k`-trends aren't confounded with extra training —
see (i) and §2 below). **Retrained**: `k=1..5` reflow iterations, `train_seed ∈ {0,1,2}`, via
`scripts/exp_reflow.py`. Three conditions per `k`:

- `reflow_k` — normal reflow (`flow.reflow.reflow`): regenerate a deterministic coupling from the
  current model, retrain against it
- `longer_k` — **control**: the *same total additional training steps* as `reflow_k`, but ordinary
  independent-coupling training (`flow.training.train_flow_matching`) — the coupling never changes
- `knn_k` — `flow.nonparametric.KNNVelocityField` reflowed the same way (repeated
  generate-pairs-and-rebuild, no gradient descent, no neural-network approximation error)

![length_ratio / transport cost / distribution quality vs k](assets/exp_reflow_curves.png)

**Prediction ⑥ (length_ratio drops with k) — confirmed, more abruptly than expected.**
`length_ratio` (S=1000, mean ± std over 3 train seeds) goes `1.855 ± 0.114` (k=0) →
`1.002 ± 0.001` (k=1) → `1.000 ± 0.001` (k=5) — saturated at the discretization floor after a
*single* reflow round, not gradually over k=1→2→3 as the paper's Figure 3(a)-(c) shows. Checked
against the S-bias caveat below: this k=1 value stays at 1.0005 whether evaluated at S=20, 100,
500, or 1000 — not an S=1000-discretization artifact. The paper's more gradual straightening is
plausibly a dimensionality effect (2D toy vs. images) — **stated as a hypothesis, not measured**.

**Predictions ⑦+⑨ (Theorem 3.5 monotonicity; kNN vs. MLP divergence) — `length_ratio` can't see
this, `E‖z₁−z₀‖²` can.** Since `length_ratio` saturates at k=1 for *both* `reflow_k` and `knn_k`,
it cannot distinguish them past that point. `E‖z₁−z₀‖²` tells a different story:

| k | reflow_k (MLP) | knn_k |
|---|---|---|
| 0 | 0.753 ± 0.030 | 0.601 ± 0.016 |
| 1 | 0.761 ± 0.029 | 0.523 ± 0.015 |
| 3 | 0.760 ± 0.029 | 0.410 ± 0.013 |
| 5 | 0.759 ± 0.028 | **0.325 ± 0.007** |

`knn_k` decreases **monotonically** (Theorem 3.5's predicted behavior, exactly reproduced) —
`reflow_k` is **flat** from k=1 onward. Theorem 3.5's monotone decrease is confirmed only in the
theoretical (non-parametric, no approximation error) case.

**Prediction ⑧ (small-S distribution metrics improve with k, S=1000 worsens) — observation
differs from the original prediction, and two competing explanations are left open as
hypotheses, not resolved.** What's actually measured: `reflow_k`'s Fréchet improves hugely at
k=1 (S=1: 0.325→0.002, ~160×) and then **stays flat** for k=2..5 at both small and large S.
`knn_k` also jumps at k=1, then **degrades monotonically** at every S (S=1000 Fréchet: 9.2e-3 →
5.6e-2 over k=1..5, ~6×).

- *Observation*: `E‖z₁−z₀‖²` is flat for `reflow_k` (k≥1) and monotonically decreasing for
  `knn_k`. Distribution quality is stable for `reflow_k` and monotonically degrading for `knn_k`.
- *Hypothesis A*: the MLP's limited capacity acts as an implicit regularizer, so it can't chase
  an increasingly-extreme self-generated coupling the way the exact kNN estimator can.
- *Hypothesis B* (simpler): the coupling itself stops changing for `reflow_k` after k=1 (that's
  what the flat `E‖z₁−z₀‖²` means), so there's nothing left to degrade — no active
  regularization needed, `reflow_k`'s stability and its curvature-metric plateau are the *same*
  observation, not two separate facts.
- **The current data does not distinguish these.** A follow-up that would: increase MLP capacity
  or `train_steps` per reflow round so the coupling keeps changing, and check whether distribution
  quality still stays flat. **Not run this week** — a candidate for next week.

**Prediction ⑩ (compute-matched control shows no reflow-specific effect) — confirmed; this is
what makes ⑥ interpretable at all.** `longer_k`'s `length_ratio` stays in a `1.7`–`1.9` band across
all `k` (no downward trend: 1.855 → 1.763 → 1.735 → 1.788 → 1.873 → 1.864) — training longer on an
unchanged independent coupling does not straighten the path. `reflow_k`'s drop to 1.000 is
therefore attributable to the changed coupling, not the extra gradient steps.

**Cost** (`scripts/exp_reflow.py`, corrected — see §4-1 below for the bug this replaces),
cumulative through k=5, backward pass costed at 2× forward:

| condition | pair-gen (fwd) | train (fwd) | train (bwd) | total (fwd-equiv) |
|---|---|---|---|---|
| `reflow_k` | 1,000,000 | 2,560,000 | 2,560,000 | 8,680,000 |
| `longer_k` | 0 | 2,560,000 | 2,560,000 | 7,680,000 |
| `knn_k` | 1,000,000 | 0 | 0 | 1,000,000 |

The paper does not report reflow's own compute cost in its NFE tables — `knn_k` is ~8.7× cheaper
than `reflow_k` here (no backward pass at all) while reproducing the *theoretical* curve, making
it the right tool for "does the theory hold" questions, separate from "does our approximator
realize it."

**Difference from the paper worth flagging**: on CIFAR, the paper's own reflow made things worse
at higher k (1-step FID 5.21 at k=3 vs 4.85 at k=2). Here, `reflow_k`'s distribution quality
**did not degrade** through k=5. Plausibly a scale/dimensionality difference (toy 2D vs. CIFAR) —
**a hypothesis**, not verified further this week.

### (i) Convergence control — how much of FM's advantage is path, how much is budget

**Why this section exists**: (f) and (h)'s `fm`-vs-`ddim`/`ddpm` comparisons use models trained
for a fixed step budget. If one model hadn't converged in that budget, the whole comparison would
be confounded with training quality, not sampler/path quality. `scripts/exp_convergence.py`
checkpoints both models (same architecture family, same data pool, `train_seed ∈ {0,1,2}`) at
`{1000, 2000, 5000, 10000, 20000}` steps and measures Fréchet at a **fixed** sampler (`S=1000`,
so no sampler-choice effects leak in).

![Frechet vs training steps, ddpm vs fm](assets/exp_convergence_curves.png)

**Neither curve is clean, and that itself is the finding.** DDPM oscillates in a
`4e-3`–`16e-3` band across the whole step range with no visible monotonic trend (1000: 0.0116,
2000: 0.0043, 5000: 0.0109, 10000: 0.0040, 20000: 0.0067) — not "still decreasing," not "flat,"
genuinely noisy. FM stays consistently lower (`3e-4`–`2e-3`) and its across-seed variance shrinks
as steps increase (std 1.0e-3 at 1000 steps → 6.9e-5 at 20000 steps). The three clean categories
this experiment was designed to distinguish (both flat / one still decreasing / curves cross) do
not cleanly describe what happened — DDPM's oscillation doesn't fit any of them.

**Conclusion, stated conservatively**: the FM-vs-DDIM gap does not close as the DDPM budget grows
from 5000 to 20000 steps, and even DDPM's single best checkpoint across all seeds/steps (0.0024,
seed-2 at 10000 steps) is still several times worse than FM's typical value — so a pure
"DDPM was underbudgeted" explanation seems unlikely. But because DDPM's curve never settles, **a
convergence-quality confound to the FM-vs-DDIM comparisons in (f) and (h) cannot be ruled out.**
The 20000-step budget was used as the basis for (h)'s `k=0` FM checkpoints for this reason (best
available budget, not because it's confirmed sufficient).

This is a control experiment doing its job, not a failed one — without it, this caveat would not
be known to exist at all.

## Week 5 — Pretrained VAE / Latent Space

Goal: prepare Week 6 (diffusion in latent space, not pixel space) by encoding images to latents
with a pretrained VAE, caching them, and verifying the latents are actually fit to train on — not
just "the encoder ran without crashing." Everything below is a new package (`vae/`) and new
scripts; `ddpm/`, `flow/`, `metrics/` are untouched.

NOTATION: this section's images are always [0,1]-scale unless stated otherwise; the VAE's own
encoder/decoder boundary uses [-1,1] internally (`vae/pretrained.py`'s `to_vae_input`/
`from_vae_output`). Latents are `(N, C, H, W)` with `C=4`; PSNR is always computed at MAX=1.0 on
[0,1] images (`scripts/vae_reconstruction.py`'s `mse_psnr`).

### (a) Resolution decision — measured, not assumed

The roadmap's default target (CIFAR-10, 32x32) and `stabilityai/sd-vae-ft-mse` (a 256x256-class,
f=8 VAE) are a poor match on paper: 32x32 native gives a 4x4x4 latent (too small to be a useful
Week 6 diffusion target) and is far outside the VAE's training distribution. `scripts/
vae_reconstruction.py --conditions A B C --n-samples 64` measured this directly instead of
guessing:

| condition | input | latent shape | MSE | PSNR |
|---|---|---|---|---|
| A — CIFAR-10 32x32 (native) | 32x32 | (4, 4, 4) | 0.023130 | **16.36 dB** |
| B — CIFAR-10 -> 128x128 (upsampled) | 128x128 | (4, 16, 16) | 0.000241 | **36.18 dB** |
| C — CelebA 128x128 (in-domain) | 128x128 | — | — | not run (see below) |

![condition A reconstructions](assets/vae_reconstruction_A.png)
![condition B reconstructions](assets/vae_reconstruction_B.png)

**16.36 dB is visibly bad** (see the condition-A grid above — color shifts, the frog and the
horse-rider both lose their actual shape) and **36.18 dB is close to lossless** for natural images
(condition-B grid: differences are only visible on close inspection, mostly the softness the
bilinear upsample itself already introduced before the VAE ever sees the image). There's no
published fixed "good enough" PSNR bar in the spec for this decision, so the bar used here is the
common informal convention for 8-bit natural images (>30 dB good/near-lossless, <20 dB visibly
degraded) — stated explicitly since it's a judgment call, not a citation.

**Decision: condition B (CIFAR-10 upsampled to 128x128).** A fails clearly enough (16.36 dB, and
visibly so) that it's not a viable Week 6 target; B clears the bar by a wide margin (36.18 dB) at
no extra data-collection cost over A (same CIFAR-10 source, just resized) — per the spec's own
"if B resolves it, C isn't required" framing, condition C was not run for the decision itself.

**Condition C (CelebA-HQ/FFHQ) was additionally confirmed infeasible in this environment**, not
just skipped for cost reasons: `torchvision.datasets.CelebA(..., download=True)` (after installing
`gdown`, since torchvision's own GDrive path needs it) fails with
`FileURLRetrievalError: Too many users have viewed or downloaded this file recently` — a
widely-reported rate-limit on torchvision's CelebA mirror, not specific to this machine. FFHQ isn't
available through torchvision at all and wasn't pursued further (would need a separate
dataset-hosting path, out of scope once B already resolved the decision). `vae/datasets.py`'s
`load_celeba` is implemented and will work if CelebA's GDrive access is ever restored, but it was
never successfully run this week.

### (b) Encoding-speed budget (`scripts/vae_bench.py`)

Measured per-image CPU encoding time (n=100, batch_size=16, one warmup batch excluded) before
picking a caching subset size, following this project's usual "measure the budget before deciding"
convention (see Week 2-4's (c)/(i)):

| condition | ms/image | img/s | 10 min budget | 30 min budget | 60 min budget |
|---|---|---|---|---|---|
| A — 32x32 | 11.8 | 84.7 | ~50,820 images | ~152,462 images | ~304,925 images |
| B — 128x128 | 183.4 | 5.45 | ~3,271 images | ~9,814 images | ~19,629 images |
| C — CelebA 128x128 | — | — | not run (infeasible, see (a)) |

**Chose n=5,000 for the actual cache** (condition B): inside the spec's suggested 2,000-10,000
range, projects to ~15 minutes from the table above (comfortably under the measured 30-minute
budget of ~9,814 images), and large enough for `scripts/vae_latent_stats.py`'s per-channel std
estimate to be stable.

### (c) Encoding + caching (`vae/cache.py`, `scripts/vae_encode_cache.py`)

**`mean` vs `sample` — used `latent_dist.mean` (deterministic).** Reasoning: (1) `.sample()` draws
a fresh Gaussian value per call, so the "same" cached image would silently hold a different latent
depending on when it happened to be encoded — most of the point of caching (reproducibility, not
re-running the VAE) would be undermined; (2) Week 6's own training objective (DDPM's `q(x_t|x_0)`,
or FM's interpolation path) already injects noise as part of what it's learning — stacking the
VAE's posterior sampling on top adds a second, uncontrolled noise source with no paper-specified
role, and would need its own ablation just to characterize; (3) this also matches how Stable
Diffusion's own training pipeline uses the VAE at scale.

**Actual run** (`python -m scripts.vae_encode_cache --condition B --n-samples 5000`): 1019.1s total
(~17.0 min), 203.8 ms/image — about 11% slower than (b)'s 183.4 ms/image estimate. Plausible cause:
(b) benchmarked at batch_size=16 with a warmup batch excluded, while the actual cache run used
batch_size=32 over the full 5,000 images including any later-batch slowdown from other system
load; not investigated further since both numbers land in the same regime and the 30-minute budget
still holds either way. Cached latent shape asserted as `(5000, 4, 16, 16)` in the script itself
(matches `resolution/8` x `4` channels) before saving.

### (d) Latent statistics + dataset-specific `scaling_factor` (`scripts/vae_latent_stats.py`)

The key deliverable for Week 6. `vae.config.scaling_factor` (0.18215) is fit to Stable Diffusion's
own training data (LAION) — applying it to this project's CIFAR-10-derived latents would silently
assume a scale that was never measured here. Measured on the full 5,000-latent cache instead:

| | ch0 | ch1 | ch2 | ch3 | global |
|---|---|---|---|---|---|
| mean | 4.0028 | -1.8964 | 1.7900 | 1.3192 | 1.3039 |
| std (raw) | 4.8767 | 5.8799 | 4.0151 | 3.7897 | 5.1624 |
| std (after `* scaling_factor`) | 0.9447 | 1.1390 | 0.7778 | 0.7341 | **1.0000** |

`scaling_factor = 1 / global_std = 0.19371`. **This dataset's scaling_factor is 1.06x SD's 0.18215
— close, but that closeness is a coincidence of this particular dataset/resolution, not a reason
0.18215 would have been safe to assume without measuring.** Global std lands at exactly 1.0000
after scaling by construction; per-channel std after scaling ranges 0.73-1.14, so no single channel
is wildly off even though they weren't individually targeted.

**Caveat worth flagging for Week 6, found while computing this**: per-channel means are **not**
close to zero — channel 0's mean (4.00) is comparable in magnitude to its own std (4.88). Scaling
by `scaling_factor` fixes the global variance but does nothing about this offset; a diffusion/flow
setup that implicitly assumes roughly zero-mean data (e.g. `x0_noise = randn_like(x1_data)` pairing
zero-mean Gaussian noise with off-center data in `flow/training.py`) will be training on that
mismatch. **Stated as an observation, not fixed here** — Week 5's job was to measure the latent
distribution honestly, not to decide Week 6's normalization scheme; whether to also center (not
just scale) latents before Week 6 training is a Week 6 decision this measurement feeds into, and
`meta["latent_mean"]` is saved in the cache for exactly that reason.

`scripts/vae_latent_stats.py` writes `scaling_factor`/`latent_mean`/`latent_std` back into the
cache file's own metadata (`vae.cache.update_cache_metadata`) and also into a plain
`assets/vae_latent_config.json` (committed to git, unlike the multi-MB `.pt` cache itself) so Week
6 can read the scaling factor without touching `torch.load`.

### (e) Latent channel visualization (`scripts/vae_latent_viz.py`) — qualitative only

![latent channels next to originals](assets/vae_latent_channels.png)

The 4 latent channels look like high-frequency, noise-like grids rather than clean per-channel
"segmentation maps" — there's no channel that visually isolates, say, edges vs color the way some
VAE visualizations show. A few samples show faint low-frequency structure that loosely tracks the
image (e.g. sample 1's ch3 has a darker band roughly where the sky/ground horizon sits; sample 3's
ch2 has a darker region roughly under the frog) but this is a weak, subjective visual impression
from 4 samples, not a measured claim — **stated as an observation, not verified further.**

### (f) Sanity checks (`scripts/vae_sanity.py`)

```
[PASS] latent shape (5000, 4, 16, 16) matches (resolution/8, 4ch)
[PASS] reconstruction PSNR 35.96 dB > 28.0 dB threshold (n=50, MSE=0.000253)
[PASS] scaling_factor-applied std 1.0000 within 1.0 +/- 0.05
```

Threshold justification (same "loose bound around a real measurement" convention as
`regression_test.py`'s 1e-4-measured/1e-2-asserted gap): (a) measured condition B at 36.18 dB on a
different 64-image subset (seed=0); this check re-measures PSNR on 50 images actually drawn from
the cache's own subset (seed=42) and asserts `>28.0 dB` — an ~8 dB margin, loose enough to absorb
ordinary subset-to-subset variance but tight enough that an actual pipeline break (wrong image
scale, wrong VAE, accidental [0,255] input) would still fail it, since any of those drop PSNR by
tens of dB, not ~8.

### (g) Week 6 interface contract

`flow/training.py`'s `train_flow_matching(model, data_sampler, ...)` expects `data_sampler(n) ->
Tensor` of shape `(n, data_dim)` — confirmed by reading `flow/training.py` and `flow/model.py`
directly (both are 2D-toy-data code, unmodified this week). `ddpm.model.MLPDenoiser`'s
`data_dim` constructor arg is not hardcoded to 2, so a flattened `4*16*16=1024`-dim latent plugs in
directly. `vae.cache.load_latent_cache(..., flatten=True)` exists for exactly this:

```python
from vae.cache import load_latent_cache
from ddpm.model import MLPDenoiser
from flow.model import VelocityNet
from flow.training import train_flow_matching

latents, meta = load_latent_cache("assets/vae_latents_B.pt", flatten=True)   # (5000, 1024)
scaled = latents * meta["scaling_factor"]                                     # global std ~= 1.0
data_sampler = lambda n: scaled[torch.randint(0, scaled.shape[0], (n,))]

backbone = MLPDenoiser(data_dim=1024, ...)
model = VelocityNet(backbone, t_scale=...)  # or wrap for ddpm/ instead of flow/
train_flow_matching(model, data_sampler, steps=..., batch_size=..., lr=...)
```

The non-flattened `(N, 4, 16, 16)` path (`flatten=False`, the default) is also available, for a
future U-Net-style backbone (still the unstarted Stretch item in the Roadmap) that wants spatial
structure instead of a flat vector.

### (h) Optional: VQ-f4 vs KL-f8 — a confounded comparison, reported as such

User chose to pursue optional items 1+2 (f=4 comparison / VQ vs KL) after all required items
passed verification. **Preliminary check confirmed the spec's own research note**: the original
LDM `kl-f4` checkpoint (KL-regularized, f=4 — the one that would make "f=4 vs f=8" a
single-variable comparison) is only distributed by CompVis as a `.zip` in the original LDM
format; no diffusers-loadable mirror was found. The only diffusers-loadable f=4 checkpoint located
is `CompVis/ldm-celebahq-256`'s `vqvae` subfolder — confirmed via its loaded config
(`down_block_types` has 3 entries -> 2 downsamples -> **f=4**, `latent_channels=3`,
`sample_size=256`), and it's **VQ-regularized, not KL**. Went with spec option (b): run the
comparison anyway, against `stabilityai/sd-vae-ft-mse` (KL, f=8), with the confound stated
explicitly rather than presented as a clean ablation (`vae/vq_compare.py`'s docstring, and
`scripts/vae_vq_vs_kl.py`).

**Three variables differ at once, not one**: (1) `f`: 4 vs 8, (2) regularization: VQ (codebook)
vs KL (continuous), (3) training-domain resolution: this VQ checkpoint's own `sample_size=256`
vs KL-f8's SD training mix (skews toward 512) — both evaluated here at 128x128, out-of-domain for
both, but not necessarily by the same amount. **Any gap below reflects some unknown mixture of
all three, not a clean answer to either "does VQ or KL reconstruct better" or "does f=4 or f=8
reconstruct better."**

Measured on the same 64-image condition-B set (CIFAR-10 -> 128x128, seed=0) used in (a):

| | model | f | latent shape | latent size | MSE | PSNR |
|---|---|---|---|---|---|---|
| KL-f8 | `stabilityai/sd-vae-ft-mse` | 8 | (4, 16, 16) | 1024 | 0.000241 | 36.18 dB |
| VQ-f4 | `CompVis/ldm-celebahq-256/vqvae` | 4 | (3, 32, 32) | 3072 | 0.000173 | **37.63 dB** |

![KL-f8 vs VQ-f4 reconstructions](assets/vae_vq_vs_kl.png)

VQ-f4 comes out ~1.5 dB ahead, but its latent is **3x larger** (3072 vs 1024 elements/image) —
less spatial compression alone would be expected to help reconstruction fidelity regardless of
VQ vs KL or resolution-domain effects, so a ~1.5 dB gap in VQ-f4's favor is, if anything, a fairly
modest advantage given it's carrying 3x the latent budget. **This data cannot separate how much
of that ~1.5 dB (or its smaller-than-might-be-expected size) comes from `f`, how much from
VQ/KL, and how much from resolution-domain match — stated as an observation, not a conclusion
about any one factor.** No further attempt was made to isolate the variables (would require
either the original `kl-f4.zip` converted to diffusers format, or a from-scratch matched-VQ/KL
training pair — both out of scope for this optional item).

This VQ-f4 checkpoint is **not** used for Week 6 caching — `vae/pretrained.py`'s KL-f8 VAE
(condition B) remains the only VAE in the required pipeline; `vae/vq_compare.py` and
`scripts/vae_vq_vs_kl.py` exist solely for this comparison.

**Not run**: latent smoothness injection (optional item 3) and the tiny MNIST VAE (optional item
4) — user selected only the f=4/VQ-vs-KL comparison; these two were not requested.

## Week 6 — LDM (Latent Space Generation)

Goal: connect Week 5's cached VAE latents to Week 4's Flow Matching backbone and actually generate
images from noise through latent space, instead of pixel space. **Phase 1** (implementation +
sanity-check verification) and **Phase 2** (real training, centering ablation, pixel-vs-latent
comparison, trajectory curvature) are both complete — see (a)-(e) for Phase 1, (f)-(i) for Phase 2.
Phase 2's optional items (DDPM-on-latent, U-Net backbone, VQ-f4 reproduction, latent reflow) were
not selected/started — see "Phase 2 selected items (not started)" at the end of this section.

### (a) Existing code required no modification

`flow/training.py`, `flow/model.py`, `flow/sampling.py`, `flow/path.py`, `ddpm/model.py`,
`vae/cache.py`, and `vae/pretrained.py` were all read directly (not assumed) to check whether
Week 5's (g) interface-contract claim actually holds. It does: `train_flow_matching`'s
`data_sampler(n) -> (n, data_dim)` contract, `MLPDenoiser`'s `data_dim` constructor argument, and
`euler_sample`'s shape-agnostic Euler step are all genuinely derived from the input tensor's shape
at runtime, not hardcoded to 2 anywhere in those files. **All of Week 6 Phase 1 is new files only**
(`vae/latent_transform.py`, `scripts/train_latent_fm.py`, `scripts/generate_latent_samples.py`,
`scripts/latent_fm_sanity.py`) — zero lines changed in `flow/`, `ddpm/`, `vae/cache.py`, or
`vae/pretrained.py`. This also means the 2D-toy path (`scripts/train_toy_fm.py`,
`python -m scripts.fm_sanity`, `python -m scripts.regression_fm`) could not have regressed, and
both were re-run to confirm: both still `PASS` unchanged.

### (b) Latent preprocessing (`vae/latent_transform.py`) — the Week 5 (d) zero-mean caveat

Week 5 (d) measured that this dataset's cached latents are **not** zero-mean per channel (channel
0's mean 4.00 is comparable to its own std 4.88) and flagged this as a caveat for Week 6 to decide
on. `flow/training.py`'s training objective pairs `x0_noise = torch.randn_like(x1_data)` (zero-mean
Gaussian) against `x1_data` every step — if `x1_data` is off-center, that mismatch is baked directly
into the interpolation `xt = t*x1_data + (1-t)*x0_noise` and its regression target.

`vae/latent_transform.py` implements this as a toggle:

```python
normalize_latents(latents_raw, meta, mode)    # "scale_only": raw * scaling_factor
                                                # "scale_and_center": (raw - mean) * scaling_factor
denormalize_latents(latents_norm, meta, mode)  # exact inverse, in the OPPOSITE order:
                                                # normalized / scaling_factor (+ mean, if centered)
```

**`scale_and_center` is the default** — the more defensible choice given the zero-mean training
assumption above, but this is a hypothesis, not yet a verified result; Phase 2's ablation (2-2,
not started) is what actually tests whether it helps. `scale_only` remains available via
`--mode scale_only` for exactly that comparison.

**Shape discipline (the flatten-order trap)**: both functions operate on `(N, C, H, W)` latents,
never on an already-flattened `(N, C*H*W)` vector. `meta["latent_mean"]` is 4 per-channel values;
reshaped to `(1, C, 1, 1)` it broadcasts correctly against `(N, C, H, W)`. Flattening first would
require `repeat_interleave(H*W)` to realign the per-channel mean with the channel-major flatten
order (`c*H*W + h*W + w`) — easy to get subtly wrong. The pipeline order is fixed as: cache
`(N,4,16,16)` → `normalize_latents` (still `(N,4,16,16)`) → flatten → FM train/sample → unflatten →
`denormalize_latents` → `vae.pretrained.decode`.

### (c) Latent FM training (`scripts/train_latent_fm.py`)

Follows `scripts/train_toy_fm.py`'s pattern (fixed-pool, resample-by-index `data_sampler`,
`VelocityNet(MLPDenoiser(...), t_scale=999)`, `train_flow_matching`) but on the flattened,
normalized latent cache instead of 2D toy data.

**Network size — measured, not assumed.** Going from `data_dim=2` to `data_dim=1024` while leaving
`hidden_dim=128` (the 2D-toy default) unchanged only widens the input/output projections; the
hidden layers themselves stay a 128-wide bottleneck for 1024-dim data. Parameter counts by
`hidden_dim` (`num_layers=4` fixed):

| `data_dim` | `hidden_dim` | params |
|---|---|---|
| 2 (2D-toy baseline) | 128 | 87,426 |
| 1024 | 128 | 350,080 |
| 1024 | 256 | 862,976 |
| 1024 | **512** | **2,380,288** |
| 1024 | 768 | 4,552,960 |

**Chose `hidden_dim=512, num_layers=4`** (2,380,288 params, ~27x the 2D-toy baseline): the hidden
layer widens 128→512 (4x), partially absorbing the 512x increase in `data_dim` (2→1024), while
`num_layers` stays at 4 (depth wasn't diagnosed as the bottleneck). **Step-time measured before
committing to this size** (this project's "measure first" convention): 300 steps at
`batch_size=64` took ~3.0-3.6s on this machine (CPU-only, ~10-12ms/step) — comfortably fast, so no
further reduction to 384/256 was needed. `--hidden-dim`/`--num-layers` remain CLI overrides for
Phase 2 if a different size turns out to matter.

Checkpoints save `{state_dict, mode, data_dim, hidden_dim, num_layers, t_scale, cache_path}` (not
just a bare `state_dict`) so `scripts/generate_latent_samples.py` can rebuild the exact architecture
without the caller having to remember/guess it.

### (d) Generation + decode pipeline (`scripts/generate_latent_samples.py`)

`generate_and_decode(model, meta, mode, n, S, ...)` is the reusable core (imported directly by
`scripts/latent_fm_sanity.py`, not reimplemented there): `euler_sample` → unflatten to
`(n, 4, 16, 16)` **before** denormalizing → `denormalize_latents` (scale-inverse then
centering-inverse — the exact reverse order of the forward transform, not "add mean then divide") →
`vae.pretrained.decode` → `(n, 3, H, W)` `[0,1]`-nominal images (unclamped, matching
`vae/pretrained.py`'s own convention). `scripts/generate_latent_samples.py --ckpt <path>` saves an
image grid to `assets/ldm_samples_{mode}_seed{seed}.png`.

### (e) Phase 1 sanity checks (`scripts/latent_fm_sanity.py`) — all 6 required asserts pass

Smoke run: 300 steps, `batch_size=64`, `hidden_dim=512, num_layers=4` (same architecture as (c)'s
production default, not a scaled-down stand-in), `S=20` Euler steps for sampling — a pipeline-
correctness check, not a quality check. Actual output (`python -m scripts.latent_fm_sanity`, `mode`
defaults to `scale_and_center`):

```
mode=scale_and_center  smoke config: steps=300 batch_size=64 hidden_dim=512 num_layers=4

(1) shape integrity
[PASS] shape integrity: cache(5000, 4, 16, 16) -> normalize (unchanged) -> flatten(5000, 1024) -> sampler(64, 1024) -> forward(64, 1024)
[PASS] train_flow_matching completed 300 steps with no shape error (3.2s, 10.7ms/step)

(2) loss decrease
[PASS] loss decreased: first 30-step mean 1.7287 -> last 30-step mean 1.5764 (threshold 1.6768)

(3) generated latent finiteness / (4) decoded image value range
[PASS] generated latents finite: shape (8, 4, 16, 16), min=-4.265 max=4.733
[PASS] decoded image finite and bounded: shape (8, 3, 128, 128), min=-0.389 max=1.355 (bound 50.0)

(5) inverse transform matters
[PASS] inverse transform has a real effect: mean|denorm - no_denorm| = 0.2990 (floor 0.001)

(6) normalize/denormalize round-trip (both modes)
[PASS] round-trip identity (mode=scale_only): max|diff| = 1.91e-06 (bound 1e-04)
[PASS] round-trip identity (mode=scale_and_center): max|diff| = 3.81e-06 (bound 1e-04)

All Week 6 Phase 1 latent-FM sanity checks passed.
```

`--mode scale_only --seed 1` was also run as a second check (both preprocessing modes exercise the
same code path): loss 1.8072 → 1.6084 (also passes its threshold), inverse-transform diff 0.2917 —
same qualitative result, no mode-specific breakage.

Threshold justification (same "loose bound around a real measurement" convention as
`scripts/vae_sanity.py`'s PSNR threshold): the loss-decrease margin (`late_mean < early_mean *
0.97`) is set well below the ~8.7% drop actually measured on this exact smoke config, so it absorbs
seed variance without passing a genuinely flat/broken training loop; the inverse-transform-matters
floor (`1e-3` mean absolute pixel difference) is set far below the ~0.30 actually measured, since
`scaling_factor` alone is a >5x rescale and `scale_and_center` additionally shifts by a per-channel
mean comparable to that channel's own std — skipping the inverse transform is not a subtle bug;
the round-trip tolerance (`1e-4`) sits well above the ~2-4e-6 float32-noise level actually measured
in both modes.

No failures were hit on the original 5 asserts, so there was nothing to fix at Phase 1 time. Check
6 (round-trip) was added *after* Phase 1 was already verified and committed, in response to
feedback that a one-off manual confirmation during verification isn't the same guarantee as a
permanent regression check — matching this project's own `regression_test.py`/`schedule_sanity.py`
convention of catching future breakage, not just today's correctness. It also documents why: check
4's `IMAGE_ABS_MAX_BOUND` was confirmed (by deliberately reversing the inverse-transform order
during Phase 1 verification) to **not** catch a reversed inverse order — it only catches gross
divergence — so round-trip correctness needed its own dedicated, permanent assert rather than
relying on check 4 to cover it.

### (f) Phase 2, 2-1: real training run + generation

Same pipeline as Phase 1's sanity check, just at the real budget: `python -m scripts.train_latent_fm
--mode scale_and_center --steps 20000 --seed {0,1,2}` (step time measured at ~8.55-10ms/step in
Phase 1, so 20000 steps ≈ 3 min/seed — reused as-is, no new code needed), followed by
`scripts.generate_latent_samples` for each checkpoint (`S=50` Euler steps).

![latent FM samples, scale_and_center seed0](assets/ldm_samples_scale_and_center_seed0.png)

**Qualitative read, stated plainly**: these do **not** look like CIFAR-10 photos — they read as
loose, blurry color-blob textures with no recognizable objects. That is the expected outcome stated
up front in `WEEK6_LDM_SPEC.md` ("완벽한 품질을 기대하는 건 아님"): a plain MLP (no convolutional
or spatial inductive bias at all) trained on 5000 images for 20000 steps on a CPU is a tiny budget
by LDM standards. What the samples *do* show: coherent, patch-scale color regions (not pure
per-pixel static) — some spatial structure is being learned, just not enough to resolve into
objects. (b)'s `--mode scale_only` checkpoints look qualitatively similar; no systematic quality
difference was visible by eye, consistent with (g)'s quantitative negative result below.

### (g) Phase 2, 2-2: latent-centering ablation — a negative result

Tests whether Phase 1's default (`scale_and_center`) actually beats `scale_only`, per
`WEEK6_LDM_SPEC.md`'s explicit instruction not to treat the Phase 1 choice as validated. New script
`scripts/exp_latent_centering.py`: both modes' 3 train-seed checkpoints (reusing (f)'s
`scale_and_center` checkpoints, training `scale_only`'s 3 seeds fresh at the identical 20000-step
budget) are sampled (`N=2000`), `denormalize_latents`'d back to **raw latent space** (so both modes
are compared against the one real distribution on equal footing, not against their own differently-
centered normalized targets), and scored against the full 5000-latent cache with
`metrics/frechet.py`/`metrics/divergence.py` (confirmed genuinely data-agnostic — pure numpy linear
algebra, no dimensionality assumptions, works unchanged on 1024-dim flattened latents). Since
`metrics/floor.py`'s `measurement_floor` is hardcoded to `data.toy`'s resamplable distributions, a
local floor was computed instead by splitting the fixed 5000-latent cache into two disjoint
2500-latent halves and scoring them against each other.

| mode | frechet | energy | mmd |
|---|---|---|---|
| `scale_only` | 11290.79 ± 114.32 | 4.857 ± 0.106 | 0.00070 ± 0.00003 |
| `scale_and_center` | 11304.42 ± 177.63 | 4.973 ± 0.263 | 0.00070 ± 0.00004 |
| local floor (n=2500/side) | 1529.63 | 0.147 | 0.00080 |

(Loose end: `scale_only` seed0/1's loss-curve PNGs are missing on disk — lost from an earlier
interrupted training session before this experiment's checkpoints were reused. Not a correctness
issue: this experiment scores checkpoints directly from their saved weights, not from loss
history, and `scale_only` seed2 was retrained fresh with its loss curve intact for comparison.)

**No significant difference on any of the three metrics** — every gap between the two modes'
mean±std ranges overlaps (frechet gap 13.6 vs combined std 114-178; energy gap 0.116 vs combined std
0.11-0.26; mmd gap ~0.00002, smaller than the measurement floor itself). Phase 1's `scale_and_center`
default was chosen on a *plausible* zero-mean-training-objective argument, not a measured one — this
ablation was exactly the test for that argument, and **it does not hold up**: at this training
budget, centering the latents before training makes no measurable difference to how well the
generated distribution matches the real one. Recorded here as a negative result rather than
adjusted after the fact, matching this project's convention from Week 2 (c) and Week 4 (g).
`scale_and_center` is kept as the default regardless (the zero-mean argument is still the more
defensible *prior*, and switching defaults on a null result would be overfitting to this one budget/
seed configuration) — but it should not be cited as "proven better" going forward.

**Bug found and fixed during this experiment**: the Euler sampler occasionally produces a single
non-finite (NaN) sample near the noise end of the trajectory (1/2000 generated latents, `scale_only`
seed1, step 47/50 — consistent with the `pred_x0`-amplification-style instability this project
already documented in Week 4 (e)/(g), just now observed in the FM/latent setting). One NaN row is
enough to poison `np.cov`'s entire 1024x1024 covariance matrix, and `scipy.linalg.sqrtm`/
`np.linalg.eigvalsh` do **not** fail fast on a NaN input — they were observed to churn for 50+
minutes instead of erroring promptly. `generate_raw_flat` in `scripts/exp_latent_centering.py` now
drops non-finite rows before scoring and logs how many were dropped (`n_gen_used` in the saved
JSON) — silent and fast rather than an apparent hang. This is a real, rare (0.05%) sampler
instability, not a metrics-code bug; it just interacted badly with an eigendecomposition that isn't
robust to NaN input.

### (h) Phase 2, 2-3: pixel-space vs. latent-space step time — measured, not assumed

Per `WEEK6_LDM_SPEC.md`'s instruction, step time was measured *before* deciding between option A
(full 128x128 resolution, matching the latent cache's source images exactly) and option B (reduced
resolution, cheaper). New script `scripts/exp_pixel_vs_latent_steptime.py`, same architecture
(`hidden_dim=512, num_layers=4`) as (f)'s latent model, only `data_dim` differs:

| condition | data_dim | params | ms/step | vs. latent |
|---|---|---|---|---|
| latent (16x16x4) | 1,024 | 2,380,288 | 6.89 | 1.0x |
| pixel option A (128x128x3) | 49,152 | 51,711,488 | 188.61 | 27.4x |
| pixel option B (32x32x3, CIFAR-10 native) | 3,072 | 4,479,488 | 14.71 | 2.1x |

Projected wall time for the actual comparison budget (20000 steps):

| budget | latent | pixel A (128) | pixel B (32) |
|---|---|---|---|
| 1 seed | 2.3 min | **62.9 min** | 4.9 min |
| 3 seeds | 6.9 min | 188.6 min (3.1h) | 14.7 min |

Applying the pre-registered decision rule (single-seed 20000-step projection: ≤15min → full 3-seed
budget, ≤90min → reduced 1-seed budget, >90min → abandon for option B): **62.9 minutes → OPTION A,
REDUCED BUDGET.** Option A (the resolution that actually matches the latent cache's source images,
avoiding a resolution-mismatch confound) was affordable at 1 seed, so it was used rather than
falling back to option B — `python -m scripts.train_pixel_fm --resolution 128 --seed 0 --steps
20000` was run to completion (loss 1.26 → ~1.07-1.08, plateauing well before step 20000, sampled
step-log below).

![pixel FM samples, res128 seed0](assets/pixel_fm_samples_res128_seed0.png)

**Caveat this decision carries forward**: only 1 seed of pixel-space training exists (vs. latent's
3), so (i)'s pixel-vs-latent comparison below has no pixel-side seed variance to report — its "floor"
for the pixel side is necessarily 0 (`std` over `n_seeds=1`). This is the documented cost of the
REDUCED BUDGET branch, not an oversight.

### (i) Phase 2, 2-4: trajectory curvature, latent vs. pixel

`scripts/exp_latent_curvature.py` reuses `metrics/trajectory.py`/`metrics/straightness.py` exactly
as-is (no new metric code), fed `euler_sample(..., return_trajectory=True)` output — the same
`S=1000` fixed-S convention Week 4 (f) established (never compare `length_ratio`/`straightness`
across different `S`). Latent: `N=1000`, 3 train-seeds x 2 sampling-seeds (6 combos, training/
sampling variance decomposition, same method as `exp_curvature.py`). Pixel: `N=20` — **not** the
same `N` as latent, an unplanned but necessary deviation found while running this section (below).

| | length_ratio | straightness (raw) | straightness (normalized) | step_cv |
|---|---|---|---|---|
| latent (N=1000, mean, train_std/sampling_std) | 1.0513 (0.0021/0.0004) | 44.52 (0.34/0.34) | 0.1547 (0.011/0.001) | 0.2579 (0.008/0.000) |
| pixel res128 (N=20, 1 seed) | 1.0167 | 266.98 | 0.0375 | 0.1269 |

| metric | verdict |
|---|---|
| `length_ratio` | **OPPOSITE, significant** — latent (1.0513) is *higher* than pixel (1.0167), diff 0.0346 above latent's own floor (0.0021) — pixel again the "straighter" side, not latent |
| `straightness` (raw) | naively "CONFIRMED" — latent (44.52) is ~6x lower than pixel (266.98) — **but this comparison is invalid, see below** |
| `straightness` (normalized) | **OPPOSITE, significant** — latent (0.1547) is *higher* (less straight) than pixel (0.0375), diff 0.1172 well above latent's own floor (0.011) |

**This section's first draft used raw `straightness` and concluded "latent is straighter" — that
conclusion was wrong, caught during verification, and is corrected here.** `metrics/straightness.py`
says explicitly in its own docstring that raw `straightness` is *not* scale/dimension invariant, and
that `normalize=True` exists specifically to be "comparable across datasets" — precisely the
situation here, since pixel's `data_dim` (49,152) is 48x latent's (1,024). Raw `straightness` sums
squared residuals over *all* dimensions, so a space with 48x more dimensions accumulates a much
larger raw value almost by construction, independent of whether its trajectories are actually more
curved per dimension. Once that scale/dimensionality confound is removed (`straightness_norm =
straightness / mean‖z1-z0‖²`), **the result flips: pixel-space trajectories are the straighter
ones, not latent's** — the opposite of the naive raw-number read, and the opposite of what the
spec's own working hypothesis ("does latent space have straighter FM trajectories?") expected.

Reported here as a genuine, unresolved surprise rather than smoothed over — matching this project's
negative-result convention (Week 2 (c), Week 4 (g), and this week's own (g)) — with three honest
caveats about how much weight to put on it. The first two **compound rather than stack
independently**: (1) the pixel side has only **1 trained seed**, period — this is not a new
limitation introduced in this section, it is the direct, unavoidable consequence of (h)'s REDUCED
BUDGET decision (188.61ms/step meant even 1 seed already cost ~63min; 3 seeds would have cost
~3 hours) — so there is no training-seed variance for the pixel side at all, at any `N`. On top of
that, (2) this section's *own* memory limit (below) forced pixel's trajectory sample count down to
`N=20` (vs. latent's `N=1000`) even for that single seed. The result: pixel's reported numbers are
one point estimate from one seed's `N=20` samples, with no floor to compare `sig` against beyond
`std=0.0` over that single estimate — the diff (0.117) is ~11x latent's own `train_std` (0.011),
which is suggestive but not the same statistical footing as (g)'s six-way comparison, and unlike
(g) there is no cheap way to add pixel-side seeds to close that gap (each one costs another ~63min
minimum, per (h)). Separately, (3) this is the *only* place in this project's
metrics history that two spaces of very different `data_dim` have been compared with
`straightness`, so there's no prior baseline for how much dimension-mismatch residual bias
`normalize=True` actually removes in practice versus in theory. `length_ratio`'s own disagreement
with raw `straightness` (in the *same* direction as `straightness_norm`, i.e. also not favoring
latent) is at least corroborating, and is the same kind of apparent contradiction Week 4 (f) already
documented for `ddim` vs `fm` (numerator/denominator both moving), not evidence this run is broken.
**Net read: on the dimension-appropriate metric, this training budget's evidence points toward
pixel-space FM trajectories being straighter than latent-space ones — tentatively, not
conclusively.** No claim is made here about *why* (e.g., whether it's an artifact of the
huge pixel/latent training-step-time asymmetry from (h), or a real geometric effect) — that would
need a matched-budget follow-up, out of scope for this week.

**Bug found and fixed during this experiment**: `euler_sample(..., return_trajectory=True)` keeps
every one of the `S+1` intermediate states in memory. At latent's `N=1000, S=1000, data_dim=1024`
this is ~4.1GB, which worked. Pixel's `data_dim` is 48x larger (49,152 vs 1,024) — running the exact
same `N=1000` for pixel would need **~197GB** and segfaulted the process immediately (exit code
139) on the first attempt. `PIXEL_N_SAMPLES=20` (documented in the script) keeps pixel's raw
trajectory to ~3.7GB, with headroom for the 2-3x transient copies the metric functions make on top.
This is why pixel's `N` differs from latent's in the table above — stated explicitly rather than
silently mismatched, and it only affects each side's own sampling noise, not the shared `S=1000`
convention the comparison actually depends on.

### (j) Presentation follow-up: quality vs. compute, bypassing straightness's dimension mismatch

(i)'s reversal (raw `straightness` said latent was straighter; `straightness_norm` said the
opposite) came with two open questions that `straightness` alone can't answer. The first —
is `N=20` on the pixel side actually reliable? — was checked cheaply first, no new training
needed (`scripts/diag_straightness_n20_variance.py`): resampling latent's own stored `N=1000`
trajectory down to `N=20`, 200 times, gives `straightness_norm` = 0.1421 ± 0.0136 (range
0.109-0.179) — in 0/200 resamples did the estimate come anywhere near pixel's reported 0.0375
(the closest, 0.109, is still ~2.9x higher). **`N=20` sampling noise cannot explain the reversal**,
so it isn't investigated further here. The second, harder question is whether the reversal is a
real geometric effect or a convergence artifact of comparing a 2.38M-param model against a
51.7M-param model (**22x more parameters**, computed directly from (h)'s own params column:
51,711,488 / 2,380,288 = 21.7x) trained for the *same* 20000 steps — structurally the same setup
Week 4 (i) already showed can leave a model under-converged. `scripts/exp_quality_vs_compute.py`
(new) sidesteps the dimension question entirely by asking straightness's actual proxy question
directly: **does fewer sampling steps still give good image quality?**, scored in a space both arms
share (`(N,3,128,128)` `[0,1]` images), so no dimension mismatch is possible. (The convergence
question itself turned out to be answerable too, cheaply and without retraining — see the
convergence-check paragraph below the caveats.)

**Setup**: for `S in {1,5,10,20,50}`, `euler_sample` each arm's checkpoint (latent:
`flow_latent_scale_and_center_seed0.pth`; pixel: `flow_pixel_res128_seed0.pth`), decode (latent
only — `vae.pretrained.decode`; pixel already outputs pixels, just `from_vae_output`'d back to
`[0,1]`), and score both against the same 500-image real reference (`CIFAR-10 -> 128x128`,
`random_state=42`, the same pool this week's latent cache and pixel training both used) with
`energy_distance`/`mmd` (`metrics/divergence.py`, unmodified, pairwise-distance based so
dimension-agnostic — Fréchet was not usable here: a 49,152x49,152 covariance matrix is ~19.3GB).

**MMD turned out to be uninformative at this dimensionality — measured, not assumed.** Before
trusting it, `mmd(x, y)` was run on two independent draws of 49,152-dim uniform noise (same `n`
as this experiment): result 0.04, not ~0. The default RBF bandwidth (`sigma=1.0`,
`metrics/divergence.py`) is calibrated for much lower-dimensional data; at `d=49,152`, essentially
every cross-pair's kernel value underflows to 0, so `mmd = kxx + kyy - 2*kxy` collapses to just
the diagonal self-similarity term (`~1/n_x + 1/n_y`) — a constant that depends only on sample
size, not on distribution similarity. This predicted the actual result exactly: **every single row
of this experiment (both arms, all 5 `S` values) reports `mmd = 0.0120`**, bit-for-bit identical
regardless of arm or step count. `energy_distance` has no such bandwidth parameter and does not
saturate this way, so it is the metric actually used below; `mmd`'s constant value is kept in the
saved JSON for transparency but not charted (a flat line carries no information).

**Results** (`energy_distance` to real CIFAR-10, lower = better; `n_gen=100` per point):

| S | latent (energy) | pixel (energy) | latent total sec (n=100) | pixel total sec (n=100) |
|---|---|---|---|---|
| 1 | 7.1347 | 16.7624 | 40.65 | 0.12 |
| 5 | 6.4320 | 17.1940 | 40.66 | 0.30 |
| 10 | 6.4606 | 17.8102 | 41.91 | 0.47 |
| 20 | 6.5816 | 18.9025 | 39.51 | 0.94 |
| 50 | 6.6673 | 20.3184 | 39.39 | 2.20 |

![sample quality vs. Euler step count](assets/quality_vs_steps.png)
![sample quality vs. wallclock cost](assets/quality_vs_wallclock.png)

**Reported as measured, including the parts that complicate the hoped-for story:**

1. **Latent wins on quality at every single `S` tested** (energy 6.4-7.1 vs. pixel 16.8-20.3, a
   ~2.5-3x gap that never closes) **and saturates almost immediately** — `S=5` (6.43) is already
   about as good as `S=50` (6.67); `S=1` (7.13) is close behind. This is the qualitative behavior
   straight trajectories predict (few steps suffice) and is consistent with, though does not by
   itself prove, `straightness_norm`'s "latent trajectories are less curved" reading being wrong or
   `straightness` capturing something quality doesn't depend on much here — this experiment
   doesn't resolve the (i) reversal, it answers a different, more directly useful question.
2. **Pixel's quality gets monotonically *worse* as `S` increases — 16.76 → 17.19 → 17.81 → 18.90 →
   20.32, strictly increasing across all 5 points, not noise.** This is the surprising result. The
   original hypothesis here was "under-trained vector field, more steps integrate the wrong ODE
   more precisely" — plausible on its own, but the convergence check below (reusing the training
   loss curve already saved by (h), no retrain needed) complicates it: pixel's training loss
   plateaued by ~step 1000-2000 and stayed flat through step 20000, which argues against "just
   needed more identical steps." **A hidden-layer capacity bottleneck (below) is the better-
   supported explanation for both this finding and the loss plateau together, though neither
   alone proves it.**
3. **The wallclock comparison does NOT show latent winning because it's cheaper.** This is the
   part that didn't go the way the motivating hypothesis expected, and it's reported plainly: VAE
   decode cost (~39-42s for `n=100`, i.e. ~400ms/image) is *independent of `S`* and completely
   dominates latent's wallclock. This decode cost was checked against a **condition-matched**
   encode/decode comparison (`batch_size=16`, one warmup batch excluded, `n=100` — identical
   protocol to Week 5 (b)'s `scripts/vae_bench.py` methodology, run fresh in the same session
   rather than reusing the original unmatched numbers), since encode and decode hadn't originally
   been measured under the same batch size (the `n=100`-at-once decode above vs. `vae_bench.py`'s
   `batch_size=16`) or warmup handling, and that mismatch alone could have produced a misleading
   ratio. It didn't: matched conditions give encode 149.4ms/image, decode 378.2ms/image — **decode
   is genuinely ~2.53x slower than encode** (`assets/encode_vs_decode_matched_conditions.json`), if
   anything a larger gap than the original unmatched comparison suggested, not an artifact of it.
   (The matched-run's encode number, 149.4ms, itself
   differs somewhat from `vae_bench.py`'s originally-recorded 183.4ms under the same nominal
   settings — ordinary run-to-run machine-load variation, the same kind Week 5 (c) already noted
   between its own 183.4ms estimate and the actual cache run's 203.8ms; not investigated further
   since it doesn't change which direction the encode-vs-decode comparison points.) Pixel's total
   cost (0.12-2.20s
   for `n=100`) is 20-300x *cheaper* than latent's (~40s) at every matched `S` in this experiment —
   the opposite of "latent is cheaper," because sampling-step cost (where latent's 27.4x-per-step
   advantage from (h) actually lives) is a rounding error next to the one-time VAE decode tax in
   this small-batch (`n=100`) regime. **Latent's quality advantage holds regardless of compute
   budget here, but not because latent is the cheaper option** — it wins on quality outright, and
   loses on wallclock outright, in this experiment. The "matched-compute, latent wins" framing this
   section set out to test is not what the data shows; a fairer statement is "latent produces much
   better images than pixel at every step count and every wallclock cost measured, but paying for
   that requires the fixed VAE-decode cost regardless of how few FM steps are used."

**Caveats (required, not omitted):**
- **The latent arm is capped by the VAE's own reconstruction ceiling (Week 5 (a): condition B
  measured PSNR 36.18dB, not lossless).** No amount of additional FM sampling steps can push latent
  arm quality past whatever the VAE's encode/decode round-trip itself loses — pixel space has no
  equivalent ceiling. Some of latent's quality advantage in this table could look different at a
  hypothetical lossless "VAE," and some of the gap that remains between latent and pixel likely
  still reflects genuine trajectory/generation-quality differences on top of that ceiling — this
  experiment cannot separate the two.
- **The pixel model has 21.7x more parameters than latent's (51,711,488 vs. 2,380,288, from (h)'s
  own table) and was trained for the identical 20000 steps.** This is not a compute-matched or
  capacity-matched comparison of "pixel space" vs. "latent space" in the abstract — it's a
  comparison of two specific checkpoints, one of which had a much larger optimization problem to
  solve in the same budget. Finding 2 above is circumstantial evidence this matters, not proof.

**Convergence check (Week 6 spec's "B" item) — no retrain needed, the answer was already sitting in
a file.** `scripts/train_pixel_fm.py` doesn't save mid-training checkpoints, so the original plan
was either a fresh ~63-minute retrain with checkpointing added, or skip it. Before doing either,
it's worth checking what's already on disk: (h)'s pixel training run already saved
`assets/flow_loss_pixel_res128_seed0.png`, plotting the training loss at every one of the 20000
steps (not just a coarse checkpoint grid) — that's strictly *more* resolution on the convergence
question than 3 checkpoints at 5000/10000/20000 would have given, for zero additional cost.

![pixel FM training loss, full 20000 steps](assets/flow_loss_pixel_res128_seed0.png)

Reading it directly: loss drops from ~1.28 to ~1.09 within the first ~1000-2000 steps, then sits in
a **flat, noisy band (~1.06-1.11) for the remaining ~18000 steps** — two brief spikes (~step 15,500
and ~19,000, up to ~1.15 and ~1.36) recover fully within a few hundred steps and don't shift the
band. Quantified from the every-1000-step log values (the resolution actually recorded during
training): mean loss over steps 1000-5000 is 1.0892, over steps 15000-19000 is 1.0764 — a **1.17%
relative decrease across the last 18000 steps**, essentially flat, especially set against Phase 1
(e)'s smoke-run latent model dropping ~8.7% in just 300 steps at the very start of training.

**This complicates, rather than confirms, the "just needs more steps" story finding 2 proposed as a
hypothesis.** If pixel training loss had still been trending down at step 20000, that would support
"undertrained, more identical steps would likely help." A loss that plateaued 18,000 steps ago and
never moved again argues *against* that specific mechanism — more of the same training probably
would not have closed the gap. A more likely explanation, unchanged by anything measured this
section but consistent with all of it: `train_pixel_fm.py` and `train_latent_fm.py` were
deliberately given the **same `hidden_dim=512`** (per (h)'s design, to isolate `data_dim` as the
only variable) — meaning pixel's hidden layers are a 512-wide bottleneck for **49,152-dim** data (a
96:1 ratio), a much more severe version of the exact bottleneck Phase 1 (c) already diagnosed and
sized up for latent's comparatively mild 1024:512 (2:1) ratio. Under-capacity (the hidden layers,
not the parameter count, which is dominated by the input/output projections) is a better-supported
read of this section's evidence than "insufficient step budget" — though this README does not claim
to have proven it; a `hidden_dim`-swept retrain would be the direct test, out of scope here.

### Phase 2 selected items (not started)

Per `WEEK6_LDM_SPEC.md`, the four optional Phase 2 extensions (DDPM trained on latents for an FM
comparison per Week 4 (f)/(i)'s method; a spatial U-Net backbone using the latent's native `(4,16,16)`
shape instead of flattening; repeating 2-1~2-4 on Week 5's VQ-f4 latents; reflow in latent space) were
not selected or started — the four required items (2-1~2-4) above are what was requested.

## Notes / caveats

- **Training loss is not comparable across schedules.** Changing the
  schedule changes ᾱ_t at every t, which redistributes each t's difficulty
  and its contribution to `L_simple` (uniformly sampled over t). Linear and
  cosine runs' loss curves are measuring different quantities — judge
  schedule differences with `metrics/` (Fréchet/energy/MMD), never with the
  training loss.
- **Notation collision**: the DDIM paper's `α_t` is this codebase's (and
  Ho et al. 2020's) `ᾱ_t` (`alphas_cumprod`) — acknowledged by the DDIM
  authors themselves in Appendix C.2. `ddpm/sampling.py` always spells this
  out as `alpha_bar`/`ab_*`, never bare `alpha`.
- **Fréchet distance is a standard metric but can be relatively insensitive
  to certain shape distortions** — it only looks at mean/covariance, so it
  can miss mode collapse that a same-scale shift would catch just as
  easily. Energy distance and MMD are computed alongside it for this
  reason. Reproducible via `scripts/mode_collapse_check.py`: for this one
  distortion (two_moons collapsed onto a single moon, scored relative to
  the same X+[2,0] shift used in `metrics_sanity.py`), energy and MMD are
  ~1.5x and ~1.9x as reactive as Fréchet distance, respectively — a
  specific, reproducible number for one case, not a general sensitivity
  ranking across metrics or datasets.
- **Metrics are squared distances**: following FID convention,
  `frechet_distance`/`frechet_distance_from_samples` return d², not d.
- **"Cosine decays more gently than linear" is not an invariant**: true for
  t <~995 of T=1000, but cosine's β approaches the 0.999 clip right at the
  terminal end, so ᾱ_{T-1} ≈ 2.4e-9 there vs linear's ≈ 4.0e-5 (~16,000x
  smaller) — a real crossover, not float noise (see (a) and
  `scripts/schedule_sanity.py`). Don't assert `cosine >= linear` everywhere.
- **Notation collision, second one**: `ddpm/` uses `t=0` for data / `t=T` for
  noise; `flow/` (Rectified Flow convention) uses `t=0` for noise / `t=1` for
  data — the *opposite* axis, on purpose (each follows its own paper's
  convention). `metrics/trajectory.py`'s `Trajectory` is the one canonical
  `[0,1]`/noise→data representation both get converted into before any
  curvature metric runs; variable names (`x0_noise`/`x1_data`, never bare
  `x0`/`x1`) are the only defense inside `flow/` itself. See each new file's
  `NOTATION` docstring block.
- **`length_ratio` is biased with respect to `S`**: a discrete polygon's
  length is always ≤ the true curve's arc length (chord ≤ arc), so
  `length_ratio` is biased toward 1 at small `S` — at `S=1` it is *exactly*
  1 regardless of the underlying path. Never compare `length_ratio` (or
  `straightness`) across different `S`; (f) and (h) both fix `S=1000` for
  exactly this reason.
- **`step_cv` is also `S`-dependent** (documented in `metrics/straightness.py`
  since Phase 1) — only compare it across runs with the same `S`, and it's
  undefined/meaningless for `S≤2` (an `S=1` "trajectory" has no step-length
  variance to speak of).
- **`E‖z₁−z₀‖²` (Theorem 3.5's transport-cost quantity) can be more
  sensitive than `length_ratio`** — (h)'s reflow experiment is the clean
  case: `length_ratio` saturates identically for both the neural-network and
  kNN reflow after `k=1`, while `E‖z₁−z₀‖²` keeps moving (flat for the
  network, monotonically decreasing for kNN) and is what actually separates
  "theoretical behavior" from "approximation error." When a curvature metric
  looks saturated, check the transport-cost number before concluding nothing
  is happening.
- **`--tau-clip-start` is close to mandatory for `cosine` + an `α`-based τ
  (`alpha_uniform`/`angle_uniform`)**: without it, `cosine`'s extreme
  `ᾱ_{T-1} ≈ 2.4e-9` tail dominates the `√ᾱ`/`φ` linspace's endpoint and
  `straightness` can diverge into the hundreds of thousands (see (g)).
  `--tau-clip-start=0.01` brings a `cosine`+`alpha_uniform` `S=20` run from
  ~660,000 down to 6.2.
- **kNN bandwidth `h=0.2`** (`flow/nonparametric.py`'s `DEFAULT_BANDWIDTH`)
  is a measured optimum **specific to this pool size (20000) and neighbor
  count (m=200)** — not a universal constant, and not the paper's own
  default (`h=1`, calibrated to a different data scale; `[-1,1]`-scale toy
  data would have the kernel smear over nearly the whole distribution at
  that value). Re-sweep if either `pool` or `m` changes materially — error
  is *not* monotone decreasing in `h` at fixed pool/m (variance dominates
  below `h≈0.15` here).
- **kNN's "direct" and "ratio" numerator forms only agree for `t ≤ 0.9`**,
  not the full `t ≤ 0.99` an earlier draft of this project assumed —
  measured relative disagreement grows from ~0.09 at `t=0.9` to ~8.35 at
  `t=0.999` (`1/(1-t)` amplifies "ratio"'s neighbor-position error). This is
  exactly why `direct` (not `ratio`) is `KNNVelocityField`'s default.

## Usage

```bash
pip install -r requirements.txt

# Run scripts as modules from the project root — running them directly
# (`python scripts/train_toy.py`) fails to import the `data` package.

# train on a toy 2D distribution (week 1, linear schedule by default)
python -m scripts.train_toy --schedule linear --seed 0

# sample from a trained checkpoint (week-1 DDPM ancestral sampler)
python -m scripts.sample_toy --ckpt assets/model.pth

# regression test: DDIM(eta=1.0, S=T) must reproduce DDPM ancestral sampling
python -m scripts.regression_test --ckpt assets/model.pth

# schedule sanity check: linear vs cosine alpha_bar/beta curves
python -m scripts.schedule_sanity

# FID pipeline sanity checks (identity / measurement floor / analytic shift)
python -m scripts.metrics_sanity

# does frechet/energy/mmd notice one moon missing?
python -m scripts.mode_collapse_check

# step count x eta x tau grid -- reuses one checkpoint for everything
python -m scripts.exp_steps --ckpt assets/model.pth

# linear vs cosine, retrained + seed-repeated
python -m scripts.exp_schedule --train-seeds 0 1 2

# DDIM encode -> decode reconstruction test
python -m scripts.exp_reconstruction --ckpt assets/model.pth

# train a Flow Matching velocity model, config-matched to train_toy.py
python -m scripts.train_toy_fm --dist two_moons --seed 0

# FM sanity checks: analytic-Gaussian velocity field, synthetic-trajectory
# unit tests (length_ratio/straightness/step_cv), kNN direct-vs-ratio agreement
python -m scripts.fm_sanity

# FM regression tests: from_ddpm round-trip, S=1 conditional-mean collapse,
# t-dependence (collapse) diagnostic
python -m scripts.regression_fm

# trajectory curvature: DDPM/DDIM/DDIM-alpha_uniform/DDIM-angle_uniform/FM,
# fixed-S=1000 flow-level measurement + S-grid sampler-level step_cv
python -m scripts.exp_curvature

# distribution quality vs step count, same conditions as exp_curvature
python -m scripts.exp_fm_steps

# convergence control: DDPM vs FM learning curves at a fixed S=1000 sampler
python -m scripts.exp_convergence

# reflow: MLP vs kNN vs a compute-matched "just train longer" control
python -m scripts.exp_reflow --k-max 5

# Week 5: per-image CPU VAE encoding speed, by resolution condition (A/B/C)
python -m scripts.vae_bench --conditions A B C --n-samples 100

# Week 5: decode + visualize, MSE/PSNR table -- the resolution-decision evidence
python -m scripts.vae_reconstruction --conditions A B C --n-samples 64

# Week 5: encode + cache latents (condition B chosen, n=5000 -- see README Week 5 (a)/(b))
python -m scripts.vae_encode_cache --condition B --n-samples 5000

# Week 5: per-channel/global latent stats + dataset-specific scaling_factor
python -m scripts.vae_latent_stats --cache assets/vae_latents_B.pt

# Week 5: visualize individual latent channels next to the original image
python -m scripts.vae_latent_viz --cache assets/vae_latents_B.pt --n-show 4

# Week 5: assert-based sanity checks (latent shape, reconstruction PSNR, scaled std)
python -m scripts.vae_sanity --cache assets/vae_latents_B.pt

# Week 5 optional: confounded VQ-f4 vs KL-f8 reconstruction comparison
python -m scripts.vae_vq_vs_kl --n-samples 64

# Week 6 Phase 1: train a Flow Matching model on cached VAE latents
python -m scripts.train_latent_fm --mode scale_and_center --seed 0

# Week 6 Phase 1: sample latents from a checkpoint, decode, save an image grid
python -m scripts.generate_latent_samples --ckpt assets/flow_latent_scale_and_center_seed0.pth

# Week 6 Phase 1: assert-based sanity checks (shape integrity, loss decrease,
# latent finiteness, decoded image range, inverse-transform-matters, round-trip)
python -m scripts.latent_fm_sanity --mode scale_and_center

# Week 6 Phase 2 (2-2): scale_only vs scale_and_center centering ablation
python -m scripts.exp_latent_centering

# Week 6 Phase 2 (2-3): measure pixel-vs-latent step time, decide option A/B
python -m scripts.exp_pixel_vs_latent_steptime

# Week 6 Phase 2 (2-3): train a Flow Matching model directly on CIFAR-10 pixels (no VAE)
python -m scripts.train_pixel_fm --resolution 128 --seed 0 --steps 20000

# Week 6 Phase 2 (2-4): latent (and, if a pixel checkpoint exists, pixel) trajectory curvature
python -m scripts.exp_latent_curvature
```

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic
  Models*. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit
  Models*. ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion
  Probabilistic Models*. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Liu, X., Gong, C., & Liu, Q. (2022). *Flow Straight and Fast: Learning to
  Generate and Transfer Data with Rectified Flow*.
  [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022).
  *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022.
  [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) — source of the
  `stabilityai/sd-vae-ft-mse` VAE architecture used in Week 5.
