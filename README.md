# Diffusion from Scratch

Denoising Diffusion Probabilistic Models (Ho et al., 2020) and Denoising
Diffusion Implicit Models (Song et al., 2021), implemented from scratch in
PyTorch — no `diffusers`, no `einops`. Built as a learning project to
understand the forward/reverse diffusion process, the training objective,
and both the stochastic (DDPM) and deterministic (DDIM) sampling procedures
at the tensor level.

Trained and evaluated on 2D toy distributions (two moons, swiss roll,
8-gaussians) so the full pipeline stays fast to iterate on and easy to
visualize — including things (encode/decode trajectories, per-step `pred_x0`
estimates) that are much harder to inspect once the data is images.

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
├── scripts/
│   ├── train_toy.py             # --schedule {linear,cosine}, checkpoint per (schedule, seed)
│   ├── sample_toy.py            # week-1 DDPM ancestral sampling + visualization
│   ├── regression_test.py       # DDPM<->DDIM(eta=1,S=T) correctness regression test
│   ├── schedule_sanity.py       # linear vs cosine alpha_bar/beta sanity check
│   ├── metrics_sanity.py        # FID pipeline sanity checks (identity/floor/analytic shift)
│   ├── mode_collapse_check.py   # frechet vs energy/MMD sensitivity to mode collapse
│   ├── exp_steps.py             # step count x eta x tau grid, with error bars
│   ├── exp_schedule.py          # linear vs cosine, seed-repeated
│   └── exp_reconstruction.py    # DDIM encode -> decode reconstruction (paper Sec 5.4)
├── notebooks/
│   └── 01_forward_check.ipynb
└── assets/               # result images (see Results below)
```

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
```

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic
  Models*. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit
  Models*. ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion
  Probabilistic Models*. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
