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
