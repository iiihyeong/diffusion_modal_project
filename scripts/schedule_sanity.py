"""Schedule sanity check: linear vs cosine alpha_bar_t / beta_t curves
(Improved DDPM Fig. 5 reproduction).

Regenerates assets/schedule_sanity.png and asserts both schedules'
alphas_cumprod are monotonically non-increasing in t.

NOTE on "cosine decays more gently than linear": that's true for the bulk
of the trajectory (t <~995 out of T=1000) but *reverses* right at the
terminal end. Cosine's beta approaches the 0.999 clip there, so its
alpha_bar crashes to near-zero faster than linear's: at t=T-1,
alpha_bar_cosine ~= 2.4e-9 vs alpha_bar_linear ~= 4.0e-5 (cosine ~16,000x
smaller). So "cosine >= linear at every t" is NOT a safe invariant to
assert -- it's false for the last handful of timesteps. This matches an
independently-implemented teammate repo's numbers exactly, which is a
useful cross-check that both implementations are correct.

Usage:
    python -m scripts.schedule_sanity
"""
import argparse

import matplotlib.pyplot as plt

from ddpm.schedule import make_schedule


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--out-dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()

    lin = make_schedule("linear", args.timesteps)
    cos = make_schedule("cosine", args.timesteps)

    lin_ac = lin.alphas_cumprod
    cos_ac = cos.alphas_cumprod

    monotonic_lin = bool((lin_ac[1:] <= lin_ac[:-1]).all())
    monotonic_cos = bool((cos_ac[1:] <= cos_ac[:-1]).all())
    # Diagnostic only, not asserted: cosine decays more gently than linear
    # for most of the trajectory but crosses back *below* it right at the
    # terminal end (see module docstring) -- "cosine >= linear everywhere"
    # is not actually true, so it can't be a safety invariant here.
    crossover = (cos_ac < lin_ac).nonzero(as_tuple=True)[0]

    print(f"linear alphas_cumprod monotonically non-increasing: {monotonic_lin}")
    print(f"cosine alphas_cumprod monotonically non-increasing: {monotonic_cos}")
    if len(crossover) == 0:
        print("cosine alphas_cumprod >= linear at every t")
    else:
        print(f"cosine alphas_cumprod dips below linear's for t in "
              f"[{crossover[0].item()}, {crossover[-1].item()}] "
              f"({len(crossover)} of {args.timesteps} steps) -- expected near t=T-1, see docstring")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(lin_ac.numpy(), label="linear")
    axes[0].plot(cos_ac.numpy(), label="cosine")
    axes[0].set_title("alphas_cumprod (ᾱ_t) vs t")
    axes[0].set_xlabel("t")
    axes[0].legend()

    axes[1].plot(lin.betas.numpy(), label="linear")
    axes[1].plot(cos.betas.numpy(), label="cosine")
    axes[1].set_title("betas (β_t) vs t")
    axes[1].set_xlabel("t")
    axes[1].legend()

    fig.tight_layout()
    out_path = f"{args.out_dir}/schedule_sanity.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("saved", out_path)

    assert monotonic_lin, "linear alphas_cumprod is not monotonically non-increasing -- schedule.py regressed"
    assert monotonic_cos, "cosine alphas_cumprod is not monotonically non-increasing -- schedule.py regressed"
    print("PASS")


if __name__ == "__main__":
    main()
