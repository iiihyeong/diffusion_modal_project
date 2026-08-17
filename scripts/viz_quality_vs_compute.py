"""Presentation charts for scripts/exp_quality_vs_compute.py's results
(not a Phase 1/2 deliverable). Two charts: quality (energy distance, lower
is better) vs. step count S, and vs. wallclock seconds -- numbers read
directly from the saved JSON, not retyped.

Usage:
    python -m scripts.viz_quality_vs_compute
"""
import json

import matplotlib.pyplot as plt

COLOR_LATENT = "#0072B2"
COLOR_PIXEL = "#E69F00"


def load_series(d, arm):
    rows = sorted([r for r in d["results"] if r["arm"] == arm], key=lambda r: r["S"])
    return [r["S"] for r in rows], [r["energy"] for r in rows], [r["total_sec"] for r in rows]


def main():
    d = json.load(open("assets/quality_vs_compute_results.json"))
    s_lat, e_lat, w_lat = load_series(d, "latent")
    s_pix, e_pix, w_pix = load_series(d, "pixel")

    # (a) quality vs step count
    fig, ax = plt.subplots(figsize=(5.5, 4.3))
    ax.plot(s_lat, e_lat, "o-", color=COLOR_LATENT, label="latent (VAE decode)", linewidth=2, markersize=7)
    ax.plot(s_pix, e_pix, "o-", color=COLOR_PIXEL, label="pixel (no VAE)", linewidth=2, markersize=7)
    ax.set_xlabel("Euler steps (S)")
    ax.set_ylabel("energy distance to real CIFAR-10 (lower = better)")
    ax.set_title("Sample quality vs. step count\n(same S, same real reference, n_gen=100)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("assets/quality_vs_steps.png", dpi=150)
    plt.close(fig)
    print("saved assets/quality_vs_steps.png")

    # (b) quality vs wallclock (log-x: latent's wallclock is decode-dominated
    # and nearly constant across S, ~40s; pixel's spans 0.1-2.2s)
    fig, ax = plt.subplots(figsize=(5.5, 4.3))
    ax.plot(w_lat, e_lat, "o-", color=COLOR_LATENT, label="latent (VAE decode)", linewidth=2, markersize=7)
    ax.plot(w_pix, e_pix, "o-", color=COLOR_PIXEL, label="pixel (no VAE)", linewidth=2, markersize=7)
    ax.set_xscale("log")
    ax.set_xlabel("wallclock seconds for n_gen=100 images (log scale)")
    ax.set_ylabel("energy distance to real CIFAR-10 (lower = better)")
    ax.set_title("Sample quality vs. wallclock cost\n(latent's cost is VAE-decode-dominated, see caveat)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, which="both")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("assets/quality_vs_wallclock.png", dpi=150)
    plt.close(fig)
    print("saved assets/quality_vs_wallclock.png")


if __name__ == "__main__":
    main()
