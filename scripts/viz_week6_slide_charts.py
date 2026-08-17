"""Supplementary presentation charts (not a Phase 1/2 deliverable): two bar
charts for Week 6's closing slide (pixel-vs-latent step time, and raw vs.
normalized straightness). Numbers are read directly from the saved results
JSONs, not retyped, so the charts can't drift from the README's own figures.

Usage:
    python -m scripts.viz_week6_slide_charts
"""
import json

import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe pair, fixed assignment (latent=blue, pixel=orange)
# used consistently across both charts -- color follows the entity, not order.
COLOR_LATENT = "#0072B2"
COLOR_PIXEL = "#E69F00"


def make_steptime_chart(out_path: str):
    d = json.load(open("assets/pixel_vs_latent_steptime.json"))
    ms = d["ms_per_step"]
    labels = ["latent\n(1024-dim)", "pixel-128\n(49152-dim)"]
    values = [ms["latent"], ms["pixel_a_128"]]
    colors = [COLOR_LATENT, COLOR_PIXEL]

    fig, ax = plt.subplots(figsize=(4.5, 4.3))
    bars = ax.bar(labels, values, color=colors, width=0.55)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.02,
                 f"{v:.2f} ms/step", ha="center", va="bottom", fontsize=10)
    ratio = d["ratio_to_latent"]["pixel_a_128"]
    ax.text(1, values[1] * 0.5, f"{ratio:.1f}x", ha="center", va="center",
             fontsize=15, fontweight="bold", color="white")
    ax.set_ylim(0, max(values) * 1.15)
    ax.set_ylabel("ms / training step")
    ax.set_title("Step time: latent vs. pixel-space FM\n(same architecture, data_dim differs)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def make_straightness_chart(out_path: str):
    d = json.load(open("assets/exp_latent_curvature_results.json"))
    lat_raw = d["latent"]["straightness"]["mean"]
    pix_raw = d["pixel"]["straightness"]["mean"]
    lat_norm = d["latent"]["straightness_norm"]["mean"]
    pix_norm = d["pixel"]["straightness_norm"]["mean"]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))

    for ax, title, lat_v, pix_v, note in [
        (axes[0], "raw straightness\n(NOT dimension-invariant)", lat_raw, pix_raw,
         "naive read: latent looks straighter"),
        (axes[1], "straightness_norm\n(dimension-/scale-free)", lat_norm, pix_norm,
         "corrected: pixel is actually straighter"),
    ]:
        bars = ax.bar(["latent", "pixel"], [lat_v, pix_v],
                       color=[COLOR_LATENT, COLOR_PIXEL], width=0.55)
        for bar, v in zip(bars, [lat_v, pix_v]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(lat_v, pix_v) * 0.02,
                     f"{v:.4f}", ha="center", va="bottom", fontsize=10)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(note, fontsize=8.5, style="italic")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle("Latent vs. pixel FM trajectory straightness: raw metric flips\n"
                  "once dimension (1024 vs 49152) is accounted for", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    make_steptime_chart("assets/steptime_comparison.png")
    make_straightness_chart("assets/straightness_comparison.png")
