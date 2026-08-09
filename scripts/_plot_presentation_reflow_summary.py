"""Presentation-ready 2-panel summary of the reflow experiment (spec v5/v6
section (h)), reading assets/exp_reflow_results.json -- no recomputation.

Left panel:  length_ratio vs k, reflow_k / longer_k / knn_k.
Right panel: E||z1-z0||^2 vs k, reflow_k (MLP) / knn_k.

Usage:
    python -m scripts._plot_presentation_reflow_summary
"""
import json

import matplotlib.pyplot as plt

OUT_DIR = "assets"

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})


def main():
    with open(f"{OUT_DIR}/exp_reflow_results.json") as f:
        d = json.load(f)
    summary = d["summary"]
    ks = sorted(int(k) for k in summary["reflow"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for cond, label, color, marker in [
        ("reflow", "reflow_k", "tab:green", "o"),
        ("longer", "longer_k (control)", "tab:gray", "s"),
        ("knn", "knn_k", "tab:purple", "^"),
    ]:
        means = [summary[cond][str(k)]["curvature"]["length_ratio"]["mean"] for k in ks]
        stds = [summary[cond][str(k)]["curvature"]["length_ratio"]["std"] for k in ks]
        ax1.errorbar(ks, means, yerr=stds, marker=marker, markersize=9, linewidth=2.5,
                     capsize=4, label=label, color=color)
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="ideal (straight line)")
    ax1.set_xlabel("reflow iteration k")
    ax1.set_ylabel("length_ratio (S=1000)")
    ax1.set_title("reflow_k straightens at k=1;\nlonger_k control does not move")
    ax1.set_xticks(ks)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    for cond, label, color, marker in [
        ("reflow", "reflow_k (MLP)", "tab:green", "o"),
        ("knn", "knn_k", "tab:purple", "^"),
    ]:
        means = [summary[cond][str(k)]["curvature"]["e_chord_sq"]["mean"] for k in ks]
        stds = [summary[cond][str(k)]["curvature"]["e_chord_sq"]["std"] for k in ks]
        ax2.errorbar(ks, means, yerr=stds, marker=marker, markersize=9, linewidth=2.5,
                     capsize=4, label=label, color=color)
    ax2.set_xlabel("reflow iteration k")
    ax2.set_ylabel(r"E$\|z_1-z_0\|^2$  (Thm 3.5)")
    ax2.set_title("MLP plateaus (approximation error);\nkNN keeps improving (theory)")
    ax2.set_xticks(ks)
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path = f"{OUT_DIR}/presentation_reflow_summary.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
