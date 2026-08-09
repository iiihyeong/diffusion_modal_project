"""Generate README figures for Week 4 sections (f)-(i) from the already-saved
JSON results (assets/exp_curvature_results.json, exp_fm_steps_results.json,
exp_convergence_results.json, exp_reflow_results.json) -- no re-computation,
just plotting, so it's cheap to re-run after any of those scripts change.

Usage:
    python -m scripts._plot_phase4_figures
"""
import json

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "assets"


def load(name):
    with open(f"{OUT_DIR}/{name}") as f:
        return json.load(f)


def plot_f_decomposition():
    """(f): length_ratio / E||z1-z0||^2 decomposition, ddim vs fm, S=1000."""
    d = load("exp_curvature_results.json")
    m1 = d["measurement_1"]
    conds = ["ddim", "fm"]
    labels = ["ddim", "fm"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(
        axes, ["mean_path_length", "mean_chord_length", "e_chord_sq"],
        ["mean path length", "mean chord length", "E||z1-z0||^2 (Thm 3.5)"]
    ):
        means = [m1[c][metric]["mean"] for c in conds]
        stds = [max(m1[c][metric]["training_std"], m1[c][metric]["sampling_std"]) for c in conds]
        ax.bar(labels, means, yerr=stds, capsize=4, color=["tab:orange", "tab:green"])
        ax.set_title(title)
    fig.suptitle("(f) length_ratio decomposition at S=1000: fm's chord is shorter, not its path")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/exp_curvature_decomposition.png", dpi=120)
    plt.close(fig)
    print(f"saved {OUT_DIR}/exp_curvature_decomposition.png")


def plot_g_tau_negative_result():
    """(g): step_cv vs S for linear / alpha_uniform / angle_uniform -- both worse than linear."""
    d = load("exp_curvature_results.json")
    m2 = d["measurement_2_step_cv"]
    S_grid = d["S_grid"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond, label, color in [("ddim", "linear", "tab:blue"),
                                ("ddim_alpha_uniform", "alpha_uniform (sqrt(ab)-uniform)", "tab:orange"),
                                ("ddim_angle_uniform", "angle_uniform (phi-uniform)", "tab:red")]:
        means = [m2[cond][str(S)]["mean"] for S in S_grid]
        stds = [m2[cond][str(S)]["sampling_std"] for S in S_grid]
        ax.errorbar(S_grid, means, yerr=stds, marker="o", label=label, color=color)
    ax.set_xlabel("S (sampling steps)")
    ax.set_ylabel("step_cv")
    ax.set_xscale("log")
    ax.set_title("(g) tau reallocation negative result: both alpha/angle_uniform WORSE than linear")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/exp_curvature_tau_negative_result.png", dpi=120)
    plt.close(fig)
    print(f"saved {OUT_DIR}/exp_curvature_tau_negative_result.png")


def plot_h_reflow():
    """(h): length_ratio vs k (reflow/longer/knn) and E||z1-z0||^2 vs k (reflow vs knn)."""
    d = load("exp_reflow_results.json")
    summary = d["summary"]
    ks = sorted(int(k) for k in summary["reflow"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    for cond, label, color in [("reflow", "reflow_k", "tab:green"),
                                ("longer", "longer_k (control)", "tab:gray"),
                                ("knn", "knn_k", "tab:purple")]:
        means = [summary[cond][str(k)]["curvature"]["length_ratio"]["mean"] for k in ks]
        stds = [summary[cond][str(k)]["curvature"]["length_ratio"]["std"] for k in ks]
        ax.errorbar(ks, means, yerr=stds, marker="o", label=label, color=color)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="ideal (straight line)")
    ax.set_xlabel("reflow iteration k")
    ax.set_ylabel("length_ratio (S=1000)")
    ax.set_title("length_ratio vs k: reflow saturates at k=1,\nlonger_k control does not move")
    ax.legend(fontsize=8)

    ax = axes[1]
    for cond, label, color in [("reflow", "reflow_k (MLP)", "tab:green"), ("knn", "knn_k", "tab:purple")]:
        means = [summary[cond][str(k)]["curvature"]["e_chord_sq"]["mean"] for k in ks]
        stds = [summary[cond][str(k)]["curvature"]["e_chord_sq"]["std"] for k in ks]
        ax.errorbar(ks, means, yerr=stds, marker="o", label=label, color=color)
    ax.set_xlabel("reflow iteration k")
    ax.set_ylabel("E||z1-z0||^2 (Thm 3.5)")
    ax.set_title("transport cost vs k: kNN keeps improving (theory),\nMLP plateaus (approximation error)")
    ax.legend(fontsize=8)

    ax = axes[2]
    for cond, label, color in [("reflow", "reflow_k (MLP)", "tab:green"), ("knn", "knn_k", "tab:purple")]:
        means = [summary[cond][str(k)]["distribution"]["1000"]["frechet"]["mean"] for k in ks]
        stds = [summary[cond][str(k)]["distribution"]["1000"]["frechet"]["std"] for k in ks]
        ax.errorbar(ks, means, yerr=stds, marker="o", label=label, color=color)
    ax.set_xlabel("reflow iteration k")
    ax.set_ylabel("Frechet @ S=1000")
    ax.set_yscale("log")
    ax.set_title("distribution quality vs k: MLP stable,\nkNN degrades (estimation error accumulates)")
    ax.legend(fontsize=8)

    fig.suptitle("(h) Reflow: length_ratio saturates fast, but E||z1-z0||^2 separates theory from approximation error")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/exp_reflow_curves.png", dpi=120)
    plt.close(fig)
    print(f"saved {OUT_DIR}/exp_reflow_curves.png")


def plot_i_convergence():
    """(i): Frechet vs training steps, ddpm vs fm, with floor."""
    d = load("exp_convergence_results.json")
    curves = d["curves"]
    steps = d["checkpoint_steps"]
    floor = d["floor"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for cond, label, color in [("ddpm", "ddpm (linear, S=1000 DDIM eval)", "tab:blue"),
                                ("fm", "fm (Euler S=1000)", "tab:green")]:
        means = [curves[cond][str(s)]["mean"] for s in steps]
        stds = [curves[cond][str(s)]["std"] for s in steps]
        ax.errorbar(steps, means, yerr=stds, marker="o", label=label, color=color)
    ax.axhline(floor, color="black", linestyle="--", linewidth=1, label=f"measurement floor ({floor:.1e})")
    ax.set_xlabel("training steps")
    ax.set_ylabel("Frechet distance (S=1000, fixed sampler)")
    ax.set_yscale("log")
    ax.set_title("(i) Convergence control: DDPM oscillates, does not cleanly flatten;\nFM consistently lower and more stable")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/exp_convergence_curves.png", dpi=120)
    plt.close(fig)
    print(f"saved {OUT_DIR}/exp_convergence_curves.png")


if __name__ == "__main__":
    plot_f_decomposition()
    plot_g_tau_negative_result()
    plot_h_reflow()
    plot_i_convergence()
