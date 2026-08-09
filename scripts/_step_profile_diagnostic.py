"""One-off diagnostic (spec v4 section 2-3): at S=20, for each tau_type in
{linear, alpha_uniform, angle_uniform}, print the actual tau, per-step
displacement ||dz_i||, the angle increment dphi_i = phi(tau_i)-phi(tau_{i+1}),
and the ratio ||dz_i||/dphi_i (the ellipse's local "speed" in angle-space).

Judgment (spec v4 section 2-3):
  - displacement variance concentrated at the DATA end -> geometric (ellipse)
    model is right, angle_uniform should fix it
  - displacement variance concentrated at the NOISE end -> pred_x0
    amplification (README section (e)) is the real driver, angle_uniform
    won't fix it
  - roughly constant ||dz_i||/dphi_i -> the ellipse approximation holds;
    large swings -> real curvature (x_hat_0 changing a lot along the path)

Usage:
    python -m scripts._step_profile_diagnostic
"""
import numpy as np
import torch

from ddpm.schedule import make_schedule
from ddpm.sampling import ddim_sample, make_tau
from scripts._curvature_common import load_ddpm_model, TIMESTEPS

S = 20
N_SAMPLES = 500
TRAIN_SEED = 0
SAMPLING_SEED = 100


def main():
    schedule = make_schedule("linear", TIMESTEPS)
    model = load_ddpm_model("linear", TRAIN_SEED)
    sqrt_ab = schedule.alphas_cumprod.double().sqrt().numpy().clip(-1.0, 1.0)
    phi_all = np.arccos(sqrt_ab)  # (T,), ascending in code-index

    for tau_type in ["linear", "alpha_uniform", "angle_uniform"]:
        torch.manual_seed(SAMPLING_SEED)
        _, traj, tau = ddim_sample(model, schedule, shape=(N_SAMPLES, 2), n_steps=S, eta=0.0,
                                    tau_type=tau_type, return_trajectory=True, return_tau=True)
        tau_np = tau.numpy()
        print(f"=== tau_type={tau_type} ===")
        print(f"tau = {tau_np.tolist()}")

        # traj: [x_T, x@tau[-2], ..., x@tau[0], x_0] (len(tau)+1), matching
        # from_ddpm's documented correspondence. Step i (0-indexed, i=0..S-1
        # in walk order from noise to data) goes traj[i] -> traj[i+1].
        traj_np = [t.detach().cpu().numpy() for t in traj]
        dz = [np.linalg.norm(traj_np[i + 1] - traj_np[i], axis=-1).mean() for i in range(len(traj_np) - 1)]

        # phi at the code-indices actually visited, in WALK order (noise->data):
        # traj[0] is at tau[-1]=T-1 (conceptually), traj[1] at tau[-2], ...,
        # traj[-2] at tau[0], traj[-1] at the ab:=1 sentinel (phi=0 exactly).
        phi_walk = phi_all[tau_np[::-1]].tolist() + [0.0]  # length len(tau)+1, matches traj

        dphi = [phi_walk[i] - phi_walk[i + 1] for i in range(len(phi_walk) - 1)]  # positive: phi decreases noise->data

        print(f"||dz_i|| (walk order, noise->data): {np.round(dz, 4).tolist()}")
        print(f"dphi_i                              : {np.round(dphi, 4).tolist()}")
        ratio = [d / p if p > 1e-9 else float('nan') for d, p in zip(dz, dphi)]
        print(f"||dz_i|| / dphi_i                    : {np.round(ratio, 4).tolist()}")

        dz_arr = np.array(dz)
        first_half_var = dz_arr[:len(dz_arr) // 2].var()
        second_half_var = dz_arr[len(dz_arr) // 2:].var()
        # walk order is noise->data, so "first half" = noise end, "second half" = data end
        concentrated = "DATA end" if second_half_var > first_half_var else "NOISE end"
        print(f"var(||dz||) noise-half={first_half_var:.4f}  data-half={second_half_var:.4f}  "
              f"-> variance concentrated at {concentrated}")
        ratio_arr = np.array([r for r in ratio if not np.isnan(r)])
        print(f"||dz||/dphi CV = {ratio_arr.std() / max(abs(ratio_arr.mean()), 1e-9):.4f} "
              f"(low -> ellipse model holds; high -> real curvature)")
        print()


if __name__ == "__main__":
    main()
