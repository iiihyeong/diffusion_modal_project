"""Shared trajectory-generation + checkpoint-loading helpers for
exp_curvature.py and exp_fm_steps.py (spec v3 section 2-4: the two scripts
must not each re-implement sampling -- one shared place for it).

Checkpoint conventions (existing, not created by this module):
    DDPM/DDIM: assets/model_{schedule}_seed{train_seed}.pth (week 1/2)
    FM:        assets/flow_{dist}_seed{train_seed}.pth (scripts/train_toy_fm.py,
               spec B-6, trained with the SAME setup as train_toy.py --
               see train_toy_fm.py's docstring)

NOTATION: DDPM/DDIM trajectories are converted through metrics.from_ddpm
into the canonical [0,1]/noise-to-data axis before anything in this module
returns them -- callers only ever see the canonical (Rectified Flow)
convention, never ddpm/'s native t=0-is-data axis.
"""
import torch

from ddpm.model import MLPDenoiser
from ddpm.schedule import make_schedule
from ddpm.sampling import ddim_sample, make_tau
from ddpm.diffusion import p_sample_loop
from flow.model import VelocityNet
from flow.sampling import euler_sample
from metrics import from_flow, from_ddpm

T_SCALE = 999
TIMESTEPS = 1000
DIST = "two_moons"  # matches both train_toy.py's and train_toy_fm.py's default


def load_ddpm_model(schedule_name: str, train_seed: int) -> MLPDenoiser:
    model = MLPDenoiser()
    model.load_state_dict(torch.load(f"assets/model_{schedule_name}_seed{train_seed}.pth"))
    model.eval()
    return model


def load_fm_model(train_seed: int) -> VelocityNet:
    base = MLPDenoiser(data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)
    model = VelocityNet(base, t_scale=T_SCALE)
    model.load_state_dict(torch.load(f"assets/flow_{DIST}_seed{train_seed}.pth"))
    model.eval()
    return model


# condition name -> (schedule_name, tau_type). "fm" and "ddpm" handled separately.
_DDIM_CONDITIONS = {
    "ddim": ("linear", "linear"),
    "ddim_alpha_uniform": ("linear", "alpha_uniform"),
    "ddim_alpha_uniform_cosine": ("cosine", "alpha_uniform"),
    "ddim_angle_uniform": ("linear", "angle_uniform"),
    "ddim_angle_uniform_cosine": ("cosine", "angle_uniform"),
}


def sample_trajectory(condition: str, train_seed: int, sampling_seed: int, n_samples: int,
                       S: int, tau_clip_start: float = None):
    """Returns a canonical metrics.Trajectory for one (condition, train_seed,
    sampling_seed, S) combination. `condition` in {"ddpm", "fm"} union
    _DDIM_CONDITIONS's keys.
    """
    torch.manual_seed(sampling_seed)

    if condition == "fm":
        model = load_fm_model(train_seed)
        x0_noise = torch.randn(n_samples, 2)
        _, traj = euler_sample(model, x0_noise, S=S, return_trajectory=True)
        ts = torch.linspace(0.0, 1.0, S + 1).numpy()
        return from_flow(traj, ts, name="fm")

    if condition == "ddpm":
        schedule = make_schedule("linear", TIMESTEPS)
        model = load_ddpm_model("linear", train_seed)
        # Full-length ancestral sampling (always all T steps, stochastic) --
        # not an ODE. Kept in the canonical Trajectory form for uniform
        # plumbing, but spec v3 section 3 says never compare its
        # length_ratio/straightness on the same axis as the ODE conditions.
        # p_sample_loop (ddpm/diffusion.py) always returns (x, trajectory),
        # no return_trajectory kwarg.
        _, traj = p_sample_loop(model, schedule, shape=(n_samples, 2))
        tau = make_tau(TIMESTEPS, TIMESTEPS, "linear")  # exactly [0, 1, ..., T-1]
        return from_ddpm(traj, tau, TIMESTEPS, name="ddpm")

    if condition in _DDIM_CONDITIONS:
        schedule_name, tau_type = _DDIM_CONDITIONS[condition]
        schedule = make_schedule(schedule_name, TIMESTEPS)
        model = load_ddpm_model(schedule_name, train_seed)
        # return_tau=True: label with the EXACT tau this call used, instead
        # of a separately-recomputed one (which can silently diverge -- this
        # is what tau_clip_start hit before ddim_sample threaded it through).
        _, traj, tau = ddim_sample(model, schedule, shape=(n_samples, 2), n_steps=S,
                                    eta=0.0, tau_type=tau_type, return_trajectory=True,
                                    tau_clip_start=tau_clip_start, return_tau=True)
        return from_ddpm(traj, tau, TIMESTEPS, name=condition)

    raise ValueError(f"Unknown condition '{condition}'")


def sample_final(condition: str, train_seed: int, sampling_seed: int, n_samples: int,
                  S: int, tau_clip_start: float = None):
    """Like sample_trajectory, but returns only the final generated x0
    tensor -- for distribution-quality experiments (exp_fm_steps.py) that
    don't need curvature/Trajectory machinery at all. Exists specifically
    because from_ddpm requires >=2 tau entries (it needs at least one
    interior point to define a trajectory), which S=1 violates (make_tau(1,
    T, ...) is a degenerate single-entry tau=[0], not [0, T-1]) -- S=1 is
    still a perfectly valid *distribution*-quality data point even though
    it can't be wrapped as a canonical Trajectory.
    """
    torch.manual_seed(sampling_seed)

    if condition == "fm":
        model = load_fm_model(train_seed)
        x0_noise = torch.randn(n_samples, 2)
        return euler_sample(model, x0_noise, S=S)

    if condition == "ddpm":
        schedule = make_schedule("linear", TIMESTEPS)
        model = load_ddpm_model("linear", train_seed)
        x, _ = p_sample_loop(model, schedule, shape=(n_samples, 2))
        return x

    if condition in _DDIM_CONDITIONS:
        schedule_name, tau_type = _DDIM_CONDITIONS[condition]
        schedule = make_schedule(schedule_name, TIMESTEPS)
        model = load_ddpm_model(schedule_name, train_seed)
        return ddim_sample(model, schedule, shape=(n_samples, 2), n_steps=S, eta=0.0,
                            tau_type=tau_type, tau_clip_start=tau_clip_start)

    raise ValueError(f"Unknown condition '{condition}'")
