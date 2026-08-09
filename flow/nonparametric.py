"""Non-parametric kNN kernel velocity field (Rectified Flow paper Eq. 5).

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

Reference: Liu, Gong, Liu 2022 (Rectified Flow), Eq. (5).
"""
import numpy as np
import torch

DEFAULT_BANDWIDTH = 0.2  # measured optimum, see class docstring -- NOT the paper's h=1
DEFAULT_NEIGHBORS = 100
CHUNK_SIZE = 256  # bound memory: computing an (chunk, pool, D) distance
                  # tensor per chunk instead of (N, pool, D) all at once


class KNNVelocityField:
    """v(z, t) ~= sum_i w_i * (x1_i - x0_i) / sum_i w_i, restricted to the
    m nearest neighbors of z among {x_t_i = t*x1_i + (1-t)*x0_i}:

        w_i = exp(-||x_t_i - z||^2 / (2 h^2))

    Two mathematically equivalent forms of the numerator:
      - "direct" (default): x1_i - x0_i. No 1/(1-t) blow-up -- safe at
        any t, including near t=1.
      - "ratio": (x1_i - z) / (1-t), the paper's literal Eq. 5. Given
        X_t=z, X_1-X_0 = (X_1-z)/(1-t) in expectation, so the two forms
        are equivalent in the population limit, but "ratio" is numerically
        unsafe as t -> 1 (guarded here with a clamp, not eliminated).
      MEASURED (scripts/fm_sanity.py, spec v3 section 1-3, correcting the
      original spec's "agree for t <= 0.99" assumption): the two forms
      agree closely for t <= 0.9, but NOT for t ~= 0.99 (mean relative
      disagreement ~0.86 at h=0.1, still ~0.24 even at h=0.02 -- bounded
      by finite-pool variance, not eliminated by shrinking h further).
      1-t=0.01 amplifies each neighbor's O(h) position mismatch by
      ~h/(1-t); this is a real, persistent effect, not a bug, and is
      exactly why "direct" (not "ratio") is the default.

    h default: the paper's own default (h=1) is calibrated to its data
    scale and is NOT reused here -- this repo's toy data lives at roughly
    [-1, 1] after data/toy.py's normalization, so h=1 would smear the
    kernel over nearly the whole distribution. MEASURED (scripts/fm_sanity.py,
    against the analytic-Gaussian case, spec 4.1a): with a pool of 20000
    points and m=200 neighbors, error decreases monotonically from h=1.0
    down to h~=0.2, then INCREASES again below h~=0.15 as the kernel
    narrows past the pool's local point spacing and variance starts to
    dominate bias (a genuine finite-sample bias-variance tradeoff, not a
    bug -- see run_knn_convergence_check). `DEFAULT_BANDWIDTH=0.2` reflects
    that measured optimum; it is specific to this pool-size/m combination
    and should be re-swept if either changes substantially
    (scripts/exp_reflow.py, Phase 3, sweeps h again for its own pool sizes).
    """

    def __init__(self, x0_noise_pool, x1_data_pool, *, h: float = DEFAULT_BANDWIDTH,
                 m: int = DEFAULT_NEIGHBORS, form: str = "direct"):
        """
        Args:
            x0_noise_pool: noise side of a paired coupling. shape (pool, D).
            x1_data_pool: data side of the same coupling. shape (pool, D).
                Paired with x0_noise_pool index-for-index (this is what
                makes it a *coupling*, not two independent pools).
            h: kernel bandwidth. See class docstring.
            m: number of nearest neighbors to sum over (clamped to pool size).
            form: "direct" (default) or "ratio". See class docstring.
        """
        x0_noise_pool = _to_numpy(x0_noise_pool).astype(np.float64)
        x1_data_pool = _to_numpy(x1_data_pool).astype(np.float64)
        if x0_noise_pool.shape != x1_data_pool.shape:
            raise ValueError(
                f"x0_noise_pool {x0_noise_pool.shape} and x1_data_pool "
                f"{x1_data_pool.shape} must have matching shape (paired coupling)."
            )
        if form not in ("direct", "ratio"):
            raise ValueError(f"Unknown form '{form}'. Choose from ['direct', 'ratio'].")

        self.x0_noise_pool = x0_noise_pool
        self.x1_data_pool = x1_data_pool
        self.v_pool = x1_data_pool - x0_noise_pool  # x1_i - x0_i, precomputed once
        self.h = h
        self.m = min(m, x0_noise_pool.shape[0])
        self.form = form

    def __call__(self, z, t):
        """Same call interface as a model: (z, t) -> v.

        Args:
            z: query points. shape (N, D). torch.Tensor or ndarray.
            t: query times, broadcastable to (N,). scalar, (N,), or (N, 1).

        Returns:
            v: estimated velocities. shape (N, D). Returned as a
                torch.Tensor (matching z's dtype/device if z was a
                tensor), so this drops into flow.sampling.euler_sample
                exactly like a neural-network model.
        """
        is_tensor = isinstance(z, torch.Tensor)
        device = z.device if is_tensor else None
        dtype = z.dtype if is_tensor else torch.float32

        z_np = _to_numpy(z).astype(np.float64)
        t_np = _to_numpy(t).astype(np.float64).reshape(-1)
        if t_np.size == 1 and z_np.shape[0] > 1:
            t_np = np.full(z_np.shape[0], t_np.item())

        v_out = np.empty_like(z_np)
        for start in range(0, z_np.shape[0], CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, z_np.shape[0])
            v_out[start:end] = self._call_chunk(z_np[start:end], t_np[start:end])

        v_out_t = torch.as_tensor(v_out, dtype=dtype)
        return v_out_t.to(device) if is_tensor else v_out_t

    def _call_chunk(self, z_chunk, t_chunk):
        # x_t_pool_n = t_n*x1_i + (1-t_n)*x0_i, one pool per query point n
        # (each query has its own t) -> shape (chunk, pool, D).
        x_t_pool = (t_chunk[:, None, None] * self.x1_data_pool[None, :, :]
                    + (1 - t_chunk[:, None, None]) * self.x0_noise_pool[None, :, :])
        dists_sq = ((x_t_pool - z_chunk[:, None, :]) ** 2).sum(axis=-1)  # (chunk, pool)

        m = self.m
        nn_idx = np.argpartition(dists_sq, m - 1, axis=1)[:, :m]  # (chunk, m), unordered
        rows = np.arange(z_chunk.shape[0])[:, None]
        nn_dists_sq = dists_sq[rows, nn_idx]

        weights = np.exp(-nn_dists_sq / (2 * self.h ** 2))
        w_sum = weights.sum(axis=1, keepdims=True)
        zero_mask = (w_sum[:, 0] < 1e-300)
        if zero_mask.any():
            # every neighbor weight underflowed to 0 (z far from the pool
            # at this h) -- fall back to an unweighted average over the m
            # nearest rather than dividing 0/0.
            weights[zero_mask] = 1.0
            w_sum[zero_mask] = weights[zero_mask].sum(axis=1, keepdims=True)

        if self.form == "direct":
            numerators = self.v_pool[nn_idx]  # (chunk, m, D)
        else:
            denom = np.clip(1 - t_chunk, 1e-6, None)[:, None, None]  # 1/(1-t) blow-up guard
            numerators = (self.x1_data_pool[nn_idx] - z_chunk[:, None, :]) / denom

        return (weights[:, :, None] * numerators).sum(axis=1) / w_sum


def _to_numpy(arr):
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)
