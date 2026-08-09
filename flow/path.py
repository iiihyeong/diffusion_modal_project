"""Interpolation path for Flow Matching / Rectified Flow.

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

Reference: Liu, Gong, Liu 2022 (Rectified Flow); Lipman et al. 2023 (Flow
Matching) -- the linear/optimal-transport path is the special case both
papers train with.
"""


class LinearPath:
    """x_t = t*x1_data + (1-t)*x0_noise,  xdot_t = x1_data - x0_noise.

    The target velocity is t-independent along the straight-line path --
    that's the whole point of this path choice (it makes the per-sample
    regression target trivial to compute), not a simplification we're
    introducing.
    """

    def interpolate(self, x0_noise, x1_data, t):
        """
        Args:
            x0_noise: noise samples. shape (N, D).
            x1_data: data samples. shape (N, D).
            t: interpolation time, broadcastable to (N, 1). Must be drawn
                independently per sample (shape (N, 1)) -- do not pass a
                single scalar shared across the batch, the FM loss needs
                per-example t (see flow.training.train_flow_matching).

        Returns:
            xt: interpolated points. shape (N, D).
        """
        return t * x1_data + (1 - t) * x0_noise

    def target(self, x0_noise, x1_data, t):
        """
        Args:
            x0_noise, x1_data: as in `interpolate`.
            t: unused -- LinearPath's target velocity is constant along
                each sample's own trajectory. Kept as a parameter so this
                class matches the interface a t-dependent path (e.g. a
                future AlphaBetaPath) would need.

        Returns:
            v_target: shape (N, D).
        """
        return x1_data - x0_noise
