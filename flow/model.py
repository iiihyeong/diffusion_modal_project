"""Velocity network v_theta(x_t, t) for Flow Matching, reusing the week-1
MLP backbone (ddpm.model.MLPDenoiser) via a thin wrapper. ddpm/model.py
itself is not modified.

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.
"""
import torch.nn as nn


class VelocityNet(nn.Module):
    """Wraps a DDPM-style noise-prediction backbone (e.g. MLPDenoiser) as
    an FM velocity network by rescaling FM's continuous t in [0,1] into
    the backbone's embedding-index range [0, t_scale] before calling it.

    Approved as Option A in WEEK4_SPEC_v2_PHASE1_APPROVAL.md, section B-4.
    Verified in Phase 0 that neither `MLPDenoiser.forward` nor
    `ddpm.utils.sinusoidal_time_embedding` ever casts `t` to `.long()` or
    uses it for indexing -- it's a pure broadcast multiply against a fixed
    frequency table (`ddpm/utils.py:14-31`, `ddpm/model.py:48-64`) -- so a
    float `t` flows through without quantization. The backbone's per-layer
    time injection (`h = layer(h); h = h + t_emb; h = act(h)`, every hidden
    layer, `ddpm/model.py:56-60`) is preserved automatically here because
    this wrapper calls the backbone's own forward() unmodified and never
    reaches into its internals.

    DIRECTION CAVEAT (B-4 point 2): the embedding index is a monotone
    position label, not a meaningful "timestep" outside the backbone it was
    calibrated for. FM's t=0 (noise) maps to embedding index 0, which is
    DDPM's DATA side -- the opposite meaning at the same index. This is
    harmless functionally (the network learns whatever mapping the loss
    asks for), but:
      - do NOT try to "fix" this by flipping the scaling here -- there is
        nothing to align, and flipping only adds confusion later when
        comparing v(x, t) across FM and DDPM at "the same t"
      - do NOT initialize FM weights from a DDPM checkpoint -- the two
        embeddings are calibrated to opposite conventions, so "matching"
        indices between them carry no shared meaning
    """

    def __init__(self, base_model: nn.Module, t_scale: int):
        """
        Args:
            base_model: a DDPM-style backbone, callable (x_t, t_index) ->
                out, where t_index is broadcast over shape (batch,) and is
                NOT `.long()`-cast or used for indexing internally (true
                for ddpm.model.MLPDenoiser as verified above -- re-verify
                before reusing this wrapper with a different backbone).
            t_scale: the embedding-index scale: FM's t=1 maps to embedding
                index `t_scale`. Pass `schedule.timesteps - 1` (the T the
                backbone's embedding was calibrated against). Required, no
                default -- a silently-wrong T would corrupt every
                downstream curvature/velocity comparison without any
                visible error (B-4 point 1).
        """
        super().__init__()
        self.base_model = base_model
        self.t_scale = t_scale

    def forward(self, xt, t):
        """
        Args:
            xt: current interpolated state. shape (batch, data_dim).
            t: FM time in [0, 1]. shape (batch,) or (batch, 1).

        Returns:
            v_pred: predicted velocity. shape (batch, data_dim).
        """
        t_index = t.reshape(-1) * self.t_scale  # [0,1] -> [0, t_scale], stays float
        return self.base_model(xt, t_index)
