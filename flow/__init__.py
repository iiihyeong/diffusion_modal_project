"""Flow Matching / Rectified Flow implementation (Week 4).

NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
    t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
    x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.

No `diffusers`, no `einops`. Everything here is implemented by hand, same
policy as ddpm/.
"""
