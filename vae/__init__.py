"""Week 5: pretrained VAE encoding + latent-space caching, built on top of
`diffusers.AutoencoderKL`. New package, additive only -- does not modify
ddpm/, flow/, or metrics/.

NOTATION:
    Image scale: `stabilityai/sd-vae-ft-mse` (like Stable Diffusion) expects
    encoder input in [-1, 1], NOT [0, 1]. Every function in this package
    that touches raw images is explicit in its docstring about which scale
    it expects/returns -- see `vae/pretrained.py`'s module docstring for
    the full convention.

    Latent layout: `(N, C, H, W)` with C=4 (the SD VAE's latent channel
    count), matching PyTorch's image-tensor convention. `vae/cache.py`'s
    `load_latent_cache(..., flatten=True)` returns `(N, C*H*W)` instead,
    for backbones (e.g. `ddpm.model.MLPDenoiser`, reused by `flow/`) that
    expect flat vectors.
"""
