# DDPM from Scratch

Denoising Diffusion Probabilistic Models (Ho et al., 2020), implemented from
scratch in PyTorch — no `diffusers`, no `einops`. Built as a learning project
to understand the forward/reverse diffusion process, the training objective,
and the sampling procedure at the tensor level.

Trained and evaluated on 2D toy distributions (two moons, swiss roll,
8-gaussians) so the full pipeline stays fast to iterate on and easy to
visualize.

## Results

_TBD — training runs and sample visualizations will be added here._

<!-- ![toy samples](assets/toy_samples.png) -->

## Roadmap

- [ ] Forward process: β/α/ᾱ schedule (`ddpm/schedule.py`)
- [ ] Forward process: closed-form q(xₜ|x₀) sampling
- [ ] Noise prediction network (MLP) for 2D toy data (`ddpm/model.py`)
- [ ] Sinusoidal time embedding (`ddpm/utils.py`)
- [ ] Training objective — Algorithm 1 (`ddpm/diffusion.py`)
- [ ] Sampling — Algorithm 2 (`ddpm/diffusion.py`)
- [ ] Train on toy 2D distributions (`scripts/train_toy.py`)
- [ ] Sample + visualize (`scripts/sample_toy.py`)
- [ ] Forward-process sanity check notebook
- [ ] Results section with sample images / gifs
- [ ] (Stretch) U-Net backbone for image data

## Structure

```
diffusion-from-scratch/
├── README.md
├── requirements.txt
├── LICENSE
├── ddpm/
│   ├── __init__.py
│   ├── schedule.py    # β→α→ᾱ 스케줄, forward q(xₜ|x₀)
│   ├── model.py        # 노이즈 예측 네트워크 (MLP)
│   ├── diffusion.py    # 학습 objective(Alg 1) + 샘플링(Alg 2)
│   └── utils.py         # 시간 임베딩, 시각화 헬퍼
├── data/
│   └── toy.py           # 2D toy 분포 (two moons, swiss roll, 8-gaussians)
├── scripts/
│   ├── train_toy.py
│   └── sample_toy.py
├── notebooks/
│   └── 01_forward_check.ipynb
└── assets/               # 결과 이미지 / gif
```

## Usage

```bash
pip install -r requirements.txt

# train on a toy 2D distribution
python scripts/train_toy.py

# sample from a trained checkpoint
python scripts/sample_toy.py
```

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic
  Models*. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
