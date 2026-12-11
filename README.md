# DDPM from Scratch (PyTorch)

A scaled-down reproduction of **Denoising Diffusion Probabilistic Models** (Ho et al., 2020) for
MNIST, CIFAR-10, CelebA (64×64) and LSUN bedroom (64×64), sized for Kaggle's 2× T4.

## What follows the paper

U-Net layout (residual blocks, GroupNorm, self-attention at 16×16, time-embedding MLP), linear
noise schedule, L_simple loss, EMA, gradient clipping, LR warmup, ancestral sampling with the
predicted image clipped to [-1, 1].

## What differs

- Smaller model: 96 base channels (20M parameters) instead of 128 (36M), and 4 attention heads.
- Far fewer training steps.
- 64×64 instead of 256×256 for faces and bedrooms.
- DDIM (Song et al., 2021) for fast sampling, and an optional cosine schedule.

## Structure

```
src/config.py     one preset per training run
src/network.py    U-Net            src/modules.py    its blocks
src/diffusion.py  schedule, loss, DDPM and DDIM samplers
src/data.py       dataset -> cached uint8 array
src/utils.py      distributed setup, EMA, checkpoints
prepare_data.py   build the data cache
train.py          resumable, time-limited, multi-GPU (DDP) training
inference.py      image grid and denoising sequence
evaluate.py       FID / Inception Score
notebook/kaggle_train.ipynb   Kaggle runner
```

## Usage

```bash
pip install -r requirements.txt

python prepare_data.py --run cifar10
torchrun --standalone --nproc_per_node=2 train.py --run cifar10 --max-hours 11
python inference.py --ckpt runs/cifar10/latest.pt
torchrun --standalone --nproc_per_node=2 evaluate.py --ckpt runs/cifar10/latest.pt
```

On one GPU or a Mac, use `python train.py ...`. The team training plan is in
[TRAINING.md](TRAINING.md).

Checkpoints from the earlier version of this repo do not load into the new model.
`notebook/DDPM.ipynb` is the original MNIST exploration and does not use `src/`.
