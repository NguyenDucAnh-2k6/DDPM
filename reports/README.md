# Results

All numbers come from the code in this repository. Checkpoints are **not** in git (about 140 MB each, over
GitHub's limit); see "Checkpoints" below.

## CIFAR-10, linear schedule (paper setting) — `reports/cifar10/`

| | |
|---|---|
| Model | paper-size U-Net, 35.7M parameters (base 128, mults 1-2-2-2, attention at 16×16, dropout 0.1) |
| Training | 100,000 steps, batch 256 (25.6M images, about a quarter of the paper's 102M), lr 2.83e-4, EMA 0.9999, BF16, 1× L40S on Modal |
| Interruption | paused once at step 61,646 and resumed from the checkpoint; about 8 minutes of progress were redone |
| Final loss | 0.0285 |

FID against the 50k training images (Inception from `torch-fidelity`, EMA weights):

| Step | Samples | Sampler | FID | Inception Score |
|---|---|---|---|---|
| 25k | 10k | DDIM 100 | 15.06 | 7.73 |
| 50k | 10k | DDIM 100 | 11.34 | 8.10 |
| 75k | 10k | DDIM 100 | 10.47 | 8.25 |
| 100k | 10k | DDIM 100 | 10.24 | 8.37 |
| **100k** | **50k** | **DDIM 100** | **8.35** | **8.42** |

Earlier, cheaper measurements (10k samples, DDIM 50): 15.60 at 25k, 12.46 at 50k.

Reading the table:
- FID depends on the number of samples (10k gives a higher value than 50k). Compare only rows with the same sample count.
- From 75k to 100k, FID improved only 2%, so the curve is flattening. This is why the run was stopped at 100k.
- The paper reports FID 3.17 with 800k steps, 1000-step sampling and the TensorFlow Inception network. **These numbers are not directly comparable.**

Files: `log.csv`, `loss.png`, `fid_curve.png`, `samples/step_*.png` (64 images from fixed noise every 5k steps),
`report/grid_*_{ddim,ddpm}.png` (final samples, DDIM 100 steps and the full 1000-step DDPM sampler),
`report/sequence_*.png` (denoising sequence), `report/{final,curve,early}/metrics_*.json`.

## Fashion-MNIST — `reports/fashion_mnist/`

40,000 steps, batch 128, 9M-parameter U-Net (base 64), lr 2e-4, EMA 0.9999, 1× L4 on Modal (about 70 minutes of training).

| Step | Samples | Sampler | FID |
|---|---|---|---|
| 25k | 10k | DDIM 100 | 3.45 |
| 40k | 10k | DDIM 100 | **3.05** |

Samples are clean garments (shirts, trousers, shoes, bags) on black backgrounds; see `report/grid_*`.
As for MNIST, the Inception network was trained on photographs, so use these FID values only to compare Fashion-MNIST runs with each other.
FID was computed against the 50k training images.

## MNIST — `reports/mnist/`

30,000 steps, batch 128, 9M-parameter U-Net, 2× T4 on Kaggle (1.4 h). FID-10k 2.31 (DDIM 100).
The Inception network was trained on photographs, so this value is only useful for comparing MNIST runs with each other.

## Checkpoints

| Run | Where |
|---|---|
| CIFAR-10 linear, step 100k | Modal volume `ddpm-runs`, folder `cifar10/` (`latest.pt`, `ema_0100000.pt`, snapshots every 25k) |
| local copies | `checkpoints/` (git-ignored), and Google Drive if uploaded (see TRAINING.md) |

Sample from a checkpoint (the EMA weights are inside):

```bash
python inference.py --ckpt checkpoints/cifar10_linear_100k/ema_0100000.pt --sampler ddim --steps 100
```

Figures for every run can be regenerated with `python tools/make_figures.py reports/<run> --title "..."`.
