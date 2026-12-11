"""Sample from a checkpoint: an image grid and one denoising sequence.

    python inference.py --ckpt runs/cifar10/latest.pt                  # DDIM, 100 steps
    python inference.py --ckpt runs/cifar10/latest.pt --sampler ddpm   # all 1000 steps
"""
import argparse
import os

import torch

from src.diffusion import Diffusion
from src.utils import load_ema_model, save_grid, setup_distributed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', default='report')
    p.add_argument('--num', type=int, default=64)
    p.add_argument('--sampler', default='ddim', choices=['ddim', 'ddpm'])
    p.add_argument('--steps', type=int, default=100, help='DDIM steps')
    p.add_argument('--eta', type=float, default=0.0)
    p.add_argument('--spacing', default='uniform', choices=['uniform', 'quad'])
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    _, _, device = setup_distributed()
    model, cfg, step = load_ema_model(args.ckpt, device)
    os.makedirs(args.out, exist_ok=True)
    print(f'[*] {cfg.name} at step {step} on {device}')

    images, frames = Diffusion(cfg, device).sample(
        model, (args.num, cfg.channels, cfg.image_size, cfg.image_size),
        sampler=args.sampler, steps=args.steps, eta=args.eta, spacing=args.spacing,
        generator=torch.Generator().manual_seed(args.seed), keep=10)

    tag = f'{cfg.name}_{step}_{args.sampler}'
    save_grid(images, os.path.join(args.out, f'grid_{tag}.png'))
    rows = min(8, args.num)
    sequence = torch.stack(frames, dim=1)[:rows].flatten(0, 1)   # one row per sample
    save_grid(sequence, os.path.join(args.out, f'sequence_{tag}.png'), nrow=len(frames))
    print(f'[*] saved grid_{tag}.png and sequence_{tag}.png to {args.out}')


if __name__ == '__main__':
    main()
