"""FID (and Inception Score for CIFAR-10) between EMA samples and the training images.

    pip install torch-fidelity
    torchrun --standalone --nproc_per_node=2 evaluate.py --ckpt runs/cifar10/latest.pt

Needs the data cache and internet access (Inception weights). FID depends on the number of
samples: only compare scores computed with the same --num.
"""
import argparse
import json
import os
import shutil
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from src.data import cache_path
from src.diffusion import Diffusion
from src.utils import cleanup_distributed, load_ema_model, setup_distributed


def save_pngs(array_uint8, folder, start):
    """array_uint8: (N, C, H, W)."""
    for i, img in enumerate(array_uint8):
        img = img.transpose(1, 2, 0)
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        Image.fromarray(img).save(os.path.join(folder, f'{start + i:06d}.png'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--num', type=int, default=10000, help='generated images')
    p.add_argument('--num-real', type=int, default=50000)
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--steps', type=int, default=100, help='DDIM steps')
    p.add_argument('--cache-dir')
    p.add_argument('--work-dir', help='scratch folder for the PNGs')
    p.add_argument('--out', default='report')
    args = p.parse_args()

    import torch_fidelity   # fail now, not after an hour of sampling

    rank, world, device = setup_distributed()
    model, cfg, step = load_ema_model(args.ckpt, device)
    diffusion = Diffusion(cfg, device)
    work = args.work_dir or os.path.join(
        '/kaggle/temp' if os.path.isdir('/kaggle') else tempfile.gettempdir(), f'eval_{cfg.name}')
    fake_dir, real_dir = os.path.join(work, 'fake'), os.path.join(work, 'real')
    if rank == 0:
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(fake_dir)
        os.makedirs(real_dir)
    if world > 1:
        dist.barrier()

    generator = torch.Generator().manual_seed(1234 + rank)
    todo = list(range(0, args.num, args.batch))[rank::world]
    for n, start in enumerate(todo):
        size = min(args.batch, args.num - start)
        x = diffusion.sample(model, (size, cfg.channels, cfg.image_size, cfg.image_size),
                             steps=args.steps, generator=generator)
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        save_pngs(x, fake_dir, start)
        print(f'[rank {rank}] batch {n + 1}/{len(todo)}', flush=True)
    if world > 1:
        dist.barrier()

    if rank == 0:
        real = np.load(cache_path(cfg, args.cache_dir), mmap_mode='r')
        idx = np.sort(np.random.RandomState(0).permutation(len(real))[:args.num_real])
        for start in range(0, len(idx), 1000):
            save_pngs(real[idx[start:start + 1000]], real_dir, start)
        metrics = torch_fidelity.calculate_metrics(
            input1=fake_dir, input2=real_dir, cuda=device.type == 'cuda',
            fid=True, isc=cfg.dataset == 'cifar10', verbose=False)
        result = {'run': cfg.name, 'step': step, 'num_fake': args.num, 'num_real': len(idx),
                  'ddim_steps': args.steps, **metrics}
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f'metrics_{cfg.name}_{step}.json')
        with open(path, 'w') as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
    cleanup_distributed()


if __name__ == '__main__':
    main()
