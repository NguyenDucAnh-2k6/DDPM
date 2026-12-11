"""Train one run.

    torchrun --standalone --nproc_per_node=2 train.py --run cifar10 --max-hours 11

Stops at total_steps or after --max-hours, whichever comes first, and can be resumed.
"""
import argparse
import copy
import csv
import glob
import os
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.config import PRESETS, get_config
from src.data import ArrayData
from src.diffusion import Diffusion
from src.network import UNet
from src.utils import (cleanup_distributed, find_checkpoint, save_atomic, save_grid,
                       setup_distributed, update_ema)

# fields that may differ between a checkpoint and the session that resumes it
RESUMABLE_CHANGES = {'total_steps'}


def copy_history(src_dir, run_dir):
    """Carry logs, sample grids and EMA snapshots over from the previous session's output."""
    if src_dir == os.path.abspath(run_dir):
        return
    for pattern in ('log.csv', 'ema_*.pt', os.path.join('samples', '*.png')):
        for path in glob.glob(os.path.join(src_dir, pattern)):
            target = os.path.join(run_dir, os.path.relpath(path, src_dir))
            if not os.path.exists(target):
                shutil.copyfile(path, target)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, choices=list(PRESETS))
    p.add_argument('--out', default='runs', help='output folder')
    p.add_argument('--cache-dir')
    p.add_argument('--resume', default='auto', help="'auto', 'none' or a path to latest.pt")
    p.add_argument('--require-resume', action='store_true', help='fail if no checkpoint is found')
    p.add_argument('--max-hours', type=float, default=11.0)
    p.add_argument('--total-steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--base-ch', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--compile', action='store_true', help='torch.compile (faster after warm-up)')
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--sample-every', type=int, default=5000)
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--milestone-every', type=int, default=25000, help='keep an EMA-only snapshot')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config(args.run, total_steps=args.total_steps, batch_size=args.batch_size,
                     base_ch=args.base_ch, lr=args.lr)
    rank, world, device = setup_distributed()
    main_proc = rank == 0
    run_dir = os.path.join(args.out, cfg.name)
    if main_proc:
        os.makedirs(os.path.join(run_dir, 'samples'), exist_ok=True)

    def log(msg):
        if main_proc:
            print(msg, flush=True)

    # ---- model, optimiser, resume ----
    torch.manual_seed(cfg.seed)                       # same initial weights on every rank
    model = UNet(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=device.type == 'cuda')
    # Ampere and newer train in BF16; T4 uses FP16, which needs a gradient scaler
    bf16 = device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    # (on a Mac autocast is off; the dtype below is then unused)
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not bf16)

    start_step = 0
    resume = None
    if args.resume == 'auto':
        resume = find_checkpoint(cfg.name, args.out)
    elif args.resume != 'none':
        resume = args.resume
    if resume:
        ckpt = torch.load(resume, map_location='cpu')
        current = cfg.to_dict()
        changed = {k: (v, current.get(k)) for k, v in ckpt['config'].items()
                   if k not in RESUMABLE_CHANGES and current.get(k) != v}
        if changed:
            raise ValueError(f'checkpoint config differs from this run (old, new): {changed}')
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        for group in ckpt['optimizer']['param_groups']:
            group['fused'] = device.type == 'cuda'    # allows moving between Kaggle and a Mac
        optimizer.load_state_dict(ckpt['optimizer'])
        if ckpt['scaler'] and scaler.is_enabled():
            scaler.load_state_dict(ckpt['scaler'])
        start_step = ckpt['step']
        log(f'[*] resumed {resume} at step {start_step}')
        if main_proc:
            copy_history(os.path.dirname(os.path.abspath(resume)), run_dir)
        del ckpt
    elif args.require_resume:
        raise FileNotFoundError(f"no checkpoint for '{cfg.name}'. Attach the previous notebook's output.")
    else:
        log('[*] starting from scratch')

    net = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else model
    if args.compile:
        net = torch.compile(net)                       # shares parameters with `model`
    diffusion = Diffusion(cfg, device)
    assert cfg.batch_size % world == 0, 'batch_size must be divisible by the number of GPUs'
    # seeds depend on rank and start step, so GPUs and sessions never repeat each other's batches
    seed = cfg.seed + 1000 * start_step + rank
    torch.manual_seed(seed)
    data = ArrayData(cfg, cfg.batch_size // world, device, seed, args.cache_dir)
    n_params = sum(p.numel() for p in model.parameters())
    log(f'[*] {cfg.name}: {n_params / 1e6:.1f}M params | {len(data)} images | '
        f'{world} x {device.type} | batch {cfg.batch_size} | target {cfg.total_steps} steps')

    def save(step, milestone=False):
        if not main_proc:
            return
        save_atomic({'step': step, 'config': cfg.to_dict(), 'model': model.state_dict(),
                     'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scaler': scaler.state_dict()}, os.path.join(run_dir, 'latest.pt'))
        if milestone:
            save_atomic({'step': step, 'config': cfg.to_dict(), 'ema': ema.state_dict()},
                        os.path.join(run_dir, f'ema_{step:07d}.pt'))

    def sample(step):
        if not main_proc:
            return
        generator = torch.Generator().manual_seed(0)  # same noise each time: comparable grids
        shape = (64, cfg.channels, cfg.image_size, cfg.image_size)
        images = diffusion.sample(ema, shape, steps=50, generator=generator)
        save_grid(images, os.path.join(run_dir, 'samples', f'step_{step:07d}.png'))

    log_path = os.path.join(run_dir, 'log.csv')
    if main_proc and not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['step', 'loss', 'steps_per_sec'])

    # ---- loop ----
    start = last_log = last_save = time.time()
    last_log_step = step = start_step
    loss_sum = torch.zeros((), device=device)
    stop = torch.zeros((), device=device)
    model.train()

    while step < cfg.total_steps:
        lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)
        for group in optimizer.param_groups:
            group['lr'] = lr

        x = data.next()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
            loss = diffusion.loss(net, x)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        update_ema(ema, model, min(cfg.ema_decay, (1 + step) / (10 + step)))
        loss_sum += loss.detach()

        if step % args.log_every == 0 or step == cfg.total_steps:
            now = time.time()
            n = step - last_log_step
            speed = n / (now - last_log)
            mean_loss = (loss_sum / n).item()
            hours = (now - start) / 3600
            reach = min(cfg.total_steps, step + int((args.max_hours - hours) * 3600 * speed))
            log(f'step {step} | loss {mean_loss:.4f} | {speed:.2f} it/s ({speed * cfg.batch_size:.0f} img/s)'
                f' | {hours:.2f}h | this session should reach ~step {reach}')
            if main_proc:
                with open(log_path, 'a', newline='') as f:
                    csv.writer(f).writerow([step, f'{mean_loss:.6f}', f'{speed:.3f}'])
            if not torch.isfinite(torch.tensor(mean_loss)):
                raise RuntimeError(f'loss is {mean_loss} at step {step}; not overwriting the checkpoint')
            loss_sum.zero_()
            last_log, last_log_step = now, step

        if step % args.milestone_every == 0:
            save(step, milestone=True)
            last_save = time.time()
        elif time.time() - last_save > args.save_minutes * 60:
            save(step)
            last_save = time.time()

        if step % args.sample_every == 0:
            sample(step)

        if step % 20 == 0:                            # all GPUs must agree on when to stop
            stop.fill_(float(main_proc and (time.time() - start) / 3600 >= args.max_hours))
            if world > 1:
                dist.broadcast(stop, 0)
            if stop.item():
                log(f'[*] time limit reached at step {step}')
                break

    save(step, milestone=True)
    sample(step)
    log(f'[*] done at step {step}/{cfg.total_steps}. Output in {run_dir}')
    cleanup_distributed()


if __name__ == '__main__':
    main()
