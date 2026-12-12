"""Datasets are converted once into a uint8 array (N, C, H, W) and memory-mapped.

This keeps JPEG decoding out of the training loop (Kaggle has few CPU cores for 2 GPUs).
"""
import glob
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.webp')
# folder-name fragments used to locate an attached Kaggle dataset under /kaggle/input
KAGGLE_HINTS = {'celeba': ('celeba',), 'bedroom': ('bedroom', 'lsun'),
                'cifar10': ('cifar',), 'mnist': ('mnist',), 'fashionmnist': ('fashion',)}


def default_cache_dir():
    if os.path.isdir('/kaggle'):
        return '/kaggle/temp/ddpm_cache'   # scratch space, not saved with the notebook output
    return os.path.join('data', 'cache')


def cache_path(cfg, cache_dir=None):
    suffix = f'_{cfg.max_images}' if cfg.max_images else ''
    return os.path.join(cache_dir or default_cache_dir(), f'{cfg.dataset}_{cfg.image_size}{suffix}.npy')


def _has_images(path, minimum):
    count = 0
    for _, _, names in os.walk(path):
        count += sum(n.lower().endswith(IMAGE_EXTS) for n in names)
        if count >= minimum:
            return True
    return False


def find_kaggle_source(dataset, root='/kaggle/input', max_depth=3):
    for depth in range(1, max_depth + 1):
        for path in sorted(glob.glob(os.path.join(root, *['*'] * depth))):
            if not os.path.isdir(path) or not any(h in os.path.basename(path).lower()
                                                  for h in KAGGLE_HINTS[dataset]):
                continue
            # an attached notebook output may share the name; it only holds a few sample PNGs
            if dataset in ('cifar10', 'mnist', 'fashionmnist') or _has_images(path, 1000):
                return path
    return None


def _list_images(source):
    files = []
    for dirpath, _, names in os.walk(source):
        files += [os.path.join(dirpath, n) for n in names if n.lower().endswith(IMAGE_EXTS)]
    return sorted(files)


def _load_image(job):
    path, dataset, size = job
    try:
        img = Image.open(path).convert('RGB')
        if dataset == 'celeba' and img.size == (178, 218):
            img = img.crop((25, 57, 153, 185))          # 128x128 around the face
        else:
            side = min(img.size)
            left, top = (img.width - side) // 2, (img.height - side) // 2
            img = img.crop((left, top, left + side, top + side))
        img = img.resize((size, size), Image.LANCZOS)
        return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)
    except OSError:
        return None                                      # unreadable file: skip it


def _build_from_folder(cfg, source, out, workers):
    files = _list_images(source)
    if not files:
        raise FileNotFoundError(f'No images found under {source}')
    if cfg.max_images and len(files) > cfg.max_images:
        keep = np.random.RandomState(cfg.seed).choice(len(files), cfg.max_images, replace=False)
        files = [files[i] for i in np.sort(keep)]
    print(f'[data] {len(files)} images from {source}', flush=True)

    tmp = out + '.tmp'
    shape = (len(files), 3, cfg.image_size, cfg.image_size)
    array = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=shape)
    n = 0
    jobs = ((f, cfg.dataset, cfg.image_size) for f in files)
    with Pool(workers) as pool:
        for i, img in enumerate(pool.imap(_load_image, jobs, chunksize=64)):
            if img is not None:
                array[n] = img
                n += 1
            if (i + 1) % 20000 == 0:
                print(f'[data] {i + 1}/{len(files)}', flush=True)
    array.flush()
    if n == len(files):
        os.replace(tmp, out)
    else:
        print(f'[data] skipped {len(files) - n} unreadable files')
        with open(out + '.part', 'wb') as f:
            np.save(f, array[:n])
        os.replace(out + '.part', out)
        os.remove(tmp)


def _build_from_torchvision(cfg, source, out):
    from torchvision import datasets
    cls = {'cifar10': datasets.CIFAR10, 'mnist': datasets.MNIST,
           'fashionmnist': datasets.FashionMNIST}[cfg.dataset]
    root = source or 'data'
    try:
        ds = cls(root=root, train=True, download=False)
    except RuntimeError:
        # not found locally (or `source` has another layout): download into data/
        ds = cls(root='data', train=True, download=True)
    if cfg.dataset == 'cifar10':
        array = np.asarray(ds.data, dtype=np.uint8).transpose(0, 3, 1, 2)
    else:
        # pad 28 -> 32 with black BEFORE normalisation, so the border matches the background
        array = np.pad(ds.data.numpy(), ((0, 0), (2, 2), (2, 2)))[:, None]
    with open(out + '.tmp', 'wb') as f:
        np.save(f, array)
    os.replace(out + '.tmp', out)


def prepare(cfg, source=None, cache_dir=None, workers=None):
    out = cache_path(cfg, cache_dir)
    if os.path.exists(out):
        print(f'[data] cache already exists: {out}')
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if source is None and os.path.isdir('/kaggle/input'):
        source = find_kaggle_source(cfg.dataset)
    if cfg.dataset in ('cifar10', 'mnist', 'fashionmnist'):
        _build_from_torchvision(cfg, source, out)
    else:
        if source is None:
            raise FileNotFoundError(f"Pass --source: no folder found for dataset '{cfg.dataset}'")
        _build_from_folder(cfg, source, out, workers or os.cpu_count())
    print(f'[data] wrote {out}')
    return out


class ArrayData:
    """Random batches (with replacement) from the cached array, returned on `device` in [-1, 1]."""

    def __init__(self, cfg, batch_size, device, seed, cache_dir=None):
        path = cache_path(cfg, cache_dir)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found. Run: python prepare_data.py --run {cfg.name}')
        self.array = np.load(path, mmap_mode='r')
        expected = (cfg.channels, cfg.image_size, cfg.image_size)
        assert self.array.shape[1:] == expected, f'cache shape {self.array.shape[1:]} != {expected}'
        self.batch_size, self.device, self.hflip = batch_size, device, cfg.hflip
        self.rng = np.random.default_rng(seed)
        # small datasets live in GPU memory, so no step waits for a CPU -> GPU copy
        self.on_device = None
        if device.type == 'cuda' and self.array.nbytes < 4e9:
            self.on_device = torch.from_numpy(np.array(self.array)).to(device)

    def __len__(self):
        return len(self.array)

    def next(self):
        idx = np.sort(self.rng.integers(0, len(self.array), self.batch_size))
        if self.on_device is not None:
            x = self.on_device[torch.from_numpy(idx).to(self.device)]
        else:
            x = torch.from_numpy(self.array[idx]).to(self.device, non_blocking=True)
        x = x.float() / 127.5 - 1
        if self.hflip:
            flip = torch.rand(x.shape[0], device=self.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x
