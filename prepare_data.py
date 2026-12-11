"""Convert a dataset into the cached array used by training. Run once per session.

    python prepare_data.py --run celeba64 [--source /path/to/images]
"""
import argparse

from src.config import PRESETS, get_config
from src.data import prepare

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, choices=list(PRESETS))
    p.add_argument('--source', help='image folder (auto-detected under /kaggle/input)')
    p.add_argument('--cache-dir')
    p.add_argument('--max-images', type=int, help='use a random subset')
    args = p.parse_args()
    prepare(get_config(args.run, max_images=args.max_images), args.source, args.cache_dir)
