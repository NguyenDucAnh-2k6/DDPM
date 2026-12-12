"""Loss curve and FID-vs-step figure for a results folder such as reports/cifar10.

    python tools/make_figures.py reports/fashion_mnist --title "Fashion-MNIST"
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_metrics(folder):
    out = {}
    for path in glob.glob(os.path.join(folder, 'metrics_*.json')):
        with open(path) as f:
            d = json.load(f)
        out[d['step']] = d['frechet_inception_distance']
    return dict(sorted(out.items()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--title', default='')
    args = p.parse_args()

    with open(os.path.join(args.folder, 'log.csv')) as f:
        rows = list(csv.DictReader(f))
    last = {int(r['step']): float(r['loss']) for r in rows}   # resumed runs repeat some steps: keep the last
    steps = sorted(last)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot([s / 1000 for s in steps], [last[s] for s in steps])
    ax.set_xlabel('step (thousands)'); ax.set_ylabel('training loss (MSE)')
    ax.set_title(args.title); ax.grid(alpha=.3)
    fig.savefig(os.path.join(args.folder, 'loss.png'), dpi=130, bbox_inches='tight')

    report = os.path.join(args.folder, 'report')
    series = {'curve': ('10k samples, DDIM 100', 'o-'), 'mid': ('10k samples, DDIM 100 (mid-run)', 'o-'),
              'early': ('10k samples, DDIM 50', 's--')}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, (label, style) in series.items():
        data = read_metrics(os.path.join(report, name))
        if data:
            ax.plot([s / 1000 for s in data], list(data.values()), style, label=label, alpha=.85)
    final = read_metrics(os.path.join(report, 'final'))
    for s, v in final.items():
        ax.plot(s / 1000, v, '*', ms=14, color='C3', label=f'final ({json.load(open(glob.glob(os.path.join(report, "final", "metrics_*.json"))[0]))["num_fake"] // 1000}k samples)')
    ax.set_xlabel('step (thousands)'); ax.set_ylabel('FID (lower is better)'); ax.grid(alpha=.3)
    ax.legend(); ax.set_title(f'{args.title}: FID against training step')
    fig.savefig(os.path.join(args.folder, 'fid_curve.png'), dpi=130, bbox_inches='tight')
    print('wrote loss.png and fid_curve.png in', args.folder)
