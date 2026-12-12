"""FID-vs-step figure for several runs on one plot.

    python tools/compare_runs.py reports/cifar10_compare.png reports/cifar10:linear reports/cifar10_cosine:cosine
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out, runs = sys.argv[1], sys.argv[2:]
fig, ax = plt.subplots(figsize=(6.5, 4))
for i, spec in enumerate(runs):
    folder, label = spec.split(':')
    curve, final = {}, None
    for p in glob.glob(os.path.join(folder, 'report', 'curve', 'metrics_*.json')):
        d = json.load(open(p)); curve[d['step']] = d['frechet_inception_distance']
    for p in glob.glob(os.path.join(folder, 'report', 'final', 'metrics_*.json')):
        d = json.load(open(p)); final = (d['step'], d['frechet_inception_distance'])
    steps = sorted(curve)
    ax.plot([s / 1000 for s in steps], [curve[s] for s in steps], 'o-', color=f'C{i}', label=f'{label} (10k samples)')
    if final:
        ax.plot(final[0] / 1000, final[1], '*', ms=14, color=f'C{i}', label=f'{label} (50k samples)')
ax.set_xlabel('step (thousands)'); ax.set_ylabel('FID (lower is better)'); ax.grid(alpha=.3); ax.legend()
ax.set_title('CIFAR-10: linear vs cosine noise schedule')
fig.savefig(out, dpi=130, bbox_inches='tight')
print('wrote', out)
