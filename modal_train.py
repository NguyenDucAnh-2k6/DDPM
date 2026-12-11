"""Train and evaluate on Modal GPUs. Resumes by itself if the container is restarted.

    modal run --detach modal_train.py                        # CIFAR-10, paper-size model, 2x H100, 8 h
    DDPM_GPU=L40S modal run --detach modal_train.py          # one cheaper GPU
    modal run --detach modal_train.py --run cifar10_cosine   # a second run, can go in parallel
    modal app logs ddpm                                      # progress and GPU utilisation
    modal volume get ddpm-runs cifar10 results/              # download the results

Each GPU gets its own shard of every batch (DistributedDataParallel).
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time

import modal

GPU = os.environ.get('DDPM_GPU', 'H100:2')   # 'type:count'
CODE = '/root/ddpm'

app = modal.App('ddpm')
volume = modal.Volume.from_name('ddpm-runs', create_if_missing=True)

image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch', 'torchvision', 'numpy', 'pillow', 'torch-fidelity')
# add the code file by file, so nothing else in the project folder (such as .env) is uploaded
image = image.add_local_dir('src', f'{CODE}/src', ignore=['**/__pycache__'])
for name in ('prepare_data.py', 'train.py', 'inference.py', 'evaluate.py'):
    image = image.add_local_file(name, f'{CODE}/{name}')


def pipeline(run, hours, base_ch, total_steps, batch_size, fid_num, curve_num, num_real,
             out, cache, code, commit=lambda: None, gpus=1, lr=0.0, compile=False):
    """Prepare data -> train -> sample grids -> FID. Every stage can be repeated safely."""
    run_dir = os.path.join(out, run)
    os.makedirs(run_dir, exist_ok=True)

    def sh(script, *args, parallel=False):
        launch = [sys.executable]
        if parallel and gpus > 1:
            launch += ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}']
        cmd = [*launch, script, *map(str, args)]
        print('$', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=code, check=True)

    # the training budget counts from the FIRST start, even across restarts
    start_file = os.path.join(run_dir, 'started.json')
    if not os.path.exists(start_file):
        with open(start_file, 'w') as f:
            json.dump({'time': time.time()}, f)
    with open(start_file) as f:
        remaining = hours - (time.time() - json.load(f)['time']) / 3600

    sh('prepare_data.py', '--run', run, '--cache-dir', cache)
    if remaining > 0.01 or not os.path.exists(os.path.join(run_dir, 'latest.pt')):
        extra = []
        for flag, value in (('--base-ch', base_ch), ('--total-steps', total_steps),
                            ('--batch-size', batch_size), ('--lr', lr)):
            if value:
                extra += [flag, value]
        if compile:
            extra.append('--compile')
        sh('train.py', '--run', run, '--out', out, '--cache-dir', cache,
           '--max-hours', max(remaining, 0.01), *extra, parallel=True)
        commit()

    latest = os.path.join(run_dir, 'latest.pt')
    report = os.path.join(run_dir, 'report')
    for sampler in ('ddim', 'ddpm'):
        sh('inference.py', '--ckpt', latest, '--out', report, '--sampler', sampler)
    commit()

    def evaluate(ckpt, num, folder):
        sh('evaluate.py', '--ckpt', ckpt, '--num', num, '--num-real', num_real,
           '--cache-dir', cache, '--out', folder, parallel=True)
        commit()

    if not glob.glob(os.path.join(report, 'final', 'metrics_*.json')):
        evaluate(latest, fid_num, os.path.join(report, 'final'))

    # FID against training step: up to 5 evenly spaced snapshots, always including the last
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'ema_*.pt')))
    picks = {round(i * (len(snapshots) - 1) / 4) for i in range(5)} if snapshots else set()
    for i in sorted(picks):
        step = int(os.path.basename(snapshots[i])[4:-3])
        if not os.path.exists(os.path.join(report, 'curve', f'metrics_{run}_{step}.json')):
            evaluate(snapshots[i], curve_num, os.path.join(report, 'curve'))


def log_gpus(stop, every=300):
    """Print utilisation, so the log shows whether the GPUs are kept busy."""
    query = 'index,utilization.gpu,memory.used,memory.total,power.draw'
    while not stop.wait(every):
        subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader'])


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32768, volumes={'/runs': volume},
              timeout=int(11.5 * 3600), retries=modal.Retries(max_retries=3, initial_delay=30.0))
def train_remote(run, hours, base_ch, total_steps, batch_per_gpu, fid_num, curve_num):
    import torch
    gpus = torch.cuda.device_count()
    batch_size = batch_per_gpu * gpus
    lr = 2e-4 * (batch_size / 128) ** 0.5       # paper: 2e-4 at batch 128
    print(f'{gpus} GPU(s), batch {batch_size}, lr {lr:.2e}', flush=True)
    stop = threading.Event()

    def commit_periodically():
        while not stop.wait(600):
            volume.commit()

    threading.Thread(target=commit_periodically, daemon=True).start()
    threading.Thread(target=log_gpus, args=(stop,), daemon=True).start()
    try:
        pipeline(run, hours, base_ch, total_steps, batch_size, fid_num, curve_num, 50000,
                 out='/runs', cache='/tmp/cache', code=CODE, commit=volume.commit,
                 gpus=gpus, lr=lr, compile=True)
    finally:
        stop.set()
        volume.commit()


@app.local_entrypoint()
def main(run: str = 'cifar10', hours: float = 8.0, base_ch: int = 128,
         total_steps: int = 800_000, batch_per_gpu: int = 256,
         fid_num: int = 50000, curve_num: int = 10000):
    call = train_remote.spawn(run, hours, base_ch, total_steps, batch_per_gpu, fid_num, curve_num)
    print(f'started {run} on {GPU}: {call.object_id}')
    print('follow with: modal app logs ddpm')
