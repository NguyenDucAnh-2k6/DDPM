"""Run presets. One preset = one training job. Override fields from the command line."""
from dataclasses import dataclass, asdict, replace


@dataclass(frozen=True)
class Config:
    name: str                      # run name: checkpoints go to <out>/<name>/
    dataset: str                   # 'mnist' | 'cifar10' | 'celeba' | 'bedroom'
    image_size: int
    channels: int = 3

    # U-Net
    base_ch: int = 96              # paper (CIFAR-10): 128
    ch_mults: tuple = (1, 2, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: tuple = (16,)
    num_heads: int = 4
    dropout: float = 0.0

    # diffusion
    timesteps: int = 1000
    schedule: str = 'linear'       # 'linear' (paper) | 'cosine'
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # training
    batch_size: int = 128          # total over all GPUs
    total_steps: int = 300_000
    lr: float = 2e-4
    warmup_steps: int = 5000
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    hflip: bool = True
    max_images: int = 0            # 0 = use every image
    seed: int = 42

    def to_dict(self):
        return asdict(self)


PRESETS = {
    'mnist': Config(name='mnist', dataset='mnist', image_size=32, channels=1,
                    base_ch=64, hflip=False, total_steps=30_000, warmup_steps=1000),
    'fashion_mnist': Config(name='fashion_mnist', dataset='fashionmnist', image_size=32, channels=1,
                            base_ch=64, hflip=False, total_steps=40_000, warmup_steps=1000),
    'cifar10': Config(name='cifar10', dataset='cifar10', image_size=32, dropout=0.1),
    'cifar10_cosine': Config(name='cifar10_cosine', dataset='cifar10', image_size=32, dropout=0.1,
                             schedule='cosine'),
    'celeba64': Config(name='celeba64', dataset='celeba', image_size=64,
                       batch_size=64, total_steps=200_000),
    'bedroom64': Config(name='bedroom64', dataset='bedroom', image_size=64,
                        batch_size=64, total_steps=200_000, max_images=200_000),
}


def get_config(run, **overrides):
    if run not in PRESETS:
        raise ValueError(f"Unknown run '{run}'. Choose from {list(PRESETS)}")
    return replace(PRESETS[run], **{k: v for k, v in overrides.items() if v is not None})


def config_from_dict(d):
    d = dict(d)
    for key in ('ch_mults', 'attn_resolutions'):
        d[key] = tuple(d[key])
    return Config(**d)
