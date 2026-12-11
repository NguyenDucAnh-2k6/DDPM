"""Noise schedule, training loss and the DDPM / DDIM samplers."""
import math

import torch
import torch.nn.functional as F


def make_betas(cfg):
    if cfg.schedule == 'linear':
        return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timesteps, dtype=torch.float64)
    if cfg.schedule == 'cosine':  # Nichol & Dhariwal 2021
        s = 0.008
        t = torch.linspace(0, 1, cfg.timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        return (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0, 0.999)
    raise ValueError(f"Unknown schedule '{cfg.schedule}'")


class Diffusion:
    def __init__(self, cfg, device):
        betas = make_betas(cfg)
        alpha_bar = torch.cumprod(1 - betas, dim=0)
        self.timesteps = cfg.timesteps
        self.device = device
        self.betas = betas.float().to(device)
        self.alphas = (1 - betas).float().to(device)
        self.alpha_bar = alpha_bar.float().to(device)

    def q_sample(self, x0, t, noise):
        a_bar = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    def loss(self, model, x0):
        """L_simple from the paper."""
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    def _predict(self, model, x, t, a_bar):
        """Predicted x0 (clipped to the image range) and the noise consistent with it."""
        t_batch = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        with torch.autocast(x.device.type, enabled=x.device.type == 'cuda'):
            eps = model(x, t_batch)
        eps = eps.float()
        x0 = ((x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()).clamp(-1, 1)
        eps = (x - a_bar.sqrt() * x0) / (1 - a_bar).sqrt()
        return x0, eps

    def _timestep_sequence(self, steps, spacing):
        last = self.timesteps - 1
        u = torch.linspace(0, 1, steps, dtype=torch.float64)
        if spacing == 'quad':
            u = u ** 2
        return sorted(set((u * last).round().long().tolist()), reverse=True)

    @torch.no_grad()
    def sample(self, model, shape, sampler='ddim', steps=100, eta=0.0, spacing='uniform',
               generator=None, keep=0):
        """Generate images in [-1, 1].

        sampler='ddpm' runs all timesteps (ancestral sampling); 'ddim' runs `steps` of them.
        keep>0 also returns that many intermediate images along the way.
        """
        def noise():
            return torch.randn(shape, generator=generator).to(self.device)

        x = noise()
        if sampler == 'ddpm':
            seq = list(range(self.timesteps - 1, -1, -1))
        elif sampler == 'ddim':
            seq = self._timestep_sequence(steps, spacing)
        else:
            raise ValueError(f"Unknown sampler '{sampler}'")

        keep_at = set(torch.linspace(0, len(seq) - 1, keep).round().long().tolist()) if keep else set()
        frames = []
        one = torch.ones((), device=self.device)
        for i, t in enumerate(seq):
            a_bar = self.alpha_bar[t]
            a_bar_prev = self.alpha_bar[seq[i + 1]] if i + 1 < len(seq) else one
            x0, eps = self._predict(model, x, t, a_bar)

            if sampler == 'ddpm':
                beta, alpha = self.betas[t], self.alphas[t]
                x = (a_bar_prev.sqrt() * beta / (1 - a_bar)) * x0 \
                    + (alpha.sqrt() * (1 - a_bar_prev) / (1 - a_bar)) * x
                if t > 0:
                    x = x + beta.sqrt() * noise()
            else:
                sigma = eta * ((1 - a_bar_prev) / (1 - a_bar) * (1 - a_bar / a_bar_prev)).sqrt()
                x = a_bar_prev.sqrt() * x0 + (1 - a_bar_prev - sigma ** 2).clamp(min=0).sqrt() * eps
                if eta > 0 and i + 1 < len(seq):
                    x = x + sigma * noise()

            if i in keep_at:
                frames.append(x.clone())
        return (x, frames) if keep else x
