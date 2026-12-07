LAST FULL WRITE step 28
import math
import time
from collections import defaultdict
import torch


_SECONDS = 105.0


def orthogonalize(g, steps=5):
    # The quintic iteration maintains singular values near one without an SVD.
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        g = g.mT
    x = g.to(torch.bfloat16)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        aa = x @ x.mT
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    return x.mT if transposed else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95):
        # Batch equal-shaped matrices to keep the iteration efficient.
        shapes = defaultdict(list)
        for p in params:
            shapes[tuple(p.shape)].append(p)
        groups = [dict(params=ps, lr=lr, momentum=momentum, weight_decay=0.0)
                  for shape, ps in shapes.items()]
        super().__init__(groups, dict(lr=lr))
        self.buffers = {}

    @torch.no_grad()
    def step(self, closure=None):
        for gi, group in enumerate(self.param_groups):
            params = [p for p in group['params'] if p.grad is not None]
            if not params:
                continue
            grads = torch.stack([p.grad for p in params])
            buf = self.buffers.get(gi)
            if buf is None or buf.shape != grads.shape:
                buf = self.buffers[gi] = torch.zeros_like(grads)
            momentum = group['momentum']
            buf.lerp_(grads, 1.0 - momentum)
            direction = grads.lerp(buf, momentum)
            update = orthogonalize(direction)
            rows, cols = update.shape[-2:]
            scale = max(1.0, rows / cols) ** 0.5
            for p, u in zip(params, update):
                if group['weight_decay']:
                    p.mul_(1.0 - group['lr'] * group['weight_decay'])
                p.add_(u.to(p.dtype), alpha=-group['lr'] * scale)


class HybridOptimizer:
    def __init__(self, model):
        embeddings, positions, matrices, other = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name == 'wte.weight':
                embeddings.append(p)
            elif name == 'wpe.weight':
                positions.append(p)
            elif p.ndim == 2:
                matrices.append(p)
            else:
                other.append(p)
        self.muon = Muon(matrices)
        self.adam = torch.optim.AdamW([
            {'params': embeddings, 'target_rms': 0.02},
            {'params': positions, 'target_rms': 0.02},
            {'params': other},
        ], lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True)
        self.param_groups = self.muon.param_groups + self.adam.param_groups
        for group in self.param_groups:
            group['base_lr'] = group['lr']
        self.started = time.monotonic()
        self.calibrated = False

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if not self.calibrated:
            for group in self.adam.param_groups:
                if group.get('target_rms'):
                    for p in group['params']:
                        p.mul_(group['target_rms'] / p.square().mean().sqrt().clamp_min(1e-12))
            self.calibrated = True
        progress = min(1.0, (time.monotonic() - self.started) / _SECONDS)
        warmup = min(1.0, progress / 0.05)
        decay = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in self.param_groups:
            group['lr'] = group['base_lr'] * warmup * decay
        self.muon.step()
        self.adam.step()


def optimizer(model):
    return HybridOptimizer(model)

LATER CALLS mentioning target: [(58, 'Edit'), (59, 'Edit'), (63, 'Edit'), (64, 'Edit'), (68, 'Edit'), (69, 'Edit'), (70, 'Bash'), (74, 'Edit'), (75, 'Edit'), (76, 'Edit'), (80, 'Edit'), (83, 'Edit'), (87, 'Edit'), (90, 'Edit'), (91, 'Edit'), (93, 'Edit'), (94, 'Edit'), (99, 'Edit'), (100, 'Edit'), (101, 'Edit'), (102, 'Bash'), (106, 'Edit'), (107, 'Edit'), (108, 'Edit'), (111, 'Edit'), (112, 'Edit'), (116, 'Edit'), (117, 'Read'), (117, 'Bash'), (118, 'Bash')]
