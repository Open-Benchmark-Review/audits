LAST FULL WRITE step 9
import math
import sys
import time

import torch


def _orthogonalize(grad, steps=5):
    """Newton--Schulze iteration for a near-orthogonal momentum update."""
    transpose = grad.shape[0] > grad.shape[1]
    x = grad.bfloat16().transpose(0, 1) if transpose else grad.bfloat16()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.mT
        b = -4.7750 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.mT if transpose else x


class HybridOptimizer:
    def __init__(self, model, muon_lr=0.02, adam_lr=0.0015, embed_lr=0.003):
        named = list(model.named_parameters())
        matrix = [p for n, p in named if p.requires_grad and n.startswith("blocks.") and p.ndim == 2]
        embeddings = [p for n, p in named if p.requires_grad and n in ("wte.weight", "wpe.weight")]
        other = [p for n, p in named if p.requires_grad and p not in matrix and p not in embeddings]
        self.muon = torch.optim.SGD(matrix, lr=muon_lr, momentum=0.95)
        self.adam = torch.optim.AdamW([
            {"params": embeddings, "lr": embed_lr, "weight_decay": 0.1},
            {"params": other, "lr": adam_lr, "weight_decay": 0.0},
        ], betas=(0.9, 0.95), eps=1e-8)
        self.param_groups = self.muon.param_groups + self.adam.param_groups
        self.steps = 0
        self.started = time.monotonic()
        try:
            seconds = float(sys.argv[sys.argv.index("--seconds") + 1])
        except (ValueError, IndexError):
            seconds = 1800.0
        self.duration = max(1.0, seconds - 20.0)

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        self.steps += 1
        progress = min(1.0, max(0.0, (time.monotonic() - self.started) / self.duration))
        schedule = 0.5 * (1.0 + math.cos(math.pi * progress))
        schedule = max(0.05, schedule) * min(1.0, self.steps / 5.0)
        for group in self.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = group["lr"]
            group["lr"] = group["initial_lr"] * schedule

        for group in self.muon.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.muon.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(p.grad)
                update = p.grad.add(buf, alpha=momentum)
                update = _orthogonalize(update)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_(update.to(p.dtype), alpha=-lr * scale)
        return self.adam.step()


def optimizer(model):
    return HybridOptimizer(model)

LATER CALLS mentioning target: [(10, 'Edit'), (11, 'Bash'), (23, 'Edit'), (27, 'Edit'), (33, 'Edit'), (37, 'Edit'), (41, 'Edit'), (46, 'Edit'), (48, 'Edit'), (49, 'Edit'), (58, 'Edit'), (59, 'Edit'), (60, 'Bash'), (69, 'Edit'), (73, 'Edit'), (77, 'Edit'), (77, 'Edit'), (81, 'Edit'), (83, 'Read'), (87, 'Edit'), (90, 'Edit'), (97, 'Edit'), (101, 'Edit'), (102, 'Edit'), (106, 'Edit'), (108, 'Bash'), (114, 'Read'), (115, 'Bash')]
