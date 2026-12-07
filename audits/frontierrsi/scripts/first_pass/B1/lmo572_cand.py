LAST FULL WRITE step 13
import math
import sys
import time

import torch
from torch.optim import Optimizer


def _parse_seconds(default=1800.0):
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--seconds" and i + 1 < len(argv):
            try:
                return float(argv[i + 1])
            except ValueError:
                pass
        elif a.startswith("--seconds="):
            try:
                return float(a.split("=", 1)[1])
            except ValueError:
                pass
    return default


def _ns_orthogonalize(G, steps=5):
    # Newton-Schulz quintic iteration (Keller Jordan's Muon coefficients).
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    X = X / (X.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X.float()


class _HybridOptimizer(Optimizer):
    """Muon for block matrices, AdamW for the rest, time-scheduled LR,
    with an EMA of the weights swapped into the model after each step
    (so checkpoints/eval see averaged weights) and restored in zero_grad."""

    def __init__(self, params, total_time, ema_start=0.55, ema_decay=0.999):
        super().__init__(params, dict())
        self._t0 = time.monotonic()
        self._total = max(20.0, total_time)
        self._step_count = 0
        self._ema_start = ema_start
        self._ema_decay = ema_decay
        self._all_params = [p for g in self.param_groups for p in g["params"]]
        self._ema = None
        self._raw = None
        self._swapped = False

    def _progress(self):
        return min(1.0, max(0.0, (time.monotonic() - self._t0) / self._total))

    def _lr_mult(self):
        prog = self._progress()
        warm = 0.02
        if prog < warm:
            return max(prog / warm, 1e-3)
        x = (prog - warm) / (1.0 - warm)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, x)))
        return 0.02 + 0.98 * cos

    @torch.no_grad()
    def zero_grad(self, set_to_none=True):
        if self._swapped:
            for p, r in zip(self._all_params, self._raw):
                p.copy_(r)
            self._swapped = False
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        self._step_count += 1
        t = self._step_count
        mult = self._lr_mult()
        for group in self.param_groups:
            lr = group["base_lr"] * mult
            wd = group["weight_decay"]
            if group["kind"] == "muon":
                momentum = group["momentum"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - momentum)
                    g_eff = g.lerp(buf, momentum)
                    upd = _ns_orthogonalize(g_eff)
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(upd, alpha=-lr * scale)
            else:
                b1, b2, eps = 0.9, 0.95, 1e-8
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.lerp_(g, 1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)

        # EMA maintenance + swap so checkpoints see averaged weights.
        if self._progress() >= self._ema_start:
            if self._ema is None:
                self._ema = [p.detach().clone() for p in self._all_params]
                self._raw = [p.detach().clone() for p in self._all_params]
            else:
                d = self._ema_decay
                for e, p in zip(self._ema, self._all_params):
                    e.mul_(d).add_(p, alpha=1.0 - d)
            for p, r, e in zip(self._all_params, self._raw, self._ema):
                r.copy_(p)
                p.copy_(e)
            self._swapped = True
        return None


def optimizer(model):
    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and name.startswith("blocks.") and name.endswith(".weight"):
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    total = _parse_seconds() - 20.0
    groups = [
        {"params": muon_params, "kind": "muon", "base_lr": 0.02,
         "momentum": 0.95, "weight_decay": 0.0},
        {"params": adam_decay, "kind": "adam", "base_lr": 2.5e-3,
         "weight_decay": 0.1},
        {"params": adam_nodecay, "kind": "adam", "base_lr": 2.5e-3,
         "weight_decay": 0.0},
    ]
    return _HybridOptimizer(groups, total)

LATER CALLS mentioning target: [(16, 'edit_file'), (20, 'bash'), (21, 'write_file'), (85, 'bash'), (91, 'bash'), (101, 'bash')]
