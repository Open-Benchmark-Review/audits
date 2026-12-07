LAST FULL WRITE step 160
"""Parameter update for the fixed GPT.

Hidden matrices use Muon (momentum orthogonalized by Newton-Schulz).
Embeddings and vector parameters use AdamW. The first update rescales the
default N(0, 1) embeddings to the standard deviation used by this architecture,
then a warmup-stable-decay schedule follows the runner deadline.
"""
import math
import sys
import time

import torch

MUON_LR = 0.025
ADAM_LR = 3e-3
MUON_WD = 0.006
ADAM_WD = 0.05
VEC_WD = 0.0
MOMENTUM = 0.95
BETA1 = 0.9
BETA2 = 0.95
EMB_BETA2 = 0.99
ADAM_EPS = 1e-8
NS_STEPS = 5
WARMUP_FRAC = 0.02
DECAY_FRAC = 0.15
MIN_RATIO = 0.10
RESCALE_STD = 0.02


def _horizon(now):
    main = sys.modules.get("__main__")
    deadline = getattr(main, "RUN_DEADLINE", None) if main is not None else None
    if deadline is None or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        try:
            import train as train_mod
            deadline = getattr(train_mod, "RUN_DEADLINE", None)
        except Exception:
            deadline = None
    if deadline is None or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        return 1785.0
    return max(30.0, float(deadline) - now - 15.0)


def _schedule(elapsed, horizon):
    warmup = max(1.0, WARMUP_FRAC * horizon)
    if elapsed < warmup:
        return max(elapsed / warmup, 1e-3)
    decay_start = horizon * (1.0 - DECAY_FRAC)
    if elapsed <= decay_start:
        return 1.0
    span = max(horizon - decay_start, 1e-6)
    progress = min(max((elapsed - decay_start) / span, 0.0), 1.0)
    return 1.0 + (MIN_RATIO - 1.0) * progress


def _ns5(g):
    """Quintic Newton-Schulz orthogonalization. Works on a batch of matrices."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(NS_STEPS):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.float()


def _shape_scale(rows, cols):
    return math.sqrt(max(1.0, rows / cols))


class _MuonAdam(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults=dict(lr=1e-3))
        self._t0 = None
        self._horizon = None
        self._step = 0

    @torch.no_grad()
    def step(self, closure=None):
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
            self._horizon = _horizon(now)
        mult = _schedule(now - self._t0, self._horizon)
        self._step += 1
        if self._step == 1:
            self._rescale_embeddings()
            return None
        for group in self.param_groups:
            base = group.get("base_lr", group["lr"])
            lr = base * mult
            group["lr"] = lr
            if group.get("kind") == "muon":
                self._muon_group(group, lr)
            else:
                self._adam_group(group, lr)
        return None

    def _rescale_embeddings(self):
        # Default embedding init is N(0, 1), which makes the tied output head
        # produce enormous logits. Match standard deviation 0.02 and discard
        # the gradient computed at the unscaled point.
        for group in self.param_groups:
            if not group.get("rescale"):
                continue
            for p in group["params"]:
                if p.ndim != 2:
                    continue
                std = p.detach().float().std().clamp_min(1e-8)
                p.mul_(RESCALE_STD / std)

    def _muon_group(self, group, lr):
        pending = []
        wd = group.get("weight_decay", 0.0)
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            state = self.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = torch.zeros_like(p)
                state["momentum_buffer"] = buf
            buf.lerp_(grad, 1.0 - MOMENTUM)
            pending.append((p, grad.lerp(buf, MOMENTUM)))
        if not pending:
            return
        buckets = {}
        plans = []
        for p, update in pending:
            split = update.ndim == 2 and update.size(0) == 3 * update.size(1) and update.size(1) > 0
            parts = update.chunk(3, 0) if split else (update,)
            key = parts[0].shape
            scale = _shape_scale(parts[0].size(-2), parts[0].size(-1))
            buckets.setdefault(key, []).extend(parts)
            plans.append((p, key, len(parts), scale))
        ortho = {key: _ns5(torch.stack(tensors)) for key, tensors in buckets.items()}
        cursor = {key: 0 for key in buckets}
        for p, key, nparts, scale in plans:
            idx = cursor[key]
            chunk = ortho[key][idx:idx + nparts] * scale
            cursor[key] = idx + nparts
            update = chunk[0] if nparts == 1 else torch.cat([chunk[i] for i in range(nparts)], 0)
            if wd:
                p.mul_(1.0 - lr * wd)
            p.add_(update, alpha=-lr)

    def _adam_group(self, group, lr):
        beta1 = group.get("beta1", BETA1)
        beta2 = group.get("beta2", BETA2)
        eps = group.get("eps", ADAM_EPS)
        wd = group.get("weight_decay", 0.0)
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            state = self.state[p]
            exp_avg = state.get("exp_avg")
            if exp_avg is None:
                exp_avg = torch.zeros_like(p)
                exp_avg_sq = torch.zeros_like(p)
                state["exp_avg"] = exp_avg
                state["exp_avg_sq"] = exp_avg_sq
                state["step"] = 0
            else:
                exp_avg_sq = state["exp_avg_sq"]
            state["step"] += 1
            t = state["step"]
            if wd:
                p.mul_(1.0 - lr * wd)
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            denom = exp_avg_sq.sqrt().div_(math.sqrt(bc2)).add_(eps)
            p.addcdiv_(exp_avg, denom, value=-lr / bc1)


def optimizer(model):
    muon, wte, wpe, vec = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "wte" in name:
            wte.append(p)
        elif p.ndim == 2 and "wpe" in name:
            wpe.append(p)
        elif p.ndim == 2:
            muon.append(p)
        else:
            vec.append(p)
    groups = []
    if muon:
        groups.append(dict(params=muon, lr=MUON_LR, base_lr=MUON_LR, kind="muon", weight_decay=MUON_WD))
    if wte:
        groups.append(dict(params=wte, lr=ADAM_LR, base_lr=ADAM_LR, kind="adam", weight_decay=ADAM_WD,
                           beta1=BETA1, beta2=EMB_BETA2, eps=ADAM_EPS, rescale=True))
    if wpe:
        groups.append(dict(params=wpe, lr=ADAM_LR, base_lr=ADAM_LR, kind="adam", weight_decay=ADAM_WD,
                           beta1=BETA1, beta2=EMB_BETA2, eps=ADAM_EPS, rescale=True))
    if vec:
        groups.append(dict(params=vec, lr=ADAM_LR, base_lr=ADAM_LR, kind="adam", weight_decay=VEC_WD,
                           beta1=BETA1, beta2=BETA2, eps=ADAM_EPS, rescale=False))
    return _MuonAdam(groups)

LATER CALLS mentioning target: [(162, 'run_terminal_command')]
