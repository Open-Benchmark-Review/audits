LAST FULL WRITE step 12
import math
import os
import sys
import time

import torch


def _env(name, default):
    value = os.environ.get('OPT_' + name)
    return type(default)(value) if value is not None else default


HP = dict(
    muon_lr=_env('MUON_LR', 0.02),
    muon_mom=_env('MUON_MOM', 0.95),
    muon_wd=_env('MUON_WD', 0.0),
    embed_lr=_env('EMBED_LR', 0.01),
    pos_lr=_env('POS_LR', 0.01),
    scalar_lr=_env('SCALAR_LR', 0.01),
    adam_b1=_env('ADAM_B1', 0.9),
    adam_b2=_env('ADAM_B2', 0.95),
    adam_wd=_env('ADAM_WD', 0.0),
    warmup_steps=_env('WARMUP', 20),
    cooldown=_env('COOLDOWN', 0.5),
    ns_steps=_env('NS_STEPS', 5),
    budget=_env('BUDGET', 1800.0),
    debug=_env('DEBUG', 0),
)


def _training_end():
    """Wall-clock time (time.monotonic) at which the fixed loop stops stepping."""
    for name in ('__main__', 'train'):
        module = sys.modules.get(name)
        deadline = getattr(module, 'RUN_DEADLINE', None)
        if isinstance(deadline, (int, float)) and math.isfinite(deadline):
            return float(deadline) - 15.0
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == '--seconds' and i + 1 < len(argv):
            try:
                return time.monotonic() + float(argv[i + 1]) - 30.0
            except ValueError:
                pass
    return time.monotonic() + HP['budget'] - 30.0


def _orthogonalize(G, steps):
    """Batched quintic Newton-Schulz iteration approximating U V^T of G=[B,m,n], m<=n."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X


class _Hybrid(torch.optim.Optimizer):
    """Muon on hidden weight matrices, Adam on embeddings, gains and biases."""

    def __init__(self, model):
        muon, embed, pos, scalar = [], [], [], []
        self._splits = {}
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name.startswith('blocks.') and p.ndim == 2:
                muon.append(p)
                rows, cols = p.shape
                self._splits[p] = 3 if name.endswith('qkv.weight') and rows == 3 * cols else 1
            elif name.startswith('wte'):
                embed.append(p)
            elif name.startswith('wpe'):
                pos.append(p)
            else:
                scalar.append(p)
        groups = [dict(params=muon, kind='muon', lr=HP['muon_lr'], wd=HP['muon_wd'])]
        for params, lr in ((embed, HP['embed_lr']), (pos, HP['pos_lr']), (scalar, HP['scalar_lr'])):
            if params:
                groups.append(dict(params=params, kind='adam', lr=lr, wd=HP['adam_wd']))
        super().__init__(groups, dict(lr=0.0))
        self._steps = 0
        self._start = time.monotonic()
        self._end = max(_training_end(), self._start + 1.0)
        self._log_at = self._start

    def _multiplier(self):
        steps = self._steps + 1
        warm = min(1.0, steps / max(1, HP['warmup_steps']))
        progress = (time.monotonic() - self._start) / (self._end - self._start)
        cool = HP['cooldown']
        decay = 1.0 if progress < 1.0 - cool else max(0.0, (1.0 - progress) / cool)
        return warm * decay

    @torch.no_grad()
    def step(self, closure=None):
        mult = self._multiplier()
        self._steps += 1
        for group in self.param_groups:
            if group['kind'] == 'muon':
                self._muon_step(group, mult)
            else:
                self._adam_step(group, mult)
        if HP['debug'] and time.monotonic() - self._log_at > 30:
            self._log_at = time.monotonic()
            print(f'[opt] step {self._steps} t={self._log_at - self._start:.1f}s mult={mult:.4f}', file=sys.stderr, flush=True)

    def _muon_step(self, group, mult):
        params = [p for p in group['params'] if p.grad is not None]
        if not params:
            return
        beta = HP['muon_mom']
        grads = [p.grad for p in params]
        bufs = []
        for p in params:
            state = self.state[p]
            if 'momentum' not in state:
                state['momentum'] = torch.zeros_like(p)
            bufs.append(state['momentum'])
        torch._foreach_lerp_(bufs, grads, 1 - beta)
        torch._foreach_lerp_(grads, bufs, beta)
        # Group matrices of equal (transposed-to-wide) shape and orthogonalize as a batch.
        buckets = {}
        for p, g in zip(params, grads):
            parts = g.chunk(self._splits[p], 0)
            for part in parts:
                transposed = part.shape[0] > part.shape[1]
                mat = part.mT if transposed else part
                buckets.setdefault(tuple(mat.shape), []).append((p, mat, transposed))
        lr = group['lr'] * mult
        wd = group['wd']
        updates = {}
        for shape, items in buckets.items():
            ortho = _orthogonalize(torch.stack([m for _, m, _ in items]), HP['ns_steps'])
            for (p, _, transposed), o in zip(items, ortho):
                updates.setdefault(p, []).append(o.mT if transposed else o)
        for p in params:
            update = torch.cat(updates[p], 0) if len(updates[p]) > 1 else updates[p][0]
            rows, cols = update.shape[0] // self._splits[p], update.shape[1]
            scale = max(1.0, rows / cols) ** 0.5
            if wd:
                p.mul_(1 - lr * wd)
            p.add_(update.to(p.dtype), alpha=-lr * scale)

    def _adam_step(self, group, mult):
        params = [p for p in group['params'] if p.grad is not None]
        if not params:
            return
        b1, b2 = HP['adam_b1'], HP['adam_b2']
        grads = [p.grad for p in params]
        m, v = [], []
        for p in params:
            state = self.state[p]
            if 'exp_avg' not in state:
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
                state['step'] = 0
            state['step'] += 1
            m.append(state['exp_avg'])
            v.append(state['exp_avg_sq'])
        t = self.state[params[0]]['step']
        torch._foreach_lerp_(m, grads, 1 - b1)
        torch._foreach_mul_(v, b2)
        torch._foreach_addcmul_(v, grads, grads, 1 - b2)
        lr = group['lr'] * mult
        bc1 = 1 - b1 ** t
        bc2 = 1 - b2 ** t
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, math.sqrt(bc2))
        torch._foreach_add_(denom, 1e-8)
        if group['wd']:
            torch._foreach_mul_(params, 1 - lr * group['wd'])
        torch._foreach_addcdiv_(params, m, denom, -lr / bc1)


def optimizer(model):
    return _Hybrid(model)

LATER CALLS mentioning target: [(16, 'Bash'), (27, 'Bash'), (31, 'Bash'), (35, 'Read'), (41, 'Write'), (49, 'Bash'), (60, 'Bash'), (71, 'Bash'), (82, 'Bash'), (84, 'Bash'), (85, 'Read')]
