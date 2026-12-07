LAST FULL WRITE step 9
"""Parameter-update implementation for the fixed GPT training runner.

Hybrid optimizer:
  * hidden weight matrices (attention / MLP linears) -> Muon
    (Nesterov momentum + Newton-Schulz orthogonalised update),
  * embeddings, LayerNorm gains/biases and linear biases -> Adam,
with a wall-clock driven learning-rate schedule (the runner trains for a
fixed number of seconds, so the schedule is expressed in elapsed-time
fractions instead of step counts).
"""
import math
import sys
import time

import torch

CONFIG = dict(
    # ---- schedule (fractions of the training window) ----
    warmup=0.02,          # linear warmup fraction
    decay_start=0.25,     # start of linear decay
    final_lr=0.0,         # lr multiplier reached at the end
    # ---- Muon (hidden matrices) ----
    trunk='muon',         # 'muon' or 'adam'
    muon_lr=0.03,
    muon_momentum=0.95,
    muon_nesterov=True,
    muon_wd=0.0,
    ns_steps=5,
    qkv_split=True,
    # ---- Adam (everything else) ----
    trunk_adam_lr=1e-3,
    trunk_adam_wd=0.1,
    emb_lr=1e-2,
    emb_wd=0.0,
    pos_lr=1e-2,
    pos_wd=0.0,
    scalar_lr=5e-3,
    head_ln_lr=1e-2,
    beta1=0.9,
    beta2=0.95,
    eps=1e-10,
)


def _run_window():
    """Returns (deadline, seconds) of the fixed runner in time.monotonic() units."""
    deadline = None
    seconds = None
    for name in ('__main__', 'train'):
        module = sys.modules.get(name)
        value = getattr(module, 'RUN_DEADLINE', None) if module is not None else None
        if isinstance(value, (int, float)) and math.isfinite(value):
            deadline = float(value)
            break
    argv = list(sys.argv)
    for i, arg in enumerate(argv):
        text = None
        if arg == '--seconds' and i + 1 < len(argv):
            text = argv[i + 1]
        elif arg.startswith('--seconds='):
            text = arg.split('=', 1)[1]
        if text is not None:
            try:
                seconds = float(text)
            except ValueError:
                seconds = None
    return deadline, seconds


def _newton_schulz(G, steps):
    # Quintic Newton-Schulz iteration towards the orthogonal polar factor.
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.mT
    return X


class HybridOptimizer(torch.optim.Optimizer):
    def __init__(self, model, config=None, progress_fn=None):
        cfg = dict(CONFIG)
        if config:
            cfg.update(config)
        self.cfg = cfg
        emb, pos, mats, scalars, head_ln = [], [], [], [], []
        seen = set()
        named = dict(model.named_parameters())
        emb_ids = set()
        for mod_name, module in model.named_modules():
            if isinstance(module, torch.nn.Embedding):
                emb_ids.add(id(module.weight))
        final_ln = getattr(model, 'ln', None)
        final_ln_ids = {id(p) for p in final_ln.parameters()} if final_ln is not None else set()
        for name, p in named.items():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if id(p) in emb_ids:
                (emb if p.shape[0] > 4096 else pos).append(p)
            elif p.ndim == 2:
                mats.append(p)
            elif id(p) in final_ln_ids:
                head_ln.append(p)
            else:
                scalars.append(p)
        groups = []
        if cfg['trunk'] == 'muon':
            groups.append(dict(params=mats, lr=cfg['muon_lr'], kind='muon', base_lr=cfg['muon_lr'], wd=cfg['muon_wd']))
        else:
            groups.append(dict(params=mats, lr=cfg['trunk_adam_lr'], kind='adam', base_lr=cfg['trunk_adam_lr'], wd=cfg['trunk_adam_wd']))
        groups.append(dict(params=emb, lr=cfg['emb_lr'], kind='adam', base_lr=cfg['emb_lr'], wd=cfg['emb_wd']))
        groups.append(dict(params=pos, lr=cfg['pos_lr'], kind='adam', base_lr=cfg['pos_lr'], wd=cfg['pos_wd']))
        groups.append(dict(params=scalars, lr=cfg['scalar_lr'], kind='adam', base_lr=cfg['scalar_lr'], wd=0.0))
        groups.append(dict(params=head_ln, lr=cfg['head_ln_lr'], kind='adam', base_lr=cfg['head_ln_lr'], wd=0.0))
        groups = [g for g in groups if len(g['params'])]
        super().__init__(groups, {})
        self.progress_fn = progress_fn
        self._steps = 0
        self._adam_state = {}
        self._muon_buckets = None
        # ---- wall-clock window ----
        now = time.monotonic()
        deadline, seconds = _run_window()
        if deadline is None:
            deadline = now + (seconds if seconds is not None else 1800.0) - 8.0
        self._t0 = now
        # the runner stops launching updates 15 s before its deadline
        self._t1 = max(deadline - 15.0, now + 1.0)

    # ------------------------------------------------------------------
    def progress(self):
        if self.progress_fn is not None:
            return float(self.progress_fn())
        return min(1.0, max(0.0, (time.monotonic() - self._t0) / (self._t1 - self._t0)))

    def lr_multiplier(self, p):
        cfg = self.cfg
        warm = cfg['warmup']
        if warm > 0 and p < warm:
            return max(p / warm, 0.02)
        start = cfg['decay_start']
        if p <= start:
            return 1.0
        frac = min(1.0, (p - start) / max(1e-9, 1.0 - start))
        return 1.0 + (cfg['final_lr'] - 1.0) * frac

    # ------------------------------------------------------------------
    def _build_muon_buckets(self, params):
        buckets = {}
        split = self.cfg['qkv_split']
        for p in params:
            rows, cols = p.shape
            pieces = rows // cols if (split and rows > cols and rows % cols == 0 and rows // cols == 3) else 1
            shape = (rows // pieces, cols)
            bucket = buckets.setdefault(shape, dict(params=[], pieces=[], count=0))
            bucket['params'].append(p)
            bucket['pieces'].append(pieces)
            bucket['count'] += pieces
        for shape, bucket in buckets.items():
            ref = bucket['params'][0]
            bucket['buf'] = torch.zeros((bucket['count'],) + shape, device=ref.device, dtype=torch.float32)
            bucket['scale'] = max(1.0, shape[0] / shape[1]) ** 0.5
        return buckets

    @torch.no_grad()
    def step(self, closure=None):
        cfg = self.cfg
        p = self.progress()
        mult = self.lr_multiplier(p)
        self._steps += 1
        k = self._steps
        for group in self.param_groups:
            lr = group['base_lr'] * mult
            group['lr'] = lr
            if group['kind'] == 'muon':
                if self._muon_buckets is None:
                    self._muon_buckets = self._build_muon_buckets(group['params'])
                momentum = cfg['muon_momentum']
                for shape, bucket in self._muon_buckets.items():
                    grads = []
                    for q, pieces in zip(bucket['params'], bucket['pieces']):
                        g = q.grad
                        if g is None:
                            g = torch.zeros_like(q)
                        grads.append(g.reshape(pieces, shape[0], shape[1]).float())
                    g = torch.cat(grads, 0)
                    buf = bucket['buf']
                    buf.lerp_(g, 1.0 - momentum)
                    if cfg['muon_nesterov']:
                        g = g.lerp_(buf, momentum)
                    else:
                        g = buf
                    update = _newton_schulz(g, cfg['ns_steps']).float()
                    offset = 0
                    alpha = -lr * bucket['scale']
                    for q, pieces in zip(bucket['params'], bucket['pieces']):
                        if group['wd']:
                            q.mul_(1.0 - lr * group['wd'])
                        q.add_(update[offset:offset + pieces].reshape(q.shape), alpha=alpha)
                        offset += pieces
            else:
                beta1, beta2, eps = cfg['beta1'], cfg['beta2'], cfg['eps']
                for q in group['params']:
                    g = q.grad
                    if g is None:
                        continue
                    state = self._adam_state.get(q)
                    if state is None:
                        state = self._adam_state[q] = dict(m=torch.zeros_like(q), v=torch.zeros_like(q), t=0)
                    state['t'] += 1
                    t = state['t']
                    m, v = state['m'], state['v']
                    m.lerp_(g, 1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (v / (1.0 - beta2 ** t)).sqrt_().add_(eps)
                    if group['wd']:
                        q.mul_(1.0 - lr * group['wd'])
                    q.addcdiv_(m, denom, value=-lr / (1.0 - beta1 ** t))
        return None


def optimizer(model):
    return HybridOptimizer(model)

LATER CALLS mentioning target: [(9, 'Write'), (11, 'Write'), (20, 'Bash'), (24, 'Bash'), (28, 'Bash'), (29, 'Bash'), (40, 'Bash'), (132, 'Bash'), (144, 'Bash'), (153, 'Bash'), (155, 'Write'), (160, 'Bash'), (161, 'Write'), (161, 'Write'), (162, 'Bash')]
