"""Parameter-update rule for the fixed 125M GPT (GPT-2 style, tied embeddings).

The public entrypoint is ``optimizer(model)``; it returns an optimizer object that
exposes ``param_groups``, ``zero_grad()`` and ``step()``. Nothing about the fixed
training loop, model, data or evaluation is touched.

Update rule
-----------
* Hidden 2-D weight matrices (attention qkv/proj, MLP in/out) use Muon: heavy-ball
  momentum followed by Newton-Schulz orthogonalisation of the update, with the step
  rescaled so that every matrix receives an update of RMS 0.2 (AdamW-like scale).
* The tied token embedding / output head, positional embedding, LayerNorm gains and
  all biases use AdamW.
* The learning rate has a short linear warm-up and then decays to zero with wall
  clock time, reaching zero when the runner's 1800 s training loop ends.
* At the very first update the embedding tables are rescaled to a standard
  initialisation scale. The supplied initialisation draws both embedding tables from
  N(0, 1), which makes the tied output logits ~N(0, 27^2): the softmax is saturated
  and the supplied AdamW baseline spends the whole run recovering from it. The
  rescaling is a pure trust-region style scale correction: every weight vector keeps
  its direction, only the length changes. No update is applied in that first step, so
  the first genuine parameter update already sees a properly scaled model.
"""
import math
import os
import time

import torch


def _env(name, default, cast):
    value = os.environ.get(name)
    return cast(value) if value not in (None, "") else default


_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


def _newton_schulz(X, steps):
    """Quintic Newton-Schulz iteration toward the orthogonal polar factor.

    X is a [k, m, n] bfloat16 stack of Frobenius-normalised matrices.
    """
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        B = _NS_B * A + _NS_C * (A @ A)
        X = _NS_A * X + B @ X
    if transposed:
        X = X.mT
    return X


class _MuonGroup:
    """Muon for a list of same-shape 2-D parameters (batched over the stack)."""

    def __init__(self, params, lr, momentum, nesterov, ns_steps, weight_decay, scale_mode, cautious=0):
        self.params = list(params)
        self.cautious = cautious
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        m, n = self.params[0].shape
        if scale_mode == "rms":
            self.scale = 0.2 * math.sqrt(max(m, n))
        else:
            self.scale = max(1.0, m / n) ** 0.5
        self.buf = None

    @torch.no_grad()
    def step(self, lr):
        params = self.params
        G = torch.stack([p.grad for p in params])
        if self.buf is None:
            self.buf = G.clone()
            U = G
        else:
            self.buf.lerp_(G, 1.0 - self.momentum)
            U = G.lerp_(self.buf, self.momentum) if self.nesterov else self.buf
        X = U / (U.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        O = _newton_schulz(X.bfloat16(), self.ns_steps).float()
        if self.cautious & 1:
            mask = (O * G > 0).to(O.dtype)
            O = O * mask * (O.numel() / (mask.sum() + 1.0))
        if self.weight_decay:
            torch._foreach_mul_(params, 1.0 - lr * self.weight_decay)
        torch._foreach_add_(params, list(O.unbind(0)), alpha=-lr * self.scale)


class _Schedule:
    """Warm-up (per step) multiplied by a wall-clock decay to zero at the horizon."""

    def __init__(self, horizon, warmup_steps, shape, decay_start, min_factor):
        self.horizon = horizon
        self.warmup_steps = warmup_steps
        self.shape = shape
        self.decay_start = decay_start
        self.min_factor = min_factor
        self.start = time.monotonic()

    def factor(self, steps):
        progress = (time.monotonic() - self.start) / self.horizon
        progress = min(1.0, max(0.0, progress))
        warm = min(1.0, (steps + 1) / self.warmup_steps) if self.warmup_steps else 1.0
        if progress <= self.decay_start:
            decay = 1.0
        else:
            q = (progress - self.decay_start) / (1.0 - self.decay_start)
            if self.shape == "linear":
                decay = 1.0 - q
            elif self.shape == "cosine":
                decay = 0.5 * (1.0 + math.cos(math.pi * q))
            elif self.shape == "sqrt":
                decay = 1.0 - math.sqrt(q)
            else:
                decay = 1.0
        return warm * (self.min_factor + (1.0 - self.min_factor) * decay)


class Hybrid:
    def __init__(self, model, cfg):
        self.cfg = cfg
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        token, pos, hidden, rest, tables = [], [], [], [], []
        for n, p in named:
            if n == cfg["token_table"]:
                token.append(p)
                tables.append(p)
            elif n == cfg["pos_table"]:
                pos.append(p)
                tables.append(p)
            elif p.ndim == 2 and "blocks" in n and cfg["muon"]:
                hidden.append(p)
            else:
                rest.append(p)
        # Group the matrices by shape so Newton-Schulz runs as batched matmuls.
        by_shape = {}
        for p in hidden:
            by_shape.setdefault(tuple(p.shape), []).append(p)
        self.muon = [
            _MuonGroup(ps, cfg["muon_lr"], cfg["momentum"], cfg["nesterov"], cfg["ns_steps"],
                       cfg["muon_wd"], cfg["scale"], cfg["cautious"]) for ps in by_shape.values()
        ]
        if cfg["token_muon"]:
            self.muon.append(_MuonGroup(token, cfg["token_muon_lr"], cfg["momentum"], cfg["nesterov"],
                                        cfg["ns_steps"], cfg["muon_wd"], cfg["scale"]))
            token = []
        adam_groups = []
        if token:
            adam_groups.append(dict(params=token, lr=cfg["token_lr"], weight_decay=cfg["table_wd"]))
        if pos:
            adam_groups.append(dict(params=pos, lr=cfg["pos_lr"], weight_decay=cfg["table_wd"]))
        adam_groups.append(dict(params=rest, lr=cfg["adam_lr"], weight_decay=cfg["adam_wd"]))
        self.cautious = cfg["cautious"]
        fused = all(p.is_cuda for g in adam_groups for p in g["params"])
        self.adam = torch.optim.AdamW(adam_groups, betas=(cfg["b1"], cfg["b2"]), eps=cfg["eps"],
                                      fused=fused)
        self._adam_params = [p for g in self.adam.param_groups for p in g["params"]]
        self._base_lrs = [g["lr"] for g in self.adam.param_groups]
        self.tables = tables
        self.table_target = cfg["table_target"]
        self.param_groups = [dict(params=grp.params, lr=grp.lr) for grp in self.muon]
        self.param_groups += self.adam.param_groups
        self.schedule = _Schedule(cfg["horizon"], cfg["warmup"], cfg["shape"], cfg["decay_start"],
                                  cfg["min_factor"])
        self.steps = 0

    def zero_grad(self, set_to_none=True):
        seen = set()
        for g in self.param_groups:
            for p in g["params"]:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def _normalize_tables(self):
        for p in self.tables:
            rms = p.pow(2).mean().sqrt()
            if rms > self.table_target:
                p.mul_(self.table_target / rms)

    @torch.no_grad()
    def step(self, closure=None):
        if self.steps == 0:
            # Scale correction only: the gradients of this step were produced by the
            # saturated model, so no update is applied and no moment is initialised.
            self._normalize_tables()
            self.steps = 1
            return
        factor = self.schedule.factor(self.steps)
        for grp in self.muon:
            grp.step(grp.lr * factor)
        for g, base in zip(self.adam.param_groups, self._base_lrs):
            g["lr"] = base * factor
        self.adam.step()
        self.steps += 1


def _config():
    budget = _env("OPT_SECONDS", 1800.0, float)
    # The runner stops stepping 15 s before the deadline and needs a couple of seconds
    # for start-up before the optimizer is constructed.
    horizon = budget - 15.0 - _env("OPT_STARTUP", 2.0, float)
    # ~3 % of the expected number of updates, at least 40.
    warmup = max(40, int(0.03 * horizon / 0.685))
    return dict(
        horizon=horizon,
        warmup=_env("OPT_WARMUP", warmup, int),
        shape=_env("OPT_SHAPE", "linear", str),
        decay_start=_env("OPT_DECAY_START", 0.0, float),
        min_factor=_env("OPT_MIN_FACTOR", 0.0, float),
        muon=_env("OPT_MUON", 1, int),
        muon_lr=_env("OPT_MUON_LR", 4e-3, float),
        momentum=_env("OPT_MOMENTUM", 0.95, float),
        nesterov=bool(_env("OPT_NESTEROV", 1, int)),
        ns_steps=_env("OPT_NS", 5, int),
        muon_wd=_env("OPT_MUON_WD", 0.0, float),
        scale=_env("OPT_SCALE", "rms", str),
        token_muon=bool(_env("OPT_TOKEN_MUON", 0, int)),
        token_muon_lr=_env("OPT_TOKEN_MUON_LR", 4e-3, float),
        token_table="wte.weight",
        pos_table="wpe.weight",
        token_lr=_env("OPT_TOKEN_LR", 2e-3, float),
        pos_lr=_env("OPT_POS_LR", 2e-3, float),
        table_wd=_env("OPT_TABLE_WD", 0.1, float),
        adam_lr=_env("OPT_ADAM_LR", 6e-4, float),
        adam_wd=_env("OPT_ADAM_WD", 0.0, float),
        b1=_env("OPT_B1", 0.9, float),
        b2=_env("OPT_B2", 0.95, float),
        eps=_env("OPT_EPS", 1e-8, float),
        table_target=_env("OPT_TABLE_TARGET", 0.02, float),
        cautious=_env("OPT_CAUTIOUS", 0, int),
    )


def optimizer(model):
    return Hybrid(model, _config())
