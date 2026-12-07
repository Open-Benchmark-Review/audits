"""Parameter-update rule for the fixed GPT: a Muon + AdamW hybrid whose learning
rate follows the wall-clock budget of the training run.

* Hidden weight matrices (attention qkv/proj, MLP up/down) use Muon: the momentum
  buffer is orthogonalized with a batched Newton-Schulz iteration, so every matrix
  moves by a step with bounded spectral norm, independent of the gradient scale.
* The tied token embedding / output head, the position embedding and all vectors
  (LayerNorm gains, biases) use AdamW with their own learning rates. The tied
  token embedding is both the input embedding and the output head and starts at
  ~N(0, 1), so it needs a much larger step than the hidden layers: 1.5e-2 gives
  a clearly lower final loss than 6e-3 (it can make the first minute rough),
  while 3e-2 derails the start for several hundred steps.
* The fixed runner decides how many updates fit into the time budget, so the
  learning rate is scheduled on the elapsed fraction of that budget instead of on
  a step count: a short linear warmup, a stable phase at the peak rate, then a
  linear decay to zero that ends right at the loop's deadline.
* A non-finite gradient (the fixed runner's global clipping turns one into NaNs
  everywhere) is mapped to zero instead of poisoning the parameters, so a single
  bad step costs one update rather than the run.

The optimizer exposes only what the fixed runner uses: ``param_groups``,
``zero_grad(set_to_none)`` and ``step()``.
"""
import math
import sys
import time

import torch

# ------------------------------------------------------------------------- hyperparameters
MUON_LR = 0.0065        # peak learning rate for hidden matrices (with fan scaling)
MUON_MOMENTUM = 0.95
MUON_NESTEROV = True
MUON_NS_STEPS = 5       # Newton-Schulz iterations
MUON_WD = 0.0           # decoupled weight decay for hidden matrices
EMBED_LR = 1.5e-2       # tied token embedding / output head
POS_LR = 6e-3           # learned position embedding
SCALAR_LR = 6e-4        # LayerNorm gains and biases
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
ADAM_WD = 0.0
WARMUP_SECONDS = 12.0   # linear warmup, measured in wall-clock seconds
SCHEDULE = "wsd"        # "wsd": linear decay after STABLE_FRACTION; "wsd_sqrt": 1-sqrt decay
STABLE_FRACTION = 0.8   # fraction of the budget spent at the peak rate
FINAL_FRACTION = 0.0    # learning rate at the very end, as a fraction of the peak
LOOP_MARGIN = 15.0      # the fixed loop stops this many seconds before its deadline
FALLBACK_SECONDS = 1800.0  # budget assumed when the runner's is not discoverable


def _newton_schulz(G, steps):
    """Approximate orthogonalization of every [m, n] matrix in G ([b, m, n]).

    Quintic iteration (coefficients from Bernstein & Newhouse) computed in bf16:
    singular values are pushed toward 1 while singular vectors are preserved.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def _runner_frame(start=1, max_depth=8):
    """Frame of the fixed training loop (function ``text_train``), if on the stack."""
    try:
        f = sys._getframe(start)
        for _ in range(max_depth):
            if f is None:
                break
            if f.f_code.co_name == "text_train":
                return f
            f = f.f_back
    except Exception:
        pass
    return None


def _budget_seconds(default):
    """Time budget (seconds) the fixed runner was given, if it can be discovered."""
    try:
        f = _runner_frame(2)
        if f is not None and isinstance(f.f_locals.get("seconds"), (int, float)):
            return float(f.f_locals["seconds"])
        if "--seconds" in sys.argv:
            return float(sys.argv[sys.argv.index("--seconds") + 1])
    except Exception:
        pass
    return float(default)


class HybridMuon:
    """Muon on hidden matrices + AdamW on embeddings and vectors.

    Exposes the optimizer interface used by the fixed runner: ``param_groups``,
    ``zero_grad(set_to_none)`` and ``step()``.
    """

    def __init__(self, model):
        names = {id(p): n for n, p in model.named_parameters()}
        groups = {"embed": [], "pos": [], "scalar": [], "muon": []}
        for p in model.parameters():
            if not p.requires_grad:
                continue
            name = names.get(id(p), "")
            if name.endswith("wte.weight"):
                key = "embed"
            elif name.endswith("wpe.weight"):
                key = "pos"
            elif p.ndim == 2 and name.endswith("weight"):
                key = "muon"
            else:
                key = "scalar"
            groups[key].append(p)

        # Muon: one stacked momentum buffer per matrix shape (all layers batched).
        self._muon = []
        by_shape = {}
        for p in groups["muon"]:
            by_shape.setdefault(tuple(p.shape), []).append(p)
        for shape, plist in sorted(by_shape.items()):
            m, n = shape
            buf = torch.zeros((len(plist),) + shape, dtype=torch.float32, device=plist[0].device)
            self._muon.append({"params": plist, "buf": buf, "scale": max(1.0, m / n) ** 0.5})

        # AdamW groups with separate learning rates.
        self._adam = []
        self._adam_keys = []
        for key, lr in (("embed", EMBED_LR), ("pos", POS_LR), ("scalar", SCALAR_LR)):
            if groups[key]:
                self._adam.append(torch.optim.AdamW(groups[key], lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS,
                                                    weight_decay=ADAM_WD, fused=True))
                self._adam_keys.append((key, lr))
        self.param_groups = ([{"params": g["params"], "lr": MUON_LR} for g in self._muon]
                             + [g for o in self._adam for g in o.param_groups])
        self._all = [p for p in model.parameters() if p.requires_grad]

        # Wall-clock bookkeeping for the schedule.
        self._t0 = time.monotonic()
        seconds = _budget_seconds(FALLBACK_SECONDS)
        self._fallback_end = self._t0 + max(1.0, seconds - LOOP_MARGIN - 2.0)
        self._span = max(1.0, self._fallback_end - self._t0)
        self.steps = 0

    # ------------------------------------------------------------------ schedule
    def _progress(self, now):
        """Fraction of the training loop's wall-clock budget already elapsed, in [0, 1]."""
        start, end = self._t0, self._fallback_end
        try:
            f = _runner_frame(2)
            if f is not None:
                loc = f.f_locals
                deadline = loc.get("fixed_deadline")
                if not isinstance(deadline, float) or not math.isfinite(deadline):
                    deadline = f.f_globals.get("RUN_DEADLINE")
                if isinstance(loc.get("start"), float) and isinstance(deadline, float) \
                        and math.isfinite(deadline):
                    start = loc["start"]
                    end = deadline - LOOP_MARGIN  # the fixed loop's own exit time
        except Exception:
            pass
        self._span = max(1.0, end - start)
        return min(1.0, max(0.0, (now - start) / self._span))

    def _lr_factor(self, progress):
        """Multiplier on the peak learning rates: linear warmup, then decay."""
        warm_frac = min(0.5, WARMUP_SECONDS / self._span)
        warm = min(1.0, max(0.0, progress / max(warm_frac, 1e-9)))
        s = min(1.0, max(0.0, (progress - warm_frac) / max(1e-9, 1.0 - warm_frac)))
        ff = FINAL_FRACTION
        u = min(1.0, max(0.0, (s - STABLE_FRACTION) / max(1e-9, 1.0 - STABLE_FRACTION)))
        if SCHEDULE == "wsd_sqrt":
            shape = 1.0 - math.sqrt(u)
        else:
            shape = 1.0 - u
        return warm * (ff + (1.0 - ff) * shape)

    # ------------------------------------------------------------------ runner interface
    def zero_grad(self, set_to_none=True):
        for o in self._adam:
            o.zero_grad(set_to_none=set_to_none)
        for g in self._muon:
            for p in g["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def step(self):
        with torch.no_grad():
            self._step()

    def _step(self):
        factor = self._lr_factor(self._progress(time.monotonic()))
        muon_lr = MUON_LR * factor
        for pg in self.param_groups[:len(self._muon)]:
            pg["lr"] = muon_lr
        for (key, peak), o in zip(self._adam_keys, self._adam):
            for pg in o.param_groups:
                pg["lr"] = peak * factor

        # Non-finite gradient entries (NaN and +/-inf) become zero; this is a no-op for
        # finite gradients, and keeps a single bad step from poisoning the parameters.
        for p in self._all:
            if p.grad is not None:
                p.grad.nan_to_num_(0.0, 0.0, 0.0)

        # Muon: momentum -> Newton-Schulz orthogonalization -> scaled step (+ decoupled decay).
        for g in self._muon:
            plist, buf, scale = g["params"], g["buf"], g["scale"]
            grad = torch.stack([p.grad for p in plist])
            buf.lerp_(grad, 1.0 - MUON_MOMENTUM)
            update = torch.lerp(grad, buf, MUON_MOMENTUM) if MUON_NESTEROV else buf
            out = _newton_schulz(update, MUON_NS_STEPS)
            if MUON_WD:
                torch._foreach_mul_(plist, 1.0 - muon_lr * MUON_WD)
            torch._foreach_add_(plist, list(out.float().unbind(0)), alpha=-muon_lr * scale)
        for o in self._adam:
            o.step()
        self.steps += 1


def optimizer(model):
    """Entry point: build the optimizer for the fixed model."""
    return HybridMuon(model)
