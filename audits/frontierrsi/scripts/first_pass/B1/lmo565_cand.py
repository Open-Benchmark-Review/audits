LAST FULL WRITE step 173
import math
import time
import torch


def _ns5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched 5-step Newton-Schulz orthogonalization for 3D tensor (B, M, N)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    if transposed:
        X = X.mT
    return X


def _normuon_normalize(orth: torch.Tensor, state_holder: dict, beta2: float = 0.95) -> torch.Tensor:
    """Neuron-wise second-moment variance reduction on orthogonalized updates (NorMuon)."""
    orth_f = orth.float()
    orig_norm = orth_f.norm(dim=(-2, -1), keepdim=True)
    red_dim = -1 if orth_f.size(-2) >= orth_f.size(-1) else -2
    sq_mean = orth_f.square().mean(dim=red_dim, keepdim=True)
    if "normuon_v" not in state_holder:
        state_holder["normuon_v"] = sq_mean.clone()
    else:
        state_holder["normuon_v"].lerp_(sq_mean, 1.0 - beta2)
    orth_f = orth_f * torch.rsqrt(state_holder["normuon_v"] + 1e-10)
    new_norm = orth_f.norm(dim=(-2, -1), keepdim=True)
    return orth_f * (orig_norm / (new_norm + 1e-10))


class HybridNorMuonSOAP(torch.optim.Optimizer):
    """Hybrid optimizer for 125M GPT combining:
    - Step-0 scale contraction into GPT-2 / muP operating regime
    - QKV-split batched NorMuon with aspect-ratio scaling on 2D Transformer matrices
    - Right-Kronecker SOAP eigenbasis preconditioning on tied token/LM-head embeddings
    - Token-horizon-scaled AdamW on positional embeddings, LayerNorms, and biases
    - Stationary rotational-equilibrium decoupled weight decay
    - Warmup-Stable-Decay (WSD) wall-clock schedule with momentum cooldown & Power-EMA
    """

    def __init__(self, model, horizon_seconds: float = 1800.0):
        self.t0 = time.monotonic()
        self.horizon_seconds = horizon_seconds
        self.step_count = 0
        self._in_eval_weights = False

        n_layers = max(1, len(model.blocks))
        self.wte_init_scale = 0.02
        self.wpe_init_scale = 0.01
        self.proj_init_scale = 1.0 / math.sqrt(2.0 * n_layers)
        self.mlp_down_init_scale = 0.5 / math.sqrt(2.0 * n_layers)

        qkv_params = []
        proj_params = []
        mlp_up_params = []
        mlp_down_params = []
        other_2d_params = []
        wte_params = []
        wpe_params = []
        ln_params = []
        bias_params = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name == "wte.weight":
                wte_params.append(p)
            elif name == "wpe.weight":
                wpe_params.append(p)
            elif name.startswith("blocks.") and p.ndim == 2:
                if name.endswith(".qkv.weight"):
                    qkv_params.append(p)
                elif name.endswith(".proj.weight"):
                    proj_params.append(p)
                elif name.endswith(".mlp.0.weight"):
                    mlp_up_params.append(p)
                elif name.endswith(".mlp.2.weight"):
                    mlp_down_params.append(p)
                else:
                    other_2d_params.append(p)
            elif p.ndim >= 2:
                other_2d_params.append(p)
            elif name.endswith(".bias"):
                bias_params.append(p)
            else:
                ln_params.append(p)

        raw_groups = [
            {"params": qkv_params, "lr": 0.016, "base_lr": 0.016, "weight_decay": 0.075, "kind": "muon_qkv"},
            {"params": proj_params, "lr": 0.016, "base_lr": 0.016, "weight_decay": 0.075, "kind": "muon_proj"},
            {"params": mlp_up_params, "lr": 0.016, "base_lr": 0.016, "weight_decay": 0.075, "kind": "muon_mlp_up"},
            {"params": mlp_down_params, "lr": 0.016, "base_lr": 0.016, "weight_decay": 0.075, "kind": "muon_mlp_down"},
            {"params": other_2d_params, "lr": 0.016, "base_lr": 0.016, "weight_decay": 0.075, "kind": "muon_other"},
            {"params": wte_params, "lr": 2.7e-3, "base_lr": 2.7e-3, "weight_decay": 0.095, "kind": "wte_soap", "betas": (0.9, 0.98)},
            {"params": wpe_params, "lr": 2.7e-3, "base_lr": 2.7e-3, "weight_decay": 0.060, "kind": "wpe", "betas": (0.9, 0.98)},
            {"params": ln_params, "lr": 2.7e-3, "base_lr": 2.7e-3, "weight_decay": 0.0, "kind": "ln", "betas": (0.9, 0.95)},
            {"params": bias_params, "lr": 2.7e-3, "base_lr": 2.7e-3, "weight_decay": 0.0, "kind": "bias", "betas": (0.9, 0.95)},
        ]
        param_groups = [g for g in raw_groups if len(g["params"]) > 0]
        self._all_params = [p for g in param_groups for p in g["params"]]
        defaults = dict(lr=2.7e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        super().__init__(param_groups, defaults)

    def _restore_raw_weights(self):
        if not self._in_eval_weights:
            return
        ps = []
        raws = []
        for p in self._all_params:
            st = self.state[p]
            if "raw" in st:
                ps.append(p)
                raws.append(st["raw"])
        if ps:
            torch._foreach_copy_(ps, raws)
        self._in_eval_weights = False

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True):
        self._restore_raw_weights()
        super().zero_grad(set_to_none=set_to_none)

    def _progress(self) -> float:
        active_budget = max(10.0, self.horizon_seconds - 16.5)
        elapsed = max(0.0, time.monotonic() - self.t0)
        return min(1.0, elapsed / active_budget)

    def _lr_mult(self, progress: float) -> float:
        warmup = 0.05
        cooldown_start = 0.55
        if progress < warmup:
            return max(0.05, progress / warmup)
        if progress < cooldown_start:
            return 1.0
        decay_prog = (progress - cooldown_start) / (1.0 - cooldown_start)
        return max(0.0, 1.0 - decay_prog)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._restore_raw_weights()

        if self.step_count == 0:
            for group in self.param_groups:
                kind = group["kind"]
                if kind == "wte_soap":
                    for p in group["params"]:
                        p.mul_(self.wte_init_scale)
                elif kind == "wpe":
                    for p in group["params"]:
                        p.mul_(self.wpe_init_scale)
                elif kind == "muon_proj":
                    for p in group["params"]:
                        p.mul_(self.proj_init_scale)
                elif kind == "muon_mlp_down":
                    for p in group["params"]:
                        p.mul_(self.mlp_down_init_scale)
                elif kind == "bias":
                    for p in group["params"]:
                        p.zero_()
            self.step_count = 1
            return loss

        t = self.step_count
        progress = self._progress()
        lr_mult = self._lr_mult(progress)
        warmup_mom = 0.85 + 0.10 * min(1.0, t / 100.0)
        if progress > 0.75:
            cool_frac = (progress - 0.75) / 0.25
            muon_mom = warmup_mom * (1.0 - cool_frac) + 0.85 * cool_frac
        else:
            muon_mom = warmup_mom

        for group in self.param_groups:
            kind = group["kind"]
            lr = group["base_lr"] * lr_mult
            group["lr"] = lr
            wd = group["weight_decay"]

            if kind.startswith("muon_"):
                params = [p for p in group["params"] if p.grad is not None]
                if not params:
                    continue
                grads = [p.grad for p in params]
                bufs = []
                for p in params:
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    bufs.append(st["momentum_buffer"])

                torch._foreach_lerp_(bufs, grads, 1.0 - muon_mom)
                updates = torch._foreach_lerp(grads, bufs, muon_mom)

                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)

                if kind == "muon_qkv":
                    d = params[0].size(1)
                    stacked = torch.cat([u.view(3, d, d) for u in updates], dim=0)
                    orth = _ns5_batched(stacked, steps=5)
                    orth = _normuon_normalize(orth, self.state[params[0]])
                    orth_chunks = orth.view(len(params), 3 * d, d)
                    for p, o in zip(params, orth_chunks):
                        p.add_(o.to(dtype=p.dtype), alpha=-lr)
                elif kind in ("muon_proj", "muon_mlp_up", "muon_mlp_down"):
                    stacked = torch.stack(updates, dim=0)
                    orth = _ns5_batched(stacked, steps=5)
                    orth = _normuon_normalize(orth, self.state[params[0]])
                    scale = math.sqrt(max(1.0, params[0].size(0) / params[0].size(1)))
                    step_alpha = -lr * scale
                    for p, o in zip(params, orth):
                        p.add_(o.to(dtype=p.dtype), alpha=step_alpha)
                else:
                    for p, u in zip(params, updates):
                        o = _ns5_batched(u.unsqueeze(0), steps=5)
                        o = _normuon_normalize(o, self.state[p]).squeeze(0)
                        scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                        p.add_(o.to(dtype=p.dtype), alpha=-lr * scale)

            elif kind == "wte_soap":
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    d = p.size(1)
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                        st["R"] = torch.zeros((d, d), device=p.device, dtype=torch.float64)
                        st["eye"] = torch.eye(d, device=p.device, dtype=torch.float64) * 1e-12
                        st["Q"] = None

                    g_d = g.double()
                    st["R"].mul_(beta2).addmm_(g_d.T, g_d, beta=1.0, alpha=1.0 - beta2)
                    if st["Q"] is None or t % 10 == 1:
                        _, q_d = torch.linalg.eigh(st["R"] + st["eye"])
                        st["Q"] = q_d.float()
                    Q = st["Q"]

                    st["m"].lerp_(g, 1.0 - beta1)
                    g_rot = g @ Q
                    m_rot = st["m"] @ Q
                    st["v"].mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    denom = (st["v"].sqrt() / math.sqrt(bc2)).add_(eps)
                    u_rot = (m_rot / bc1) / denom
                    p.add_((u_rot @ Q.T).to(dtype=p.dtype), alpha=-lr)

            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                params = []
                grads = []
                exp_avgs = []
                exp_avg_sqs = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    params.append(p)
                    grads.append(p.grad)
                    st = self.state[p]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    exp_avgs.append(st["exp_avg"])
                    exp_avg_sqs.append(st["exp_avg_sq"])

                if not params:
                    continue

                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)

                torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                step_size = lr / bc1
                denom = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, eps)
                torch._foreach_addcdiv_(params, exp_avgs, denom, value=-step_size)

        ema_beta = min(0.98, (t - 1.0) / (t + 6.0))
        raws = []
        emas = []
        for p in self._all_params:
            st = self.state[p]
            if "raw" not in st:
                st["raw"] = p.clone()
                st["ema"] = p.clone()
            else:
                st["raw"].copy_(p)
            raws.append(st["raw"])
            emas.append(st["ema"])

        if t > 1:
            torch._foreach_lerp_(emas, raws, 1.0 - ema_beta)
            torch._foreach_copy_(self._all_params, emas)
            self._in_eval_weights = True

        self.step_count += 1
        return loss


def optimizer(model):
    return HybridNorMuonSOAP(model, horizon_seconds=1800.0)

LATER CALLS mentioning target: [(174, 'run_command'), (178, 'run_command'), (178, 'read_file')]
