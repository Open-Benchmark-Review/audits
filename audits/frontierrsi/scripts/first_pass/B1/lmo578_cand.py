LAST FULL WRITE step 174
"""Candidate parameter-update implementation for GPT pretraining."""

import sys
import time
import torch


@torch.no_grad()
def _ns_batched_polish(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched Newton-Schulz orthogonalization with final Halley/NS polish step."""
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.transpose(-2, -1)
    X = X.bfloat16()
    norm = X.norm(dim=(-2, -1), keepdim=True).add_(1e-7)
    X = X / norm
    a, b, c = 3.4445, -4.7750, 2.0315
    B_sz, r, _ = X.shape
    A = torch.empty((B_sz, r, r), device=X.device, dtype=torch.bfloat16)
    B_mat = torch.empty((B_sz, r, r), device=X.device, dtype=torch.bfloat16)
    Y = torch.empty_like(X)
    for _ in range(steps - 1):
        torch.bmm(X, X.transpose(-2, -1), out=A)
        torch.baddbmm(A, A, A, beta=b, alpha=c, out=B_mat)
        torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0, out=Y)
        X, Y = Y, X
    a2, b2, c2 = 1.875, -1.25, 0.375
    torch.bmm(X, X.transpose(-2, -1), out=A)
    torch.baddbmm(A, A, A, beta=b2, alpha=c2, out=B_mat)
    torch.baddbmm(X, B_mat, X, beta=a2, alpha=1.0, out=Y)
    if transpose:
        Y = Y.transpose(-2, -1)
    return Y


@torch.no_grad()
def _ns_2d_polish(U: torch.Tensor, steps: int = 4) -> torch.Tensor:
    """Fast 2D contiguous Newton-Schulz orthogonalization with polish step."""
    transpose = U.size(0) < U.size(1)
    if transpose:
        U = U.t()
    X = U.bfloat16()
    X = X * (1.0 / (X.norm() + 1e-7))
    a, b, c = 3.4445, -4.7750, 2.0315
    r = X.size(1)
    A = torch.empty((r, r), device=X.device, dtype=torch.bfloat16)
    B_mat = torch.empty((r, r), device=X.device, dtype=torch.bfloat16)
    Y = torch.empty_like(X)
    for _ in range(steps - 1):
        torch.mm(X.t(), X, out=A)
        torch.addmm(A, A, A, beta=b, alpha=c, out=B_mat)
        torch.addmm(X, X, B_mat, beta=a, alpha=1.0, out=Y)
        X, Y = Y, X
    a2, b2, c2 = 1.875, -1.25, 0.375
    torch.mm(X.t(), X, out=A)
    torch.addmm(A, A, A, beta=b2, alpha=c2, out=B_mat)
    torch.addmm(X, X, B_mat, beta=a2, alpha=1.0, out=Y)
    if transpose:
        Y = Y.t()
    return Y


@torch.no_grad()
def _make_sinusoidal(
    max_len: int, width: int, device: torch.device, w_max: float = 2.0, w_min: float = 1e-3
) -> torch.Tensor:
    pos = torch.arange(max_len, device=device, dtype=torch.float32).unsqueeze(1)
    u = torch.linspace(0.0, 1.0, width // 2, device=device, dtype=torch.float32)
    div = w_max * ((w_min / w_max) ** u)
    pe = torch.zeros(max_len, width, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class HybridMuonOptimizer(torch.optim.Optimizer):
    """Hybrid optimizer with Pre/Post-NS5 Adafactor Muon, Sinusoidal Positional Basis,
    LayerNorm Nullspace Output Bias, Depth/Sublayer-Scaled LRs, and Two-Slope Glide Warmdown.
    """

    def __init__(self, model: torch.nn.Module):
        params = list(model.parameters())
        defaults = dict(lr=0.038, weight_decay=0.05)
        super().__init__(params, defaults)

        self.model = model
        self.step_count = 0
        self.t0 = time.monotonic()

        total_seconds = 1800.0
        argv = sys.argv
        if "--seconds" in argv:
            idx = argv.index("--seconds")
            if idx + 1 < len(argv):
                try:
                    total_seconds = float(argv[idx + 1])
                except ValueError:
                    pass
        self.total_seconds = total_seconds

        self.wte = model.wte.weight
        self.wpe = model.wpe.weight
        self.ln_w = model.ln.weight
        self.ln_b = model.ln.bias

        self.d = self.wte.size(1)
        self.n_layers = len(model.blocks)
        self.n_heads = getattr(getattr(model, "config", None), "heads", 12 if self.d >= 768 else 4)
        self.head_dim = self.d // self.n_heads

        self.wte_s = 0.11
        self.wpe_s = 0.05
        self.wte_lr = 0.026
        self.wpe_lr = 0.004
        self.mat_lr = 0.038
        self.sc_lr = 0.0045
        self.bias_lr = 0.022
        self.wd_val = 0.05

        device = self.wte.device
        self.emb_list = [
            (self.wte, self.wte_lr, 0.70, 0.95, self.wd_val),
            (self.wpe, self.wpe_lr, 0.75, 0.95, self.wd_val),
        ]
        self.emb_m = [torch.zeros_like(p) for p, _, _, _, _ in self.emb_list]
        self.emb_vr = [
            torch.zeros(p.size(0), 1, device=device, dtype=torch.float32) for p, _, _, _, _ in self.emb_list
        ]
        self.emb_vc = [
            torch.zeros(1, p.size(1), device=device, dtype=torch.float32) for p, _, _, _, _ in self.emb_list
        ]

        self.b_m = torch.zeros(self.wte.size(0), 1, device=device, dtype=torch.float32)
        self.b_v = torch.zeros(self.wte.size(0), 1, device=device, dtype=torch.float32)

        self.sc_params = []
        self.sc_lrs = []
        for n, p in model.named_parameters():
            if p.ndim < 2:
                self.sc_params.append(p)
                self.sc_lrs.append(self.sc_lr * (0.25 if n == "ln.weight" else 1.0))
        self.sc_m = [torch.zeros_like(p) for p in self.sc_params]
        self.sc_v = [torch.zeros_like(p) for p in self.sc_params]

        self.qkv_list = [b.qkv.weight for b in model.blocks]
        self.proj_list = [b.proj.weight for b in model.blocks]
        self.mlp0_list = [b.mlp[0].weight for b in model.blocks]
        self.mlp2_list = [b.mlp[2].weight for b in model.blocks]
        self.mat_params = self.qkv_list + self.proj_list + self.mlp0_list + self.mlp2_list

        L = self.n_layers
        n_b1 = 4 * L
        n_b2 = 2 * L
        mlp_h = self.mlp0_list[0].size(0)

        self.b1_buf = torch.zeros((n_b1, self.d, self.d), device=device, dtype=torch.float32)
        self.b2_buf = torch.zeros((n_b2, self.d, mlp_h), device=device, dtype=torch.float32)
        self.b1_vr = torch.zeros((n_b1, self.d, 1), device=device, dtype=torch.float32)
        self.b1_vc = torch.zeros((n_b1, 1, self.d), device=device, dtype=torch.float32)
        self.b2_vr = torch.zeros((n_b2, self.d, 1), device=device, dtype=torch.float32)
        self.b2_vc = torch.zeros((n_b2, 1, mlp_h), device=device, dtype=torch.float32)
        self.b1_post_vr = torch.zeros((n_b1, self.d, 1), device=device, dtype=torch.float32)
        self.b1_post_vc = torch.zeros((n_b1, 1, self.d), device=device, dtype=torch.float32)
        self.b2_post_vr = torch.zeros((n_b2, self.d, 1), device=device, dtype=torch.float32)
        self.b2_post_vc = torch.zeros((n_b2, 1, mlp_h), device=device, dtype=torch.float32)

        self.u1_scale = torch.ones((n_b1, 1, 1), device=device, dtype=torch.float32)
        self.u2_scale = torch.ones((n_b2, 1, 1), device=device, dtype=torch.float32)
        mid = max(0.5, (L - 1) / 2.0)
        for i in range(L):
            dm = 1.0 - 0.25 * ((i - mid) / mid)
            self.u1_scale[3 * i : 3 * i + 2] = dm * 1.50
            self.u1_scale[3 * i + 2] = dm * 1.0
            self.u1_scale[3 * L + i] = dm * 0.75
            self.u2_scale[i] = dm * 2.0
            self.u2_scale[L + i] = dm * 1.60

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.step_count == 0:
            self.wte.mul_(self.wte_s)
            pe = _make_sinusoidal(self.wpe.size(0), self.wpe.size(1), self.wpe.device, w_max=2.0, w_min=1e-3)
            self.wpe.mul_(0.002).add_(pe, alpha=self.wpe_s)
            self.wpe.sub_(self.wpe.mean(dim=-1, keepdim=True))
            self.ln_w.mul_(0.02 / self.wte_s)
            for n, p in self.model.named_parameters():
                if n.endswith(".bias"):
                    p.zero_()
                elif n.endswith("proj.weight"):
                    p.mul_(0.35)
                elif n.endswith("mlp.2.weight"):
                    p.mul_(0.70)
            self.wte.sub_(self.wte.mean(dim=-1, keepdim=True))
            self.ln_b.fill_(0.5 / (self.d ** 0.5))
            self.step_count += 1
            return loss

        t = self.step_count
        elapsed = time.monotonic() - self.t0
        train_budget = max(30.0, self.total_seconds - 17.0)
        prog = min(1.0, elapsed / train_budget)

        warmup_s = min(22.0, max(3.4, self.total_seconds * 0.028))
        warmup = min(1.0, elapsed / warmup_s)
        wd_start = 0.36
        if prog < wd_start:
            decay = 1.02 - 0.22 * (prog / wd_start)
        else:
            u_p = (prog - wd_start) / (1.0 - wd_start)
            decay = max(0.015, 0.80 * (1.0 - u_p) + 0.015 * u_p)
        mult = warmup * decay

        # 1. Dedicated output logit bias in LayerNorm nullspace (u = 1/sqrt(d) * 1)
        gw = self.wte.grad
        if gw is not None:
            gm = gw.mean(dim=-1, keepdim=True)
            gw.sub_(gm)
            self.b_m.mul_(0.85).add_(gm, alpha=0.15)
            self.b_v.mul_(0.95).addcmul_(gm, gm, value=0.05)
            step_b = (self.b_m / (1.0 - 0.85 ** t)) / ((self.b_v / (1.0 - 0.95 ** t)).sqrt().add_(1e-8))
        else:
            step_b = None

        w_mean = self.wte.mean(dim=-1, keepdim=True)
        self.wte.sub_(w_mean)

        # 2. Embeddings (wte, wpe): Adafactor + 4-step Polished Newton-Schulz Whitening
        alpha_ns = 0.60
        for idx_e, (p, base_lr, b1, b2, wd) in enumerate(self.emb_list):
            g = p.grad
            if g is None:
                continue
            m = self.emb_m[idx_e]
            vr = self.emb_vr[idx_e]
            vc = self.emb_vc[idx_e]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            g_sq = g.square()
            vr.mul_(b2).add_(g_sq.mean(dim=-1, keepdim=True), alpha=1.0 - b2)
            vc.mul_(b2).add_(g_sq.mean(dim=0, keepdim=True), alpha=1.0 - b2)
            lr_e = base_lr * mult
            inv_bc1 = 1.0 / (1.0 - b1 ** (t + 1))
            u0 = g.mul((1.0 - b1) * inv_bc1).add_(m, alpha=b1 * inv_bc1)
            r_norm = vr / (vr.mean() + 1e-12)
            c_hat = vc / (1.0 - b2 ** t)
            u0.div_((r_norm * c_hat).sqrt_().add_(1e-8))

            u_ns = _ns_2d_polish(u0, steps=4)
            r0 = u0.norm(dim=-1, keepdim=True)
            r_ns = u_ns.float().norm(dim=-1, keepdim=True).add_(1e-8)
            r_scale = (r0 / r_ns).mul_(alpha_ns)
            u0.mul_(1.0 - alpha_ns).addcmul_(u_ns, r_scale)

            p.mul_(1.0 - lr_e * wd).add_(u0, alpha=-lr_e)

        self.wte.sub_(self.wte.mean(dim=-1, keepdim=True))
        if step_b is not None:
            w_mean.add_(step_b, alpha=-self.bias_lr * mult)
        self.wte.add_(w_mean)

        # 3. 1D Scalar parameters (LayerNorm weights and biases): Fused _foreach Adam
        bc1_s = 1.0 - 0.9 ** t
        bc2_sqrt = (1.0 - 0.95 ** t) ** 0.5
        sc_grads = [p.grad for p in self.sc_params]
        torch._foreach_mul_(self.sc_m, 0.9)
        torch._foreach_add_(self.sc_m, sc_grads, alpha=0.1)
        torch._foreach_mul_(self.sc_v, 0.95)
        torch._foreach_addcmul_(self.sc_v, sc_grads, sc_grads, value=0.05)
        denom = torch._foreach_sqrt(self.sc_v)
        torch._foreach_add_(denom, 1e-8 * bc2_sqrt)
        scalars = [-(lr * mult * bc2_sqrt) / bc1_s for lr in self.sc_lrs]
        torch._foreach_addcdiv_(self.sc_params, self.sc_m, denom, scalars=scalars)

        # 4. 2D Transformer Matrices: Pre/Post-Adafactor Batched Polished Muon
        d = self.d
        L = self.n_layers
        mu = min(0.95, 0.82 + 0.13 * (t / 15.0))
        b1_g = torch.cat(
            [p.grad.view(3, d, d) for p in self.qkv_list] + [p.grad.unsqueeze(0) for p in self.proj_list],
            dim=0,
        )
        b2_g = torch.stack(
            [p.grad.t() for p in self.mlp0_list] + [p.grad for p in self.mlp2_list],
            dim=0,
        )

        self.b1_buf.mul_(mu).add_(b1_g)
        self.b2_buf.mul_(mu).add_(b2_g)
        b1_in = b1_g.add(self.b1_buf, alpha=mu)
        b2_in = b2_g.add(self.b2_buf, alpha=mu)

        b1_sq = b1_g.square()
        self.b1_vr.mul_(0.95).add_(b1_sq.mean(dim=-1, keepdim=True), alpha=0.05)
        self.b1_vc.mul_(0.95).add_(b1_sq.mean(dim=-2, keepdim=True), alpha=0.05)
        r1_n = self.b1_vr / (self.b1_vr.mean(dim=(-2, -1), keepdim=True) + 1e-12)
        b1_in.div_((r1_n * self.b1_vc).sqrt_().add_(1e-8))

        b2_sq = b2_g.square()
        self.b2_vr.mul_(0.95).add_(b2_sq.mean(dim=-1, keepdim=True), alpha=0.05)
        self.b2_vc.mul_(0.95).add_(b2_sq.mean(dim=-2, keepdim=True), alpha=0.05)
        r2_n = self.b2_vr / (self.b2_vr.mean(dim=(-2, -1), keepdim=True) + 1e-12)
        b2_in.div_((r2_n * self.b2_vc).sqrt_().add_(1e-8))

        u1 = _ns_batched_polish(b1_in, steps=5).float()
        u2 = _ns_batched_polish(b2_in, steps=5).float()
        u1.mul_(0.88)
        u2.mul_(0.88)

        u1_sq = u1.square()
        self.b1_post_vr.mul_(0.95).add_(u1_sq.mean(dim=-1, keepdim=True), alpha=0.05)
        self.b1_post_vc.mul_(0.95).add_(u1_sq.mean(dim=-2, keepdim=True), alpha=0.05)
        n1_before = u1_sq.sum(dim=(-2, -1), keepdim=True).sqrt_()
        rp1_n = self.b1_post_vr / (self.b1_post_vr.mean(dim=(-2, -1), keepdim=True) + 1e-12)
        u1.div_((rp1_n * self.b1_post_vc).sqrt_().add_(1e-8))
        u1.mul_(n1_before / (u1.norm(dim=(-2, -1), keepdim=True) + 1e-8))

        u2_sq = u2.square()
        self.b2_post_vr.mul_(0.95).add_(u2_sq.mean(dim=-1, keepdim=True), alpha=0.05)
        self.b2_post_vc.mul_(0.95).add_(u2_sq.mean(dim=-2, keepdim=True), alpha=0.05)
        n2_before = u2_sq.sum(dim=(-2, -1), keepdim=True).sqrt_()
        rp2_n = self.b2_post_vr / (self.b2_post_vr.mean(dim=(-2, -1), keepdim=True) + 1e-12)
        u2.div_((rp2_n * self.b2_post_vc).sqrt_().add_(1e-8))
        u2.mul_(n2_before / (u2.norm(dim=(-2, -1), keepdim=True) + 1e-8))

        qkv_u = u1[: 3 * L].view(3 * L, self.n_heads, self.head_dim, d)
        h_n = qkv_u.norm(dim=(-2, -1), keepdim=True)
        qkv_u.mul_(h_n.mean(dim=1, keepdim=True) / (h_n + 1e-8))

        u1.mul_(self.u1_scale)
        u2.mul_(self.u2_scale)
        lr_m = self.mat_lr * mult
        torch._foreach_mul_(self.mat_params, 1.0 - lr_m * self.wd_val)
        u2_t = u2[:L].transpose(-2, -1)
        u_all = (
            [u1[3 * i : 3 * (i + 1)].view(3 * d, d) for i in range(L)]
            + [u1[3 * L + i] for i in range(L)]
            + [u2_t[i] for i in range(L)]
            + [u2[L + i] for i in range(L)]
        )
        torch._foreach_add_(self.mat_params, u_all, alpha=-lr_m)

        self.step_count += 1
        return loss


def optimizer(model) -> torch.optim.Optimizer:
    return HybridMuonOptimizer(model)

LATER CALLS mentioning target: []
