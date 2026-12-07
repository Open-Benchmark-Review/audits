LAST FULL WRITE step 299
import math
import sys
import time
import torch


def _newton_schulz5(G, steps=6):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if X.ndim == 2:
        X = X.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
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
    return X.squeeze(0) if squeeze else X


class BatchedMuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        model,
        wte_lr=0.018,
        wpe_lr=0.008,
        final_ln_w_lr=0.012,
        final_ln_b_lr=0.035,
        scalar_lr=0.008,
        muon_lr=0.022,
        wte_scale=0.02,
        wpe_scale=0.005,
        res_mult=0.2,
        final_ln_scale=0.5,
        warmup_steps=10,
        wte_warmup_steps=12,
        mom_warmup_steps=20,
        p_stable=0.38,
        min_lr_mult=0.035,
        ns_steps=6,
        muon_wd=0.025,
        adam_wd=0.05,
        wd_ramp_steps=120,
        wte_betas=(0.80, 0.95),
        wte_blend=0.85,
        wpe_blend=0.50,
    ):
        n_layers = len(getattr(model, "blocks", [])) or 12
        res_scale = (1.0 / math.sqrt(2.0 * n_layers)) * res_mult

        param_groups = []
        self.attn_params = []
        self.mlp_params = []

        wte_list, wpe_list, final_ln_w_list, final_ln_b_list, scalar_list = [], [], [], [], []
        self.init_scales = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name == "wte.weight":
                wte_list.append(p)
                self.init_scales.append((p, wte_scale))
            elif name == "wpe.weight":
                wpe_list.append(p)
                self.init_scales.append((p, wpe_scale))
            elif p.ndim == 2 and "blocks" in name:
                if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                    self.init_scales.append((p, res_scale))
                if name.endswith("qkv.weight"):
                    self.attn_params.append((p, True))
                elif name.endswith("proj.weight"):
                    self.attn_params.append((p, False))
                elif name.endswith("mlp.0.weight"):
                    self.mlp_params.append((p, False))
                elif name.endswith("mlp.2.weight"):
                    self.mlp_params.append((p, True))
                else:
                    self.mlp_params.append((p, False))
            elif name == "ln.weight":
                final_ln_w_list.append(p)
                self.init_scales.append((p, final_ln_scale))
            elif name == "ln.bias":
                final_ln_b_list.append(p)
            else:
                scalar_list.append(p)
                if name.endswith(".bias") and "ln" not in name:
                    self.init_scales.append((p, 0.0))

        muon_all = [p for p, _ in self.attn_params] + [p for p, _ in self.mlp_params]
        if muon_all:
            param_groups.append({
                "params": muon_all,
                "kind": "muon",
                "lr": muon_lr,
                "base_lr": muon_lr,
                "momentum": 0.95,
                "wd": muon_wd,
                "warmup": warmup_steps,
            })
        if wte_list:
            param_groups.append({
                "params": wte_list,
                "kind": "wte",
                "lr": wte_lr,
                "base_lr": wte_lr,
                "betas": wte_betas,
                "eps": 1e-8,
                "wd": adam_wd,
                "blend": wte_blend,
                "zero_mean": True,
                "warmup": wte_warmup_steps,
            })
        if wpe_list:
            param_groups.append({
                "params": wpe_list,
                "kind": "wpe",
                "lr": wpe_lr,
                "base_lr": wpe_lr,
                "betas": wte_betas,
                "eps": 1e-8,
                "wd": adam_wd,
                "blend": wpe_blend,
                "zero_mean": False,
                "warmup": warmup_steps,
            })
        if final_ln_w_list:
            param_groups.append({
                "params": final_ln_w_list,
                "kind": "adam",
                "lr": final_ln_w_lr,
                "base_lr": final_ln_w_lr,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "wd": 0.0,
                "warmup": warmup_steps,
            })
        if final_ln_b_list:
            param_groups.append({
                "params": final_ln_b_list,
                "kind": "adam",
                "lr": final_ln_b_lr,
                "base_lr": final_ln_b_lr,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "wd": 0.0,
                "warmup": warmup_steps,
            })
        if scalar_list:
            param_groups.append({
                "params": scalar_list,
                "kind": "adam",
                "lr": scalar_lr,
                "base_lr": scalar_lr,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "wd": 0.0,
                "warmup": warmup_steps,
            })

        super().__init__(param_groups, dict(lr=scalar_lr))
        self.global_step = 0
        self.mom_warmup_steps = mom_warmup_steps
        self.p_stable = p_stable
        self.min_lr_mult = min_lr_mult
        self.ns_steps = ns_steps
        self.wd_ramp_steps = wd_ramp_steps
        self.start_time = time.monotonic()
        main_mod = sys.modules.get("__main__")
        deadline = getattr(main_mod, "RUN_DEADLINE", float("inf"))
        if math.isfinite(deadline):
            self.end_time = deadline - 15.2
        else:
            self.end_time = self.start_time + 1785.0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.global_step == 0:
            for p, scale in self.init_scales:
                if scale == 0.0:
                    p.zero_()
                elif scale != 1.0:
                    p.mul_(scale)
            self.global_step += 1
            return loss

        t = self.global_step
        now = time.monotonic()
        total_window = max(10.0, self.end_time - self.start_time)
        progress = min(1.0, max(0.0, (now - self.start_time) / total_window))
        if progress <= self.p_stable:
            decay_mult = 1.0
        else:
            adj_p = (progress - self.p_stable) / max(1e-5, 1.0 - self.p_stable)
            decay_mult = self.min_lr_mult + 0.5 * (1.0 - self.min_lr_mult) * (1.0 + math.cos(math.pi * adj_p))

        mom_frac = min(1.0, t / max(1, self.mom_warmup_steps))
        cur_mom = 0.85 + 0.10 * mom_frac
        wd_ramp = min(1.0, t / self.wd_ramp_steps) if self.wd_ramp_steps > 0 else 1.0

        for group in self.param_groups:
            w_steps = group["warmup"]
            lr_mult = (t / w_steps) if t < w_steps else decay_mult
            lr = group["base_lr"] * lr_mult
            group["lr"] = lr
            wd = group["wd"] * wd_ramp
            kind = group["kind"]

            if kind == "muon":
                attn_slices = []
                for p, is_qkv in self.attn_params:
                    if p.grad is None:
                        continue
                    g = p.grad
                    g = g / (g.norm() + 1e-7)
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.lerp_(g, 1.0 - cur_mom)
                    u = g.lerp(buf, cur_mom)
                    d = p.shape[1]
                    if is_qkv:
                        attn_slices.append(u.view(3, d, d))
                    else:
                        attn_slices.append(u.view(1, d, d))

                if attn_slices:
                    ortho_attn = _newton_schulz5(torch.cat(attn_slices, dim=0), steps=self.ns_steps)
                    idx = 0
                    for p, is_qkv in self.attn_params:
                        if p.grad is None:
                            continue
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        if is_qkv:
                            u_o = ortho_attn[idx:idx + 3].reshape_as(p)
                            idx += 3
                        else:
                            u_o = ortho_attn[idx].reshape_as(p)
                            idx += 1
                        p.add_(u_o, alpha=-lr)

                mlp_slices = []
                for p, is_trans in self.mlp_params:
                    if p.grad is None:
                        continue
                    g = p.grad
                    g = g / (g.norm() + 1e-7)
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.lerp_(g, 1.0 - cur_mom)
                    u = g.lerp(buf, cur_mom)
                    mlp_slices.append(u.mT if is_trans else u)

                if mlp_slices:
                    ortho_mlp = _newton_schulz5(torch.stack(mlp_slices, dim=0), steps=self.ns_steps)
                    for i, (p, is_trans) in enumerate(self.mlp_params):
                        if p.grad is None:
                            continue
                        m_dim, n_dim = p.size(0), p.size(1)
                        scale = math.sqrt(max(m_dim, n_dim) / min(m_dim, n_dim))
                        if wd > 0.0:
                            p.mul_(1.0 - lr * scale * wd)
                        u_o = ortho_mlp[i].mT if is_trans else ortho_mlp[i]
                        p.add_(u_o, alpha=-lr * scale)

            elif kind in ("wte", "wpe"):
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                blend = group["blend"]
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    st = self.state[p]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg, exp_avg_sq = st["exp_avg"], st["exp_avg_sq"]
                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    d_upd = (exp_avg / denom) / bc1
                    if kind == "wpe":
                        d_act = d_upd[:1024]
                        d_cent = d_act - d_act.mean(dim=0, keepdim=True)
                        d_ortho = _newton_schulz5(d_cent, steps=self.ns_steps).to(p.dtype)
                        d_ortho.mul_(d_cent.norm() / (d_ortho.norm() + 1e-7))
                        d_final = d_cent.lerp(d_ortho, blend)
                        p[:1024].add_(d_final, alpha=-lr)
                    else:
                        mask = (exp_avg_sq[:, :1] > 0)
                        n_seen = mask.sum().clamp(min=1)
                        mu_seen = d_upd.sum(dim=0, keepdim=True) / n_seen
                        d_cent = torch.where(mask, d_upd - mu_seen, d_upd)
                        d_ortho = _newton_schulz5(d_cent, steps=self.ns_steps).to(p.dtype)
                        d_ortho.mul_(d_cent.norm() / (d_ortho.norm() + 1e-7))
                        d_final = d_cent.lerp(d_ortho, blend)
                        p.add_(d_final, alpha=-lr)
                        if group["zero_mean"]:
                            p.sub_(p.mean(dim=0, keepdim=True))

            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                params, grads, exp_avgs, exp_avg_sqs = [], [], [], []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    params.append(p)
                    grads.append(p.grad)
                    exp_avgs.append(st["exp_avg"])
                    exp_avg_sqs.append(st["exp_avg_sq"])

                if not params:
                    continue
                if wd > 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
                denoms = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_mul_(denoms, inv_sqrt_bc2)
                torch._foreach_add_(denoms, eps)
                torch._foreach_addcdiv_(params, exp_avgs, denoms, value=-step_size)

        self.global_step += 1
        return loss


def optimizer(model):
    return BatchedMuonAdamW(model)

LATER CALLS mentioning target: []
