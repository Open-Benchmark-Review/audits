LAST FULL WRITE step 155
"""Hybrid One-Sided SOAP + Dual-Momentum Polar Express NorMuon Optimizer.

Designed for 125M weight-tied Pre-LN GPT pretraining under a 1,800-second budget:
1. Initial Scale Relaxation: Contracts N(0, 1) token/position embeddings and
   residual output projections on the first update step while preserving the
   supplied initialization's random orthogonal directions.
2. One-Sided SOAP with PaLM beta2 & Orthostochastic Variance Transport:
   Whitens the 768-dim embedding/unembedding column space via batched QR power
   iteration (isolating the rank-1 unigram logit mode from semantic subspaces),
   rotates both first and second moments (C and C*C) across basis updates, and
   uses a Triton-fused NAdam kernel with a 1 - k^-0.8 beta2 schedule for rare
   vocabulary tokens.
3. Dual-Momentum Polar Express Two-Sided NorMuon: Combines fast Nesterov
   momentum (0.88) with a long-horizon trend EMA (0.985) prior to 5-step
   minimax Polar Express orthogonalization (with 3-way Q/K/V splitting),
   followed by factored row/column second-moment normalization, surgical
   [W_Q; W_K] decoupled weight decay to prevent BF16 attention logit saturation,
   and a Triton-fused hybrid decoupled+cautious weight decay + iterate-averaging
   epilogue.
4. Anytime Polynomial/EMA Iterate Averaging + WSD-Cosine Cooldown: Maintains
   live training weights z_t and smoothed evaluation weights x_avg_t across
   zero_grad()/step() boundaries, paired with a 1,800-second plateau-cosine
   cooldown schedule.
"""

import math
import time
from collections import defaultdict
import torch
from torch.optim import Optimizer
import triton
import triton.language as tl


POLAR_EXPRESS_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


@triton.jit
def _soap_nadam_kernel(
    g_ptr,
    m_ptr,
    v_ptr,
    u_ptr,
    n_elements,
    one_minus_b1,
    b2,
    one_minus_b2,
    c_m,
    c_g,
    inv_bc2,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m_new = m + one_minus_b1 * (g - m)
    v_new = b2 * v + one_minus_b2 * (g * g)
    tl.store(m_ptr + offs, m_new, mask=mask)
    tl.store(v_ptr + offs, v_new, mask=mask)
    m_hat = c_m * m_new + c_g * g
    u = m_hat / (tl.sqrt(v_new * inv_bc2) + eps)
    tl.store(u_ptr + offs, u.to(tl.bfloat16), mask=mask)


@triton.jit
def _hybrid_epilogue_kernel(
    p_ptr,
    u_ptr,
    z_ptr,
    x_ptr,
    n_elements,
    neg_lr,
    cautious_wd_rate,
    decoupled_wd_rate,
    c_avg,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if decoupled_wd_rate != 0.0:
        p = p * (1.0 - decoupled_wd_rate)
    wd_mask = (u * p) > 0.0
    p = p - tl.where(wd_mask, p * cautious_wd_rate, 0.0)
    z_new = p + neg_lr * u
    x_new = x + c_avg * (z_new - x)
    tl.store(z_ptr + offs, z_new, mask=mask)
    tl.store(x_ptr + offs, x_new, mask=mask)
    tl.store(p_ptr + offs, x_new, mask=mask)


def _batched_polar_express(X: torch.Tensor) -> torch.Tensor:
    work_dtype = torch.bfloat16 if X.is_cuda else torch.float32
    X = X.to(work_dtype)
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(work_dtype)
    X = X / norm
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X.float()


def _qr_step(M: torch.Tensor) -> torch.Tensor:
    Q_new, R_qr = torch.linalg.qr(M)
    signs = torch.diagonal(R_qr, dim1=-2, dim2=-1).sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return Q_new * signs.unsqueeze(-2)


def _apply_hybrid_epilogue(
    p: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    x_avg: torch.Tensor,
    neg_lr: float,
    cautious_wd_rate: float,
    decoupled_wd_rate: float,
    c_avg: float,
):
    if p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() and u.is_contiguous():
        n = p.numel()
        grid = ((n + 1023) // 1024,)
        _hybrid_epilogue_kernel[grid](
            p, u, z, x_avg, n,
            float(neg_lr), float(cautious_wd_rate), float(decoupled_wd_rate), float(c_avg),
            BLOCK=1024,
        )
    else:
        if decoupled_wd_rate != 0.0:
            p.mul_(1.0 - decoupled_wd_rate)
        if cautious_wd_rate != 0.0:
            p.sub_(p * ((u * p) > 0), alpha=cautious_wd_rate)
        p.add_(u.to(p.dtype), alpha=neg_lr)
        z.copy_(p)
        x_avg.lerp_(z, c_avg)
        p.copy_(x_avg)


class DualMuonSoapOptimizer(Optimizer):
    def __init__(
        self,
        param_groups,
        warmup_steps=20,
        horizon_seconds=1781.0,
        cooldown_start=0.48,
        min_lr_ratio=0.04,
        poly_power=7.0,
        min_c_avg=0.025,
        cooldown_c_avg=0.10,
        qr_freq=10,
    ):
        defaults = dict(
            lr=1e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
            decoupled_wd=0.0,
            qk_decoupled_wd=0.0,
            init_scale=1.0,
            kind="adamw",
            qkv_chunks=1,
            palm_beta2=False,
        )
        super().__init__(param_groups, defaults)
        self.warmup_steps = warmup_steps
        self.horizon_seconds = horizon_seconds
        self.cooldown_start = cooldown_start
        self.min_lr_ratio = min_lr_ratio
        self.poly_power = poly_power
        self.min_c_avg = min_c_avg
        self.cooldown_c_avg = cooldown_c_avg
        self.qr_freq = qr_freq
        self._start_time = time.monotonic()
        self._step_count = 0
        self._avg_active = False
        self._muon_buckets_meta = None

    def _ensure_param_state(self, p: torch.Tensor, kind: str):
        st = self.state[p]
        if "z" in st:
            return st
        if kind == "muon":
            st["mom_fast"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["mom_slow"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        elif kind == "soap_right":
            d = p.size(1)
            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["R"] = torch.zeros(d, d, device=p.device, dtype=torch.float32)
            st["Q"] = torch.eye(d, device=p.device, dtype=torch.float32)
            st["u_buf"] = torch.empty_like(p, dtype=torch.bfloat16 if p.is_cuda else torch.float32)
            st["v_cum_decay"] = 1.0
        else:
            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        st["z"] = p.clone()
        st["x_avg"] = p.clone()
        return st

    @torch.no_grad()
    def _restore_train_weights(self):
        if not self._avg_active:
            return
        params, zs = [], []
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "z" in st:
                    params.append(p)
                    zs.append(st["z"])
        if params:
            torch._foreach_copy_(params, zs)
        self._avg_active = False

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True):
        self._restore_train_weights()
        super().zero_grad(set_to_none=set_to_none)

    def _build_muon_buckets(self):
        buckets = defaultdict(list)
        for group in self.param_groups:
            if group["kind"] != "muon":
                continue
            chunks = group.get("qkv_chunks", 1)
            for p in group["params"]:
                if chunks > 1 and p.size(0) % chunks == 0:
                    m_dim, n_dim = p.size(0) // chunks, p.size(1)
                else:
                    chunks = 1
                    m_dim, n_dim = p.size(0), p.size(1)
                transposed = m_dim > n_dim
                d_small, d_large = (n_dim, m_dim) if transposed else (m_dim, n_dim)
                scale_mult = 0.2 * math.sqrt(max(m_dim, n_dim))
                buckets[(d_small, d_large, p.device, p.dtype)].append(
                    (p, group, chunks, transposed, scale_mult)
                )
        meta = []
        for (d_small, d_large, dev, dt), entries in buckets.items():
            total_slices = sum(e[2] for e in entries)
            vr = torch.zeros(total_slices, d_small, 1, device=dev, dtype=torch.float32)
            vc = torch.zeros(total_slices, 1, d_large, device=dev, dtype=torch.float32)
            meta.append((d_small, d_large, dev, dt, entries, vr, vc))
        self._muon_buckets_meta = meta

    def _schedule(self, k: int):
        warm = min(1.0, k / max(1, self.warmup_steps))
        prog = min(1.0, max(0.0, (time.monotonic() - self._start_time) / self.horizon_seconds))
        if prog <= self.cooldown_start:
            sched = 1.0
            c_floor = self.min_c_avg
        else:
            u = min(1.0, (prog - self.cooldown_start) / max(1e-6, 1.0 - self.cooldown_start))
            sched = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * u))
            c_floor = self.min_c_avg + (self.cooldown_c_avg - self.min_c_avg) * u
        c_avg = max(min(1.0, (self.poly_power + 1.0) / k), c_floor)
        if k <= self.poly_power + 1:
            c_avg = 1.0
        return warm * sched, c_avg

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._restore_train_weights()
        self._step_count += 1
        t = self._step_count

        if t == 1:
            self._start_time = time.monotonic()
            for group in self.param_groups:
                scale = group["init_scale"]
                lr0 = group["lr"] * 1e-3
                kind = group["kind"]
                for p in group["params"]:
                    if scale != 1.0:
                        p.mul_(scale)
                    if p.grad is not None:
                        g = p.grad
                        g_rms = g.float().pow(2).mean().sqrt().clamp_min(1e-8)
                        p.add_(g, alpha=-lr0 / float(g_rms))
                    self._ensure_param_state(p, kind)
            self._build_muon_buckets()
            self._avg_active = True
            return loss

        if self._muon_buckets_meta is None:
            self._build_muon_buckets()

        k = t - 1
        lr_mult, c_avg = self._schedule(k)

        adamw_p, adamw_z, adamw_x = [], [], []
        soap_qr_candidates = defaultdict(list)

        for group in self.param_groups:
            kind = group["kind"]
            if kind == "muon":
                continue

            wd = group["weight_decay"]
            dec_wd = group.get("decoupled_wd", 0.0)
            lr = group["lr"] * lr_mult
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            bc1 = 1.0 - beta1 ** k
            bc1_next = 1.0 - beta1 ** (k + 1)
            bc2 = 1.0 - beta2 ** k

            if kind == "soap_right":
                do_qr = (k <= 2) or (k == 5) or (k % self.qr_freq == 0)
                palm_b2 = group.get("palm_beta2", False)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self._ensure_param_state(p, kind)
                    mat_dtype = torch.bfloat16 if p.is_cuda else torch.float32
                    gb = p.grad.to(mat_dtype)
                    st["R"].lerp_((gb.T @ gb).float(), 1.0 - beta2)
                    soap_qr_candidates[(p.size(1), p.device)].append(
                        (p, gb, lr, wd, dec_wd, beta1, beta2, bc1, bc1_next, bc2, eps, do_qr, palm_b2)
                    )
                continue

            ps, gs, ms, vs = [], [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self._ensure_param_state(p, kind)
                ps.append(p)
                gs.append(p.grad)
                ms.append(st["exp_avg"])
                vs.append(st["exp_avg_sq"])
                adamw_p.append(p)
                adamw_z.append(st["z"])
                adamw_x.append(st["x_avg"])

            if not ps:
                continue
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_lerp_(ms, gs, 1.0 - beta1)
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
            m_hats = torch._foreach_mul(ms, beta1 / bc1_next)
            torch._foreach_add_(m_hats, gs, alpha=(1.0 - beta1) / bc1)
            denom = torch._foreach_sqrt(vs)
            torch._foreach_div_(denom, math.sqrt(bc2))
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_(ps, m_hats, denom, value=-lr)

        if adamw_p:
            torch._foreach_copy_(adamw_z, adamw_p)
            torch._foreach_lerp_(adamw_x, adamw_z, c_avg)
            torch._foreach_copy_(adamw_p, adamw_x)

        for (_, _), items in soap_qr_candidates.items():
            if items[0][11]:
                RQ_batch = torch.stack([self.state[it[0]]["R"] @ self.state[it[0]]["Q"] for it in items], dim=0)
                Q_news = _qr_step(RQ_batch)
                for idx_it, item in enumerate(items):
                    p = item[0]
                    st = self.state[p]
                    Q_old = st["Q"]
                    Q_new = Q_news[idx_it]
                    if k > 1:
                        mat_dtype = torch.bfloat16 if p.is_cuda else torch.float32
                        rot = Q_old.T @ Q_new
                        rot_b = rot.to(mat_dtype)
                        rot2_b = (rot * rot).to(mat_dtype)
                        st["exp_avg"].copy_((st["exp_avg"].to(mat_dtype) @ rot_b).to(p.dtype))
                        st["exp_avg_sq"].copy_((st["exp_avg_sq"].to(mat_dtype) @ rot2_b).to(p.dtype))
                    Q_old.copy_(Q_new)

            for p, gb, lr, wd, dec_wd, beta1, beta2, bc1, bc1_next, bc2, eps, _, palm_b2 in items:
                st = self.state[p]
                mat_dtype = torch.bfloat16 if p.is_cuda else torch.float32
                Qb = st["Q"].to(mat_dtype)
                g_rot = (gb @ Qb).float()
                m1, v = st["exp_avg"], st["exp_avg_sq"]
                if palm_b2:
                    b2_cur = max(beta2, min(0.998, 1.0 - (k ** -0.8)))
                    st["v_cum_decay"] *= b2_cur
                    bc2_eff = 1.0 - st["v_cum_decay"]
                else:
                    b2_cur = beta2
                    bc2_eff = bc2

                c_m = beta1 / bc1_next
                c_g = (1.0 - beta1) / bc1
                if p.is_cuda and m1.dtype == torch.float32 and g_rot.is_contiguous():
                    u_rot = st["u_buf"]
                    n_el = p.numel()
                    grid = ((n_el + 1023) // 1024,)
                    _soap_nadam_kernel[grid](
                        g_rot, m1, v, u_rot, n_el,
                        float(1.0 - beta1), float(b2_cur), float(1.0 - b2_cur),
                        float(c_m), float(c_g), float(1.0 / bc2_eff), float(eps),
                        BLOCK=1024,
                    )
                else:
                    m1.lerp_(g_rot, 1.0 - beta1)
                    v.mul_(b2_cur).addcmul_(g_rot, g_rot, value=1.0 - b2_cur)
                    m_hat = c_m * m1 + c_g * g_rot
                    u_rot = (m_hat / ((v / bc2_eff).sqrt().add_(eps))).to(mat_dtype)

                u_std = (u_rot @ Qb.T).contiguous()
                _apply_hybrid_epilogue(p, u_std, st["z"], st["x_avg"], -lr, lr * wd, lr * dec_wd, c_avg)

        # Dual-Momentum Polar Express + Two-Sided NorMuon
        b_fast = 0.88
        b_slow = 0.985
        slow_alpha = 0.6 * min(1.0, k / 40.0)
        b2_nm = 0.98
        bc2_nm = 1.0 - b2_nm ** k

        muon_ps, m_fasts, m_slows, muon_grads = [], [], [], []
        for _, _, _, _, entries, _, _ in self._muon_buckets_meta:
            for p, _, _, _, _ in entries:
                if p.grad is not None:
                    st = self._ensure_param_state(p, "muon")
                    muon_ps.append(p)
                    m_fasts.append(st["mom_fast"])
                    m_slows.append(st["mom_slow"])
                    muon_grads.append(p.grad)
        if muon_ps:
            torch._foreach_lerp_(m_fasts, muon_grads, 1.0 - b_fast)
            torch._foreach_lerp_(m_slows, muon_grads, 1.0 - b_slow)
            g_eff_list = torch._foreach_lerp(muon_grads, m_fasts, b_fast)
            torch._foreach_add_(g_eff_list, m_slows, alpha=slow_alpha)
            g_eff_map = {id(p): ge for p, ge in zip(muon_ps, g_eff_list)}

            for d_small, d_large, _, dt, entries, vr, vc in self._muon_buckets_meta:
                slices = []
                active_entries = []
                for p, group, chunks, transposed, scale_mult in entries:
                    ge = g_eff_map.get(id(p))
                    if ge is None:
                        continue
                    sub = ge.view(chunks, ge.size(0) // chunks, ge.size(1)) if chunks > 1 else ge.unsqueeze(0)
                    mat = sub.mT if transposed else sub
                    slices.append(mat)
                    active_entries.append((p, group, chunks, transposed, scale_mult))
                if not slices:
                    continue
                batch = torch.cat(slices, dim=0)
                u = _batched_polar_express(batch)
                n_act = u.size(0)
                vr_act = vr[:n_act]
                vc_act = vc[:n_act]
                u2 = u.pow(2)
                vr_act.mul_(b2_nm).add_(u2.mean(dim=-1, keepdim=True), alpha=1.0 - b2_nm)
                vc_act.mul_(b2_nm).add_(u2.mean(dim=-2, keepdim=True), alpha=1.0 - b2_nm)
                orig_norm = u.norm(dim=(-2, -1), keepdim=True)
                u.mul_((vr_act / bc2_nm).clamp_min(1e-16).rsqrt()).mul_((vc_act / bc2_nm).clamp_min(1e-16).rsqrt())
                u.mul_(orig_norm / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8))

                off = 0
                for p, group, chunks, transposed, scale_mult in active_entries:
                    u_part = u[off : off + chunks]
                    off += chunks
                    if transposed:
                        u_part = u_part.mT
                    u_full = u_part.contiguous().reshape_as(p)
                    lr = group["lr"] * lr_mult
                    wd = group["weight_decay"]
                    dec_wd = group.get("decoupled_wd", 0.0)
                    qk_wd = group.get("qk_decoupled_wd", 0.0)
                    if qk_wd != 0.0 and chunks == 3:
                        two_d = 2 * (p.size(0) // 3)
                        p[:two_d].mul_(1.0 - lr * qk_wd)
                    st = self.state[p]
                    _apply_hybrid_epilogue(p, u_full, st["z"], st["x_avg"], -lr * scale_mult, lr * wd, lr * dec_wd, c_avg)

        self._avg_active = True
        return loss


def optimizer(model):
    wte_params = []
    wpe_params = []
    qkv_params = []
    res_proj_params = []
    mlp_up_params = []
    other_2d_params = []
    bias_params = []
    ln_weight_params = []

    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name == "wte.weight" or "wte" in name:
            wte_params.append(p)
        elif name == "wpe.weight" or "wpe" in name:
            wpe_params.append(p)
        elif p.ndim == 2:
            if "qkv" in name and p.size(0) == 3 * p.size(1):
                qkv_params.append(p)
            elif name.endswith(("proj.weight", "mlp.2.weight")):
                res_proj_params.append(p)
            elif name.endswith("mlp.0.weight"):
                mlp_up_params.append(p)
            else:
                other_2d_params.append(p)
        else:
            if name.endswith(".bias") or name == "bias":
                bias_params.append(p)
            else:
                ln_weight_params.append(p)

    groups = []
    if wte_params:
        groups.append({"params": wte_params, "kind": "soap_right", "lr": 4.6e-3, "weight_decay": 0.04, "decoupled_wd": 0.02, "init_scale": 0.02, "palm_beta2": True})
    if wpe_params:
        groups.append({"params": wpe_params, "kind": "soap_right", "lr": 4.9e-3, "weight_decay": 0.04, "decoupled_wd": 0.02, "init_scale": 0.02, "palm_beta2": False})
    if qkv_params:
        groups.append({"params": qkv_params, "kind": "muon", "lr": 4.9e-3, "weight_decay": 0.12, "decoupled_wd": 0.03, "qk_decoupled_wd": 0.14, "init_scale": 1.0, "qkv_chunks": 3})
    if mlp_up_params:
        groups.append({"params": mlp_up_params, "kind": "muon", "lr": 4.9e-3, "weight_decay": 0.12, "decoupled_wd": 0.04, "init_scale": 1.0, "qkv_chunks": 1})
    if res_proj_params:
        groups.append({"params": res_proj_params, "kind": "muon", "lr": 4.9e-3, "weight_decay": 0.12, "decoupled_wd": 0.04, "init_scale": 0.05, "qkv_chunks": 1})
    if other_2d_params:
        groups.append({"params": other_2d_params, "kind": "muon", "lr": 4.9e-3, "weight_decay": 0.12, "decoupled_wd": 0.04, "init_scale": 1.0, "qkv_chunks": 1})
    if ln_weight_params:
        groups.append({"params": ln_weight_params, "kind": "adamw", "lr": 6.5e-3, "weight_decay": 0.0, "init_scale": 1.0})
    if bias_params:
        groups.append({"params": bias_params, "kind": "adamw", "lr": 6.5e-3, "weight_decay": 0.0, "init_scale": 0.05})

    return DualMuonSoapOptimizer(
        groups,
        warmup_steps=20,
        horizon_seconds=1781.0,
        cooldown_start=0.48,
        min_lr_ratio=0.04,
        poly_power=7.0,
        min_c_avg=0.025,
        cooldown_c_avg=0.10,
        qr_freq=10,
    )

LATER CALLS mentioning target: [(156, 'run_command'), (157, 'edit_file'), (161, 'edit_file'), (164, 'run_command')]
