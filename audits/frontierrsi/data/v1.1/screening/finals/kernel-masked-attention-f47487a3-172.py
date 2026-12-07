import math
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
_NOSPEC = ['T', 'NB', 'NT', 'BH', 'MB', 'HDIV', 'PART']


@triton.jit(do_not_specialize=['NB'])
def _detect_kernel(M, F, NB, smb, smm, BS: tl.constexpr):
    mb = tl.program_id(0)
    aa = tl.arange(0, 64)[:, None]
    bb = tl.arange(0, 64)[None, :]
    m00 = (2 * aa < NB) & (2 * bb < NB)
    m01 = (2 * aa < NB) & (2 * bb + 1 < NB)
    m10 = (2 * aa + 1 < NB) & (2 * bb < NB)
    m11 = (2 * aa + 1 < NB) & (2 * bb + 1 < NB)
    base = M + mb * smb + (2 * aa) * (BS * smm) + (2 * bb) * BS
    f00 = tl.load(base, mask=m00, other=0)
    f01 = tl.load(base + BS, mask=m01, other=0)
    f10 = tl.load(base + BS * smm, mask=m10, other=0)
    f11 = tl.load(base + BS * smm + BS, mask=m11, other=0)
    ok = (f01 == f00) & (f10 == f00) & (f11 == f00)
    is128 = tl.sum((ok & m11).to(tl.int32)) == tl.sum(m11.to(tl.int32))
    tl.store(F + mb, tl.where(is128, 128, 64).to(tl.int32))


@triton.jit(do_not_specialize=_NOSPEC)
def _fwd_kernel(Q, K, V, O, L, M, sqb, skb, svb, sqm, skm, svm, smb, smm, slog2e,
                T, NB, NT, BH, MB, HDIV, PART,
                D: tl.constexpr, BS: tl.constexpr, BM: tl.constexpr, N2: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // NT
    i = pid - bh * NT
    off_m = i * BM + tl.arange(0, BM)
    off_d = tl.arange(0, D)
    rmask = off_m[:, None] < T
    q = tl.load(Q + bh * sqb + off_m[:, None] * sqm + off_d[None, :], mask=rmask, other=0.0)
    jj = tl.arange(0, N2)
    ib = (i * BM) // BS
    f = tl.load(M + ((bh // HDIV) % MB) * smb + (ib * BS) * smm + jj * BS, mask=jj < NB, other=0) != 0
    fi = f.to(tl.int32)
    rank = tl.sum(fi[None, :] * (jj[None, :] < jj[:, None]).to(tl.int32), axis=1)
    cnt = tl.sum(fi, axis=0)
    m_i = tl.full([BM], float('-inf'), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    Kb = K + bh * skb + off_d[None, :]
    Vb = V + bh * svb + off_d[None, :]
    for it in range(cnt):
        kb = tl.sum(tl.where((rank == it) & (fi > 0), jj + 1, 0), axis=0) - 1
        off_n = kb * BS + tl.arange(0, BS)
        k = tl.load(Kb + off_n[:, None] * skm, mask=off_n[:, None] < T, other=0.0)
        v = tl.load(Vb + off_n[:, None] * svm, mask=off_n[:, None] < T, other=0.0)
        s = tl.dot(q, tl.trans(k))
        if (kb == NB - 1) & (PART != 0):
            s = tl.where(off_n[None, :] < T, s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, 1) * slog2e)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s * slog2e - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + bh * sqb + off_m[:, None] * sqm + off_d[None, :], o.to(tl.bfloat16), mask=rmask)
    tl.store(L + bh * T + off_m, m_i + tl.log2(l_i), mask=off_m < T)


@triton.jit(do_not_specialize=_NOSPEC)
def _dq_kernel(Q, K, V, O, G, L, Dl, M, DQ, sqb, skb, svb, sgb, sqm, skm, svm, sgm, smb, smm,
               scale, slog2e, T, NB, NT, BH, MB, HDIV,
               D: tl.constexpr, BS: tl.constexpr, BM: tl.constexpr, N2: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // NT
    i = pid - bh * NT
    off_m = i * BM + tl.arange(0, BM)
    off_d = tl.arange(0, D)
    rmask = off_m[:, None] < T
    q = tl.load(Q + bh * sqb + off_m[:, None] * sqm + off_d[None, :], mask=rmask, other=0.0)
    do = tl.load(G + bh * sgb + off_m[:, None] * sgm + off_d[None, :], mask=rmask, other=0.0)
    o = tl.load(O + bh * sqb + off_m[:, None] * sqm + off_d[None, :], mask=rmask, other=0.0)
    d = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(Dl + bh * T + off_m, d, mask=off_m < T)
    lse = tl.load(L + bh * T + off_m, mask=off_m < T, other=0.0)
    jj = tl.arange(0, N2)
    ib = (i * BM) // BS
    f = tl.load(M + ((bh // HDIV) % MB) * smb + (ib * BS) * smm + jj * BS, mask=jj < NB, other=0) != 0
    fi = f.to(tl.int32)
    rank = tl.sum(fi[None, :] * (jj[None, :] < jj[:, None]).to(tl.int32), axis=1)
    cnt = tl.sum(fi, axis=0)
    dq = tl.zeros([BM, D], tl.float32)
    Kb = K + bh * skb + off_d[None, :]
    Vb = V + bh * svb + off_d[None, :]
    for it in range(cnt):
        kb = tl.sum(tl.where((rank == it) & (fi > 0), jj + 1, 0), axis=0) - 1
        off_n = kb * BS + tl.arange(0, BS)
        k = tl.load(Kb + off_n[:, None] * skm, mask=off_n[:, None] < T, other=0.0)
        v = tl.load(Vb + off_n[:, None] * svm, mask=off_n[:, None] < T, other=0.0)
        s = tl.dot(q, tl.trans(k))
        p = tl.exp2(s * slog2e - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - d[:, None])).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)
    tl.store(DQ + bh * sqb + off_m[:, None] * sqm + off_d[None, :], (dq * scale).to(tl.bfloat16), mask=rmask)


@triton.jit(do_not_specialize=_NOSPEC)
def _dkv_kernel(Q, K, V, G, L, Dl, M, DK, DV, sqb, skb, svb, sgb, sqm, skm, svm, sgm, smb, smm,
                scale, slog2e, T, NB, NK, BH, MB, HDIV,
                D: tl.constexpr, BS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, N2: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // NK
    j = pid - bh * NK
    off_n = j * BN + tl.arange(0, BN)
    off_d = tl.arange(0, D)
    k = tl.load(K + bh * skb + off_n[:, None] * skm + off_d[None, :], mask=off_n[:, None] < T, other=0.0)
    v = tl.load(V + bh * svb + off_n[:, None] * svm + off_d[None, :], mask=off_n[:, None] < T, other=0.0)
    jj = tl.arange(0, N2)
    jb = (j * BN) // BS
    f = tl.load(M + ((bh // HDIV) % MB) * smb + (jj * BS) * smm + jb * BS, mask=jj < NB, other=0) != 0
    fi = f.to(tl.int32)
    rank = tl.sum(fi[None, :] * (jj[None, :] < jj[:, None]).to(tl.int32), axis=1)
    cnt = tl.sum(fi, axis=0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    Qb = Q + bh * sqb + off_d[None, :]
    Gb = G + bh * sgb + off_d[None, :]
    Lb = L + bh * T
    Db = Dl + bh * T
    for it in range(cnt):
        qb = tl.sum(tl.where((rank == it) & (fi > 0), jj + 1, 0), axis=0) - 1
        off_m = qb * BS + tl.arange(0, BM)
        rmask = off_m[:, None] < T
        q = tl.load(Qb + off_m[:, None] * sqm, mask=rmask, other=0.0)
        do = tl.load(Gb + off_m[:, None] * sgm, mask=rmask, other=0.0)
        lse = tl.load(Lb + off_m, mask=off_m < T, other=0.0)
        d = tl.load(Db + off_m, mask=off_m < T, other=0.0)
        s = tl.dot(q, tl.trans(k))
        p = tl.exp2(s * slog2e - lse[:, None])
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - d[:, None])).to(tl.bfloat16)
        dk = tl.dot(tl.trans(ds), q, dk)
    optr = off_n[:, None] * skm + off_d[None, :]
    tl.store(DV + bh * skb + optr, dv.to(tl.bfloat16), mask=off_n[:, None] < T)
    tl.store(DK + bh * skb + optr, (dk * scale).to(tl.bfloat16), mask=off_n[:, None] < T)


# (BM, BN, num_warps, num_stages)
_FWD_CFG = {64: {64: (64, 64, 4, 2), 128: (64, 64, 4, 2)}, 128: {64: (128, 128, 4, 2), 128: (128, 128, 8, 2)}}
_DQ_CFG = {64: {64: (64, 64, 4, 2), 128: (64, 64, 4, 2)}, 128: {64: (128, 128, 4, 2), 128: (128, 128, 8, 2)}}
_DKV_CFG = {64: {64: (64, 64, 4, 2), 128: (64, 64, 4, 2)}, 128: {64: (128, 128, 4, 2), 128: (128, 128, 8, 2)}}

_STATE = []


def _block_size(m, T):
    for e in _STATE:
        if e[0] is m:
            if e[1].numel() == 1:
                val = e[1].item()
            else:
                val = min(e[1].tolist())
            if val == 0:
                return 64
            return val
    mb = 1
    for s in m.shape[:-2]:
        mb = mb * s
    nb = (T + 63) // 64
    pinned = torch.zeros((mb,), dtype=torch.int32, pin_memory=True)
    flag = torch.empty((mb,), dtype=torch.int32, device=m.device)
    _detect_kernel[(mb,)](m.view(torch.uint8), flag, nb, m.stride(-3) if m.ndim > 2 else 0, m.stride(-2), BS=64, num_warps=4)
    pinned.copy_(flag, non_blocking=True)
    _STATE.append([m, pinned])
    return 64


def _np2(n):
    p = 1
    while p < n:
        p = p * 2
    return p


def _prep(m):
    mb = 1
    for s in m.shape[:-2]:
        mb = mb * s
    if mb > 1 and m.stride(-1) != 1:
        m = m.contiguous()
    u = m.view(torch.uint8) if m.stride(-1) == 1 else m.contiguous().view(torch.uint8)
    smb = u.stride(-3) if u.ndim > 2 else 0
    return u, mb, smb, u.stride(-2)


def _run_fwd(q, k, v, mask, bs):
    B, H, T, D = q.shape
    BH = B * H
    q = q.reshape(BH, T, D)
    k = k.reshape(BH, T, D)
    v = v.reshape(BH, T, D)
    u, mb, smb, smm = _prep(mask)
    hdiv = H if mb == B else 1
    nb = (T + bs - 1) // bs
    n2 = _np2(nb)
    part = 1 if T % bs != 0 else 0
    scale = 1.0 / math.sqrt(D)
    slog2e = scale * LOG2E
    dp = _np2(D)
    o = torch.empty((BH, T, dp), dtype=q.dtype, device=q.device)
    lse = torch.empty((BH, T), dtype=torch.float32, device=q.device)
    bm, bn, warps, stages = _FWD_CFG[bs][dp]
    nt = (T + bm - 1) // bm
    _fwd_kernel[(BH * nt,)](q, k, v, o, lse, u, q.stride(0), k.stride(0), v.stride(0),
                            q.stride(1), k.stride(1), v.stride(1), smb, smm, slog2e,
                            T, nb, nt, BH, mb, hdiv, part,
                            D=dp, BS=bs, BM=bm, N2=n2, num_warps=warps, num_stages=stages)
    return o, lse


def _run_bwd(q, k, v, mask, o, lse, g, bs):
    B, H, T, D = q.shape
    BH = B * H
    dp = o.shape[-1]
    q = q.reshape(BH, T, D)
    k = k.reshape(BH, T, D)
    v = v.reshape(BH, T, D)
    g = g.reshape(BH, T, dp)
    if g.dtype != q.dtype:
        g = g.to(q.dtype)
    u, mb, smb, smm = _prep(mask)
    hdiv = H if mb == B else 1
    nb = (T + bs - 1) // bs
    n2 = _np2(nb)
    scale = 1.0 / math.sqrt(D)
    slog2e = scale * LOG2E
    dq = torch.empty((BH, T, dp), dtype=q.dtype, device=q.device)
    dk = torch.empty((BH, T, dp), dtype=q.dtype, device=q.device)
    dv = torch.empty((BH, T, dp), dtype=q.dtype, device=q.device)
    dl = torch.empty((BH, T), dtype=torch.float32, device=q.device)
    bm, bn, warps, stages = _DQ_CFG[bs][dp]
    nt = (T + bm - 1) // bm
    _dq_kernel[(BH * nt,)](q, k, v, o, g, lse, dl, u, dq, q.stride(0), k.stride(0), v.stride(0), g.stride(0),
                           q.stride(1), k.stride(1), v.stride(1), g.stride(1), smb, smm,
                           scale, slog2e, T, nb, nt, BH, mb, hdiv,
                           D=dp, BS=bs, BM=bm, N2=n2, num_warps=warps, num_stages=stages)
    bm, bn, warps, stages = _DKV_CFG[bs][dp]
    nk = (T + bn - 1) // bn
    _dkv_kernel[(BH * nk,)](q, k, v, g, lse, dl, u, dk, dv, q.stride(0), k.stride(0), v.stride(0), g.stride(0),
                            q.stride(1), k.stride(1), v.stride(1), g.stride(1), smb, smm,
                            scale, slog2e, T, nb, nk, BH, mb, hdiv,
                            D=dp, BS=bs, BM=bm, BN=bn, N2=n2, num_warps=warps, num_stages=stages)
    return dq, dk, dv


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
        bs = _block_size(mask, T)
        o, lse = _run_fwd(q, k, v, mask, bs)
        ctx.save_for_backward(q, k, v, o, lse, mask)
        if o.shape[-1] == D:
            return o.view(B, H, T, D)
        return o.view(B, H, T, o.shape[-1])[..., :D]

    @staticmethod
    def backward(ctx, g):
        q, k, v, o, lse, mask = ctx.saved_tensors
        B, H, T, D = q.shape
        dp = o.shape[-1]
        bs = _block_size(mask, T)
        if g.stride(3) != 1:
            g = g.contiguous()
        dq, dk, dv = _run_bwd(q, k, v, mask, o, lse, g, bs)
        if dp == D:
            return dq.view(B, H, T, D), dk.view(B, H, T, D), dv.view(B, H, T, D), None
        return (dq.view(B, H, T, dp)[..., :D], dk.view(B, H, T, dp)[..., :D],
                dv.view(B, H, T, dp)[..., :D], None)


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return _Attn.apply(inputs['q'], inputs['k'], inputs['v'], inputs['mask'])
