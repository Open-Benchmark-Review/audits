import math
import torch
import triton
import triton.language as tl


@triton.jit
def _ld_acq(p):
    # Acquire load (gpu scope) of one u32 word; used for device-side flags.
    a = tl.cast(p, tl.int64, bitcast=True)
    return tl.inline_asm_elementwise(
        "ld.acquire.gpu.global.u32 $0, [$1];", constraints="=r,l", args=[a],
        dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _atom_arrive(p):
    # Fetch-add (acquire+release, gpu scope); used for arrival counters.
    a = tl.cast(p, tl.int64, bitcast=True)
    return tl.inline_asm_elementwise(
        "atom.global.acq_rel.gpu.add.u32 $0, [$1], 1;", constraints="=r,l", args=[a],
        dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _tile_update(s, qp, rmask, m_run, z_run, u_run, SCALE: tl.constexpr):
    # Online-softmax accumulation of one [BT, L] state tile.
    sf = s.to(tl.float32)
    score = tl.sum(sf * qp[None, :], 1)
    score = tl.where(rmask, score * SCALE, -1e30)
    m_new = tl.maximum(m_run, tl.max(score, 0))
    w = tl.exp(score - m_new)
    rsc = tl.exp(m_run - m_new)
    z_run = z_run * rsc + tl.sum(w, 0)
    u_run = u_run * rsc + tl.sum(w[:, None] * sf, 0)
    return m_new, z_run, u_run


@triton.jit
def _fused_attn(S, Q, WK, WV, OUT, QP, MS, ZS, OS, SYNC, T, NT,
                L: tl.constexpr, B: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                BB: tl.constexpr, NB: tl.constexpr, BT: tl.constexpr, PP: tl.constexpr,
                LS: tl.constexpr, NC: tl.constexpr, NR: tl.constexpr, LR: tl.constexpr,
                SW: tl.constexpr, NIB: tl.constexpr, SCALE: tl.constexpr):
    """One CTA per (batch, leaf).  grid = B * NB.

    out[b] = softmax(S_b (q_b Wk^T)^T / sqrt(D)) S_b Wv, computed as
    q'_b = q_b Wk^T, u_b = sum_t p_bt s_bt, out_b = u_b Wv / sum_t p_bt.
    """
    pid = tl.program_id(0)
    b = pid // NB
    j = pid % NB

    # ------------------------------------------------------------------
    # Producers: q' = q @ Wk^T for every row, this CTA owning one slice
    # of the latent columns.  Published with a release arrival counter.
    # ------------------------------------------------------------------
    if pid < PP:
        offs_r = tl.arange(0, BB)
        offs_d = tl.arange(0, DP)
        offs_c = pid * LS + tl.arange(0, LS)
        qt = tl.load(Q + offs_r[:, None] * D + offs_d[None, :],
                     mask=(offs_r[:, None] < B) & (offs_d[None, :] < D), other=0.0)
        wk = tl.load(WK + offs_c[:, None] * D + offs_d[None, :],
                     mask=offs_d[None, :] < D, other=0.0)
        qps = tl.dot(qt, tl.trans(wk))
        tl.store(QP + offs_r[:, None] * L + offs_c[None, :], qps,
                 mask=(offs_r[:, None] < B) & (offs_c[None, :] < L))
        _atom_arrive(SYNC)

    # ------------------------------------------------------------------
    # Issue this CTA's first state tile before waiting for q'.
    # ------------------------------------------------------------------
    offs_t = tl.arange(0, BT)
    offs_l = tl.arange(0, L)
    sbase = S + b.to(tl.int64) * T * L
    c = j
    rows = c * BT + offs_t
    s_next = tl.load(sbase + rows[:, None] * L + offs_l[None, :],
                     mask=(rows < T)[:, None] & (c < NT), other=0.0)

    # Wait for q' (tag counts producers).  The q' row is re-read right
    # after every tag read so the last poll already carries valid data.
    tag = _ld_acq(SYNC)
    qp = tl.load(QP + b * L + offs_l, cache_modifier=".cg")
    while tag < PP:
        tag2 = _ld_acq(SYNC)
        qp2 = tl.load(QP + b * L + offs_l, cache_modifier=".cg")
        tag = tag2
        qp = qp2

    # This leaf projects its normalised u onto column slice cc of Wv,
    # using latent rows kc*LR .. (kc+1)*LR.
    cc = j % NC
    kc = (j // NC) % NR
    rperm = kc * LR + (offs_l % LR)
    wcols = cc * SW + tl.arange(0, SW)
    kmask = (offs_l // LR) == kc

    m_run = -1e30
    z_run = 0.0
    u_run = tl.zeros([L], tl.float32)
    o = tl.zeros([SW], tl.float32)
    while c + NB < NT:
        s = s_next
        rmask = rows < T
        c += NB
        rows = c * BT + offs_t
        s_next = tl.load(sbase + rows[:, None] * L + offs_l[None, :],
                         mask=(rows < T)[:, None] & (c < NT), other=0.0)
        m_run, z_run, u_run = _tile_update(s, qp, rmask, m_run, z_run, u_run, SCALE)

    if c < NT:
        # Last tile of this leaf (peeled): the value slice this leaf
        # needs is fetched first and consumed after the softmax update.
        s = s_next
        rmask = rows < T
        wv = tl.load(WV + rperm[:, None] * D + wcols[None, :],
                     mask=wcols[None, :] < D, other=0.0)
        m_run, z_run, u_run = _tile_update(s, qp, rmask, m_run, z_run, u_run, SCALE)

        # --------------------------------------------------------------
        # Leaf projection: o = (u / z) restricted to latent rows of
        # class kc, times Wv[those rows, columns of slice cc].  The
        # hi/lo bf16 split keeps the tensor-core product near fp32
        # accuracy.
        # --------------------------------------------------------------
        uh = u_run * (1.0 / tl.maximum(z_run, 1e-30))
        uh = tl.where(kmask, uh, 0.0)
        r16 = tl.arange(0, 16)
        zb = tl.full([1, 1], 0, tl.bfloat16)
        hi = uh.to(tl.bfloat16)
        a_hi = tl.where(r16[:, None] == 0, hi[None, :], zb)
        acc = tl.dot(a_hi, wv)
        lo = (uh - hi.to(tl.float32)).to(tl.bfloat16)
        a_lo = tl.where(r16[:, None] == 0, lo[None, :], zb)
        acc = tl.dot(a_lo, wv, acc)
        o = tl.sum(tl.where(r16[:, None] == 0, acc, 0.0), 0)

    slot = b * NB + cc * NIB + j // NC
    tl.store(MS + slot, m_run)
    tl.store(ZS + slot, z_run)
    tl.store(OS + slot * SW + tl.arange(0, SW), o)

    # ------------------------------------------------------------------
    # Last leaf of the batch combines everything and writes the output.
    # ------------------------------------------------------------------
    old = _atom_arrive(SYNC + 2 + b)
    if old == NB - 1:
        cidx = tl.arange(0, NC)
        iidx = tl.arange(0, NIB)
        sidx = tl.arange(0, SW)
        ms = tl.load(MS + b * NB + cidx[:, None] * NIB + iidx[None, :], cache_modifier=".cg")
        zs = tl.load(ZS + b * NB + cidx[:, None] * NIB + iidx[None, :], cache_modifier=".cg")
        os_ = tl.load(OS + ((b * NB + cidx[:, None, None] * NIB + iidx[None, :, None]) * SW
                            + sidx[None, None, :]), cache_modifier=".cg")
        mm = tl.max(ms)
        w = tl.exp(ms - mm) * zs
        zz = tl.sum(w)
        res = tl.sum(w[:, :, None] * os_, 1) * (1.0 / zz)
        ocols = cidx[:, None] * SW + sidx[None, :]
        tl.store(OUT + b * D + ocols, res.to(OUT.dtype.element_ty), mask=ocols < D)
        tl.store(SYNC + 2 + b, 0)
        if B == 1:
            tl.store(SYNC, 0)
        else:
            od = _atom_arrive(SYNC + 1)
            if od == B - 1:
                tl.store(SYNC + 1, 0)
                tl.store(SYNC, 0)


def run(inputs, _ws={}):
    q = inputs['q']
    state = inputs['state']
    wk = inputs['key_projection']
    wv = inputs['value_projection']
    b = q.shape[0]
    d = q.shape[2]
    t = state.shape[1]
    l = state.shape[2]
    if state.stride(2) != 1 or state.stride(1) != l or state.stride(0) != t * l:
        state = state.contiguous()
    if q.stride(2) != 1 or q.stride(1) != d or q.stride(0) != d:
        q = q.contiguous()
    if wk.stride(1) != 1 or wk.stride(0) != d:
        wk = wk.contiguous()
    if wv.stride(1) != 1 or wv.stride(0) != d:
        wv = wv.contiguous()

    # Tile / grid shape.  NB is a power of two >= 8 so the combination
    # below splits evenly over column slices.
    bt = 8
    nt = triton.cdiv(t, bt)
    target = 512 if b <= 2 else 1024 // b
    nb = max(8, min(target, nt))
    if nb & (nb - 1):
        nb = triton.next_power_of_2(nb) // 2
    # column slices for the value projection, latent row classes
    nc = min(16, nb)
    dp8 = ((d + 127) // 128) * 128
    sw = dp8 // nc
    nr = min(nb // nc, l // 16)
    lr = l // nr
    nib = nb // nc
    # producers of q': 8 CTAs when the latent split stays >= 16 wide
    pp = min(8, max(1, l // 16))
    bb = max(16, triton.next_power_of_2(b))
    dp = max(16, triton.next_power_of_2(d))

    out = torch.empty((b, 1, d), dtype=q.dtype, device=q.device)
    key = (b, t, l, d)
    ws = _ws.get(key)
    if ws is None:
        f32 = torch.float32
        dev = q.device
        qp = torch.empty((b, l), dtype=f32, device=dev)
        ms = torch.empty((b * nb,), dtype=f32, device=dev)
        zs = torch.empty((b * nb,), dtype=f32, device=dev)
        os_ = torch.empty((b * nb, sw), dtype=f32, device=dev)
        sync = torch.zeros((2 + b,), dtype=torch.int32, device=dev)
        ws = (qp, ms, zs, os_, sync)
        _ws[key] = ws
    qp, ms, zs, os_, sync = ws
    _fused_attn[(b * nb,)](state, q, wk, wv, out, qp, ms, zs, os_, sync, t, nt,
                           L=l, B=b, D=d, DP=dp, BB=bb, NB=nb, BT=bt, PP=pp, LS=l // pp,
                           NC=nc, NR=nr, LR=lr, SW=sw, NIB=nib,
                           SCALE=1.0 / math.sqrt(d), num_warps=2)
    return out
