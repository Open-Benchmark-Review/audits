import math
import torch
import triton
import triton.language as tl


@triton.jit
def _split_kernel(Q, PAGES, TABLE, PO, PM, PL, n_pages, qk_scale,
                  s_qh, s_p, s_kv, s_h, s_t,
                  D: tl.constexpr, DP: tl.constexpr, P: tl.constexpr, PPB: tl.constexpr,
                  PDL: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    nsplit = tl.num_programs(0)
    BN: tl.constexpr = PPB * P
    rows = tl.arange(0, BN)
    dims = tl.arange(0, DP)
    slot = c * PPB + rows // P
    valid = slot < n_pages
    page = tl.load(TABLE + slot, mask=valid, other=0).to(tl.int64)
    base = page * s_p + h * s_h + (rows % P) * s_t
    ptr = PAGES + base[:, None] + dims[None, :]
    if DP == D:
        msk = valid[:, None]
    else:
        msk = valid[:, None] & (dims[None, :] < D)
    k = tl.load(ptr, mask=msk, other=0.0)
    v = tl.load(ptr + s_kv, mask=msk, other=0.0)
    q = tl.load(Q + h * s_qh + dims, mask=dims < D, other=0.0).to(tl.float32) * qk_scale
    s = tl.sum(k.to(tl.float32) * q[None, :], axis=1)
    s = tl.where(valid, s, float('-inf'))
    m = tl.max(s, 0)
    p = tl.exp2(s - m)
    l = tl.sum(p, 0)
    o = tl.sum(p[:, None] * v.to(tl.float32), axis=0)
    if PDL:
        tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    idx = h * nsplit + c
    tl.store(PO + idx * DP + dims, o)
    tl.store(PM + idx, m)
    tl.store(PL + idx, l)


@triton.jit
def _combine_kernel(PO, PM, PL, OUT, nsplit, s_oh,
                    D: tl.constexpr, DP: tl.constexpr, BD: tl.constexpr, BS: tl.constexpr,
                    PDL: tl.constexpr):
    h = tl.program_id(0)
    db = tl.program_id(1)
    dims = db * BD + tl.arange(0, BD)
    sl = tl.arange(0, BS)
    if PDL:
        tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    mx = tl.full([BS], float('-inf'), tl.float32)
    for start in range(0, nsplit, BS):
        idx = start + sl
        mx = tl.maximum(mx, tl.load(PM + h * nsplit + idx, mask=idx < nsplit, other=float('-inf')))
    gm = tl.max(mx, 0)
    acc = tl.zeros([BS, BD], tl.float32)
    lsum = tl.zeros([BS], tl.float32)
    for start in range(0, nsplit, BS):
        idx = start + sl
        ok = idx < nsplit
        w = tl.exp2(tl.load(PM + h * nsplit + idx, mask=ok, other=float('-inf')) - gm)
        lsum += w * tl.load(PL + h * nsplit + idx, mask=ok, other=0.0)
        o = tl.load(PO + (h * nsplit + idx)[:, None] * DP + dims[None, :], mask=ok[:, None], other=0.0)
        acc += w[:, None] * o
    out = tl.sum(acc, 0) / tl.sum(lsum, 0)
    tl.store(OUT + h * s_oh + dims, out.to(tl.bfloat16), mask=dims < D)


def run(inputs):
    q = inputs['q']
    pages = inputs['pages']
    table = inputs['table']
    n_pages = table.shape[0]
    H = pages.shape[2]
    P = pages.shape[3]
    D = pages.shape[4]
    DP = triton.next_power_of_2(D)
    if pages.stride(4) != 1:
        pages = pages.contiguous()
    qh = q.reshape(H, D)
    if qh.stride(1) != 1:
        qh = qh.contiguous()
    qk_scale = 1.4426950408889634 / math.sqrt(D)
    BN = 64
    PPB = max(1, BN // P)
    nsplit = triton.cdiv(n_pages, PPB)
    po = torch.empty((H * nsplit, DP), device=q.device, dtype=torch.float32)
    pm = torch.empty((H * nsplit,), device=q.device, dtype=torch.float32)
    pl = torch.empty((H * nsplit,), device=q.device, dtype=torch.float32)
    out = torch.empty((1, H, 1, D), device=q.device, dtype=q.dtype)
    pdl = False
    _split_kernel[(nsplit, H)](qh, pages, table, po, pm, pl, n_pages, qk_scale,
                               qh.stride(0), pages.stride(0), pages.stride(1), pages.stride(2), pages.stride(3),
                               D=D, DP=DP, P=P, PPB=PPB, PDL=pdl, num_warps=4, num_stages=1, launch_pdl=pdl)
    BD = min(DP, 32)
    _combine_kernel[(H, DP // BD)](po, pm, pl, out, nsplit, D, D=D, DP=DP, BD=BD, BS=64, PDL=pdl,
                                   num_warps=4, num_stages=1, launch_pdl=pdl)
    return out

