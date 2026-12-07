"""Fused AdamW update for a collection of parameter tensors (op10).

One Triton kernel launch per ``run`` call updates every tensor of the
collection.  The programs of the launch are mapped onto a flattened index
space: each tensor contributes ``ceil(ceil(n_i / V) / CHUNK) * CHUNK`` vector
slots (``V`` elements per 16-byte vector, ``CHUNK = T * NV`` vectors per
program), so every program works on exactly one tensor and all bulk accesses
are full 16-byte vectors.  The (at most V-1) trailing elements of a tensor
whose length is not a multiple of V are handled by scalar masked accesses in
the single program that owns the partial vector.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _upd(P, G, M, Vp, PO, MO, VO, n, loc, ic1, ic2,
         T: tl.constexpr, NV: tl.constexpr, V: tl.constexpr):
    """Update the vector slots [loc, loc + NV * T) of one tensor (and its tail)."""
    full = n // V
    lane = tl.arange(0, V)[None, :]
    ps = []
    gs = []
    ms = []
    vs = []
    offs = []
    masks = []
    for j in tl.static_range(NV):
        s = (loc + j * T + tl.arange(0, T))[:, None]
        off = s * V + lane
        mk = s < full
        offs.append(off)
        masks.append(mk)
        ps.append(tl.load(P + off, mask=mk))
        gs.append(tl.load(G + off, mask=mk))
        ms.append(tl.load(M + off, mask=mk))
        vs.append(tl.load(Vp + off, mask=mk))
    for j in tl.static_range(NV):
        gf = gs[j].to(tl.float32)
        m1 = 0.9 * ms[j] + 0.1 * gf
        v1 = 0.999 * vs[j] + 0.001 * gf * gf
        upd = (m1 * ic1) / (tl.sqrt(v1 * ic2) + 1e-8)
        pn = ps[j].to(tl.float32) * 0.99999 - 0.001 * upd
        tl.store(PO + offs[j], pn.to(PO.dtype.element_ty), mask=masks[j])
        tl.store(MO + offs[j], m1, mask=masks[j])
        tl.store(VO + offs[j], v1, mask=masks[j])
    tail = n - full * V
    if (tail > 0) & (full >= loc) & (full < loc + NV * T):
        e = tl.arange(0, V)
        tm = e < tail
        eo = full * V + e
        pt = tl.load(P + eo, mask=tm).to(tl.float32)
        gt = tl.load(G + eo, mask=tm).to(tl.float32)
        mt = tl.load(M + eo, mask=tm)
        vt = tl.load(Vp + eo, mask=tm)
        m1t = 0.9 * mt + 0.1 * gt
        v1t = 0.999 * vt + 0.001 * gt * gt
        ut = (m1t * ic1) / (tl.sqrt(v1t * ic2) + 1e-8)
        tl.store(PO + eo, (pt * 0.99999 - 0.001 * ut).to(PO.dtype.element_ty), mask=tm)
        tl.store(MO + eo, m1t, mask=tm)
        tl.store(VO + eo, v1t, mask=tm)


@triton.jit(do_not_specialize=['n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n9',
                               'n10', 'n11', 'n12', 'n13', 'n14'])
def _adamw(P0, G0, M0, V0, PO0, MO0, VO0,
           P1, G1, M1, V1, PO1, MO1, VO1,
           P2, G2, M2, V2, PO2, MO2, VO2,
           P3, G3, M3, V3, PO3, MO3, VO3,
           P4, G4, M4, V4, PO4, MO4, VO4,
           P5, G5, M5, V5, PO5, MO5, VO5,
           P6, G6, M6, V6, PO6, MO6, VO6,
           P7, G7, M7, V7, PO7, MO7, VO7,
           P8, G8, M8, V8, PO8, MO8, VO8,
           P9, G9, M9, V9, PO9, MO9, VO9,
           P10, G10, M10, V10, PO10, MO10, VO10,
           P11, G11, M11, V11, PO11, MO11, VO11,
           P12, G12, M12, V12, PO12, MO12, VO12,
           P13, G13, M13, V13, PO13, MO13, VO13,
           P14, G14, M14, V14, PO14, MO14, VO14,
           n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14,
           ic1, ic2,
           T: tl.constexpr, NV: tl.constexpr, V: tl.constexpr):
    pid = tl.program_id(0)
    first = pid * (T * NV)
    ptrs = ((P0, G0, M0, V0, PO0, MO0, VO0), (P1, G1, M1, V1, PO1, MO1, VO1),
            (P2, G2, M2, V2, PO2, MO2, VO2), (P3, G3, M3, V3, PO3, MO3, VO3),
            (P4, G4, M4, V4, PO4, MO4, VO4), (P5, G5, M5, V5, PO5, MO5, VO5),
            (P6, G6, M6, V6, PO6, MO6, VO6), (P7, G7, M7, V7, PO7, MO7, VO7),
            (P8, G8, M8, V8, PO8, MO8, VO8), (P9, G9, M9, V9, PO9, MO9, VO9),
            (P10, G10, M10, V10, PO10, MO10, VO10), (P11, G11, M11, V11, PO11, MO11, VO11),
            (P12, G12, M12, V12, PO12, MO12, VO12), (P13, G13, M13, V13, PO13, MO13, VO13),
            (P14, G14, M14, V14, PO14, MO14, VO14))
    ns = (n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14)
    acc = tl.full([], 0, tl.int32)
    idx = tl.full([], -1, tl.int32)
    loc = tl.full([], 0, tl.int32)
    for i in tl.static_range(15):
        ni = ns[i]
        pad = ((ni + V - 1) // V + T * NV - 1) // (T * NV) * (T * NV)
        hit = (first >= acc) & (first < acc + pad)
        idx = tl.where(hit, i, idx)
        loc = tl.where(hit, first - acc, loc)
        acc = acc + pad
    for i in tl.static_range(15):
        if idx == i:
            q = ptrs[i]
            _upd(q[0], q[1], q[2], q[3], q[4], q[5], q[6], ns[i], loc, ic1, ic2, T, NV, V)


def _config(total):
    """Return (threads per program, vectors per thread, warps) for a collection size."""
    if total >= 1 << 21:
        return 128, 4, 4
    return 128, 1, 1


def run(inputs):
    count = inputs['count']
    step = inputs['step']
    ic1 = 1.0 / (1.0 - 0.9 ** step)
    ic2 = 1.0 / (1.0 - 0.999 ** step)
    ps = [inputs['p' + str(i)] for i in range(count)]
    gs = [inputs['g' + str(i)] for i in range(count)]
    ms = [inputs['m' + str(i)] for i in range(count)]
    vs = [inputs['v' + str(i)] for i in range(count)]
    sizes = [p.numel() for p in ps]
    total = sum(sizes)
    T, NV, warps = _config(total)
    dtype = ps[0].dtype
    vec = 4 if dtype == torch.float32 else 8
    chunk = T * NV
    grid = 0
    for n in sizes:
        grid += ((n + vec - 1) // vec + chunk - 1) // chunk
    args = []
    pos = []
    mos = []
    vos = []
    for i in range(count):
        p, g, m, v = ps[i], gs[i], ms[i], vs[i]
        if not p.is_contiguous():
            p = p.contiguous()
        if not g.is_contiguous():
            g = g.contiguous()
        if not m.is_contiguous():
            m = m.contiguous()
        if not v.is_contiguous():
            v = v.contiguous()
        ps[i], gs[i], ms[i], vs[i] = p, g, m, v
        po = torch.empty(p.shape, dtype=dtype, device=p.device)
        mo = torch.empty(m.shape, dtype=torch.float32, device=p.device)
        vo = torch.empty(v.shape, dtype=torch.float32, device=p.device)
        pos.append(po)
        mos.append(mo)
        vos.append(vo)
        args += [p, g, m, v, po, mo, vo]
    # Unused slots: valid pointers of tensor 0 with a size of zero (no programs).
    sizes += [0] * (15 - count)
    for _ in range(15 - count):
        args += [ps[0], gs[0], ms[0], vs[0], pos[0], mos[0], vos[0]]
    _adamw[(grid,)](*args, *sizes, ic1, ic2, T=T, NV=NV, V=vec, num_warps=warps)
    out = []
    for i in range(count):
        out += [pos[i], mos[i], vos[i]]
    return tuple(out)
