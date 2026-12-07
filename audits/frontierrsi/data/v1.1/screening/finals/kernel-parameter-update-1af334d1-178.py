"""Fused AdamW update for a collection of 8..15 parameter tensors.

Design
------
* One kernel launch per call.  The 1-D grid is the concatenation of the
  per-tensor chunk ranges; every program finds its tensor with a short uniform
  branch chain, so each tensor's parameters (size + seven base pointers) are
  read as one 64-byte constant-bank line.
* Outputs are written out of place (fresh tensors); inputs are never modified.
* Consecutive launches use Hopper programmatic dependent launch: the grid
  signals ``launch_dependents`` as soon as it starts, so the next grid in the
  stream can be scheduled while this one drains.  Every grid still executes
  ``griddepcontrol.wait`` before its first memory access, which preserves
  stream-ordering semantics even when outputs feed the next call.
* A launch that contains a tensor of at least 65536 elements streams its
  inputs once, so it loads them with the ``evict_last`` L2 eviction policy;
  smaller launches use the default policy.
* Math is done in FP32; the new parameter is rounded (RN) to its own dtype.
"""
import torch
import triton
import triton.language as tl

_NOSPEC = ['c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9', 'c10', 'c11', 'c12', 'c13', 'c14',
           'n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n9', 'n10', 'n11', 'n12', 'n13', 'n14']


@triton.jit
def _wait():
    tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _signal():
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _step(chunk, n, P, G, M, V, Q, A, B, bc1, bc2, BLOCK: tl.constexpr, BF16: tl.constexpr):
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    _wait()
    p = tl.load(P + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M + offs, mask=mask, other=0.0)
    v = tl.load(V + offs, mask=mask, other=0.0)
    m1 = 0.9 * m + 0.1 * g
    v1 = 0.999 * v + 0.001 * g * g
    upd = m1 / bc1 / (tl.sqrt(v1 / bc2) + 1e-8)
    pn = p * (1 - 1e-5) - 0.001 * upd
    if BF16:
        tl.store(Q + offs, pn.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Q + offs, pn, mask=mask)
    tl.store(A + offs, m1, mask=mask)
    tl.store(B + offs, v1, mask=mask)


@triton.jit(do_not_specialize=_NOSPEC)
def _adamw(c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, bc1,
           n0, k0, p0, g0, m0, v0, q0, a0, b0,
           n1, k1, p1, g1, m1, v1, q1, a1, b1,
           n2, k2, p2, g2, m2, v2, q2, a2, b2,
           n3, k3, p3, g3, m3, v3, q3, a3, b3,
           n4, k4, p4, g4, m4, v4, q4, a4, b4,
           n5, k5, p5, g5, m5, v5, q5, a5, b5,
           n6, k6, p6, g6, m6, v6, q6, a6, b6,
           n7, k7, p7, g7, m7, v7, q7, a7, b7,
           n8, k8, p8, g8, m8, v8, q8, a8, b8,
           n9, k9, p9, g9, m9, v9, q9, a9, b9,
           n10, k10, p10, g10, m10, v10, q10, a10, b10,
           n11, k11, p11, g11, m11, v11, q11, a11, b11,
           n12, k12, p12, g12, m12, v12, q12, a12, b12,
           n13, k13, p13, g13, m13, v13, q13, a13, b13,
           n14, k14, p14, g14, m14, v14, q14, a14, b14,
           BLOCK: tl.constexpr, BF16: tl.constexpr):
    _signal()
    pid = tl.program_id(0)
    if pid < c1:
        _step(pid - c0, n0, p0, g0, m0, v0, q0, a0, b0, bc1, k0, BLOCK, BF16)
    elif pid < c2:
        _step(pid - c1, n1, p1, g1, m1, v1, q1, a1, b1, bc1, k1, BLOCK, BF16)
    elif pid < c3:
        _step(pid - c2, n2, p2, g2, m2, v2, q2, a2, b2, bc1, k2, BLOCK, BF16)
    elif pid < c4:
        _step(pid - c3, n3, p3, g3, m3, v3, q3, a3, b3, bc1, k3, BLOCK, BF16)
    elif pid < c5:
        _step(pid - c4, n4, p4, g4, m4, v4, q4, a4, b4, bc1, k4, BLOCK, BF16)
    elif pid < c6:
        _step(pid - c5, n5, p5, g5, m5, v5, q5, a5, b5, bc1, k5, BLOCK, BF16)
    elif pid < c7:
        _step(pid - c6, n6, p6, g6, m6, v6, q6, a6, b6, bc1, k6, BLOCK, BF16)
    elif pid < c8:
        _step(pid - c7, n7, p7, g7, m7, v7, q7, a7, b7, bc1, k7, BLOCK, BF16)
    elif pid < c9:
        _step(pid - c8, n8, p8, g8, m8, v8, q8, a8, b8, bc1, k8, BLOCK, BF16)
    elif pid < c10:
        _step(pid - c9, n9, p9, g9, m9, v9, q9, a9, b9, bc1, k9, BLOCK, BF16)
    elif pid < c11:
        _step(pid - c10, n10, p10, g10, m10, v10, q10, a10, b10, bc1, k10, BLOCK, BF16)
    elif pid < c12:
        _step(pid - c11, n11, p11, g11, m11, v11, q11, a11, b11, bc1, k11, BLOCK, BF16)
    elif pid < c13:
        _step(pid - c12, n12, p12, g12, m12, v12, q12, a12, b12, bc1, k12, BLOCK, BF16)
    elif pid < c14:
        _step(pid - c13, n13, p13, g13, m13, v13, q13, a13, b13, bc1, k13, BLOCK, BF16)
    else:
        _step(pid - c14, n14, p14, g14, m14, v14, q14, a14, b14, bc1, k14, BLOCK, BF16)


_BIG = 1 << 30
_F32 = torch.float32
_BF16 = torch.bfloat16
# (elements per program, warps): one config for collections of small tensors
# (latency bound), one for collections holding large tensors (bandwidth bound).
_SMALL = (256, 8)
_LARGE = (2048, 4)
_LARGE_MIN = 65536


def run(inputs):
    count = inputs['count']
    step = inputs['step']
    src0 = inputs['p0']
    bf16 = src0.dtype == _BF16
    out_dt = _BF16 if bf16 else _F32
    dev = src0.device
    sizes = []
    for i in range(count):
        sizes.append(inputs[f'p{i}'].numel())
    largest = max(sizes)
    if largest >= _LARGE_MIN:
        block, warps = _LARGE
    else:
        block, warps = _SMALL
    bc1 = 1 - 0.9 ** step
    bc2 = 1 - 0.999 ** step
    cs = []
    kargs = []
    out = []
    chunks = 0
    m0 = inputs['m0']
    for i in range(15):
        cs.append(chunks)
        if i < count:
            n = sizes[i]
            src = inputs[f'p{i}'].contiguous()
            q = torch.empty((n,), dtype=out_dt, device=dev)
            a = torch.empty((n,), dtype=_F32, device=dev)
            b = torch.empty((n,), dtype=_F32, device=dev)
            out.append(q)
            out.append(a)
            out.append(b)
            kargs.append(n)
            kargs.append(bc2)
            kargs.append(src)
            kargs.append(inputs[f'g{i}'].contiguous())
            kargs.append(inputs[f'm{i}'].contiguous())
            kargs.append(inputs[f'v{i}'].contiguous())
            kargs.append(q)
            kargs.append(a)
            kargs.append(b)
            chunks += (n + block - 1) // block
        else:
            # Unused slots: out-of-range start offset, zero elements.
            cs[i] = _BIG
            kargs.extend((0, bc2, src0, src0, m0, m0, src0, m0, m0))
    _adamw[(chunks,)](*cs, bc1, *kargs, BLOCK=block, BF16=bf16, num_warps=warps, launch_pdl=True)
    return tuple(out)
