import torch
import triton
import triton.language as tl


BLOCK = 2048
WARPS = 8
PDL = True
_previous = []


@triton.jit
def _divide(numerator, denominator):
    return tl.inline_asm_elementwise(
        'div.approx.f32 $0, $1, $2;', '=r,r,r', [numerator, denominator],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _update_block(p, g, m, v, offset, n, step_scale, epsilon, BLOCK: tl.constexpr):
    offsets = offset + tl.arange(0, BLOCK)
    if offset + BLOCK <= n:
        pf = tl.load(p + offsets).to(tl.float32)
        gf = tl.load(g + offsets).to(tl.float32)
        mf = tl.load(m + offsets)
        vf = tl.load(v + offsets)
        m_new = 0.9 * mf + 0.1 * gf
        v_new = 0.999 * vf + 0.001 * gf * gf
        update = _divide(step_scale * m_new, tl.sqrt(v_new) + epsilon)
        tl.store(p + offsets, 0.99999 * pf - update)
        tl.store(m + offsets, m_new)
        tl.store(v + offsets, v_new)
    else:
        mask = offsets < n
        pf = tl.load(p + offsets, mask=mask, other=0.0).to(tl.float32)
        gf = tl.load(g + offsets, mask=mask, other=0.0).to(tl.float32)
        mf = tl.load(m + offsets, mask=mask, other=0.0)
        vf = tl.load(v + offsets, mask=mask, other=0.0)
        m_new = 0.9 * mf + 0.1 * gf
        v_new = 0.999 * vf + 0.001 * gf * gf
        update = _divide(step_scale * m_new, tl.sqrt(v_new) + epsilon)
        tl.store(p + offsets, 0.99999 * pf - update, mask=mask)
        tl.store(m + offsets, m_new, mask=mask)
        tl.store(v + offsets, v_new, mask=mask)


@triton.jit
def _update_collection(
    p0, g0, m0, v0, p1, g1, m1, v1, p2, g2, m2, v2,
    p3, g3, m3, v3, p4, g4, m4, v4, p5, g5, m5, v5,
    p6, g6, m6, v6, p7, g7, m7, v7, p8, g8, m8, v8,
    p9, g9, m9, v9, p10, g10, m10, v10, p11, g11, m11, v11,
    p12, g12, m12, v12, p13, g13, m13, v13, p14, g14, m14, v14,
    n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14,
    e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14,
    step_scale, epsilon, BLOCK: tl.constexpr, EARLY: tl.constexpr,
):
    pid = tl.program_id(0)
    if EARLY:
        tl.inline_asm_elementwise(
            'griddepcontrol.launch_dependents; mov.u32 $0, $1;', '=r,r', [pid],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    offset = pid * BLOCK
    if pid < e0:
        _update_block(p0, g0, m0, v0, offset, n0, step_scale, epsilon, BLOCK)
    elif pid < e1:
        _update_block(p1, g1, m1, v1, offset - e0 * BLOCK, n1, step_scale, epsilon, BLOCK)
    elif pid < e2:
        _update_block(p2, g2, m2, v2, offset - e1 * BLOCK, n2, step_scale, epsilon, BLOCK)
    elif pid < e3:
        _update_block(p3, g3, m3, v3, offset - e2 * BLOCK, n3, step_scale, epsilon, BLOCK)
    elif pid < e4:
        _update_block(p4, g4, m4, v4, offset - e3 * BLOCK, n4, step_scale, epsilon, BLOCK)
    elif pid < e5:
        _update_block(p5, g5, m5, v5, offset - e4 * BLOCK, n5, step_scale, epsilon, BLOCK)
    elif pid < e6:
        _update_block(p6, g6, m6, v6, offset - e5 * BLOCK, n6, step_scale, epsilon, BLOCK)
    elif pid < e7:
        _update_block(p7, g7, m7, v7, offset - e6 * BLOCK, n7, step_scale, epsilon, BLOCK)
    elif pid < e8:
        _update_block(p8, g8, m8, v8, offset - e7 * BLOCK, n8, step_scale, epsilon, BLOCK)
    elif pid < e9:
        _update_block(p9, g9, m9, v9, offset - e8 * BLOCK, n9, step_scale, epsilon, BLOCK)
    elif pid < e10:
        _update_block(p10, g10, m10, v10, offset - e9 * BLOCK, n10, step_scale, epsilon, BLOCK)
    elif pid < e11:
        _update_block(p11, g11, m11, v11, offset - e10 * BLOCK, n11, step_scale, epsilon, BLOCK)
    elif pid < e12:
        _update_block(p12, g12, m12, v12, offset - e11 * BLOCK, n12, step_scale, epsilon, BLOCK)
    elif pid < e13:
        _update_block(p13, g13, m13, v13, offset - e12 * BLOCK, n13, step_scale, epsilon, BLOCK)
    else:
        _update_block(p14, g14, m14, v14, offset - e13 * BLOCK, n14, step_scale, epsilon, BLOCK)


def run(inputs: dict[str, torch.Tensor | int | float]) -> tuple[torch.Tensor, ...]:
    count = inputs['count']
    step = inputs['step']
    root_correction2 = (1.0 - 0.999 ** step) ** 0.5
    step_scale = 0.001 * root_correction2 / (1.0 - 0.9 ** step)
    epsilon = 0.00000001 * root_correction2
    dependent = len(_previous) == 3 * count
    if dependent:
        dependent = False
        for i in range(count):
            j = 3 * i
            if (inputs['p' + str(i)] is _previous[j]
                    or inputs['m' + str(i)] is _previous[j + 1]
                    or inputs['v' + str(i)] is _previous[j + 2]):
                dependent = True
    pointers = []
    sizes = []
    ends = []
    result = []
    total = 0
    block = BLOCK
    for i in range(count):
        if inputs['p' + str(i)].numel() > 1048576:
            block = 1024
    for i in range(15):
        j = i if i < count else 0
        p = inputs['p' + str(j)]
        g = inputs['g' + str(j)]
        m = inputs['m' + str(j)]
        v = inputs['v' + str(j)]
        pointers.extend((p, g, m, v))
        n = p.numel() if i < count else 0
        sizes.append(n)
        total += (n + block - 1) // block
        ends.append(total)
        if i < count:
            result.extend((p, m, v))
    independent = not dependent
    _update_collection[(total,)](
        *pointers, *sizes, *ends, step_scale, epsilon,
        BLOCK=block, EARLY=independent, num_warps=WARPS if total > 512 else 2 * WARPS,
        launch_pdl=PDL and independent,
    )
    while _previous:
        _previous.pop()
    for i in range(count):
        _previous.extend((inputs['p' + str(i)], inputs['m' + str(i)], inputs['v' + str(i)]))
    return tuple(result)

