import math
import torch
import triton
import triton.language as tl


@triton.jit
def _latent_attention_kernel(Q, ST, WK, WV, OUT, WS_O, WS_M, WS_L, CNT,
                             T, CHUNK, NSPLIT, scale,
                             L: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
                             DK: tl.constexpr, SC: tl.constexpr, NT: tl.constexpr,
                             NS: tl.constexpr):
    # Let the next launch in the stream start while this one is still running.
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [],
                              dtype=tl.int32, is_pure=False, pack=1)
    pid_s = tl.program_id(0)
    b = tl.program_id(1)
    offs_l = tl.arange(0, L)

    # q_lat[l] = sum_d Wk[l, d] q[d] * log2(e) / sqrt(D)
    offs_dk = tl.arange(0, DK)
    qlat = tl.zeros([L], dtype=tl.float32)
    for d0 in tl.static_range(0, D, DK):
        w = tl.load(WK + offs_l[:, None] * D + (d0 + offs_dk)[None, :]).to(tl.float32)
        qv = tl.load(Q + b * D + d0 + offs_dk).to(tl.float32)
        qlat += tl.sum(w * qv[None, :], axis=1)
    qlat = qlat * scale

    start = pid_s * CHUNK
    end = tl.minimum(start + CHUNK, T)
    base = ST + b.to(tl.int64) * T * L
    offs_t = tl.arange(0, BT)
    m_i = tl.full([BT], -1.0e30, tl.float32)
    l_i = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, L], tl.float32)
    for t0 in tl.range(start, end, BT, num_stages=NS):
        rows = t0 + offs_t
        rmask = rows < end
        x = tl.load(base + rows[:, None] * L + offs_l[None, :], mask=rmask[:, None],
                    other=0.0, cache_modifier=".cg").to(tl.float32)
        s = tl.sum(x * qlat[None, :], axis=1)
        s = tl.where(rmask, s, -float("inf"))
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha[:, None] + p[:, None] * x
        m_i = m_new

    m_c = tl.max(m_i, 0)
    wrow = tl.exp2(m_i - m_c)
    l_c = tl.sum(l_i * wrow, 0)
    o_c = tl.sum(acc * wrow[:, None], axis=0)
    row = b * NSPLIT + pid_s
    tl.store(WS_O + row * L + offs_l, o_c)
    tl.store(WS_M + row, m_c)
    tl.store(WS_L + row, l_c)

    # Publish partials, then one thread takes a ticket.
    tl.inline_asm_elementwise("fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    tl.inline_asm_elementwise("bar.sync 0; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    idx = tl.arange(0, NT)
    tick = tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.eq.u32 p, $1, 0; mov.u32 $0, 0; @p atom.global.acq_rel.gpu.add.u32 $0, [$2], 1; }",
        "=r,r,l", [idx, CNT + b + idx * 0], dtype=tl.int32, is_pure=False, pack=1)
    tick = tl.max(tick, 0)
    if tick == NSPLIT - 1:
        tl.inline_asm_elementwise("fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
        offs_sc = tl.arange(0, SC)
        mx = tl.full([SC], -1.0e30, tl.float32)
        for s0 in range(0, NSPLIT, SC):
            sm = tl.load(WS_M + b * NSPLIT + s0 + offs_sc, mask=s0 + offs_sc < NSPLIT,
                         other=-1.0e30, cache_modifier=".cg")
            mx = tl.maximum(mx, sm)
        M = tl.max(mx, 0)
        o = tl.zeros([L], tl.float32)
        lsum = tl.zeros([SC], tl.float32)
        for s0 in range(0, NSPLIT, SC):
            srow = s0 + offs_sc
            smask = srow < NSPLIT
            sm = tl.load(WS_M + b * NSPLIT + srow, mask=smask, other=-1.0e30, cache_modifier=".cg")
            sl = tl.load(WS_L + b * NSPLIT + srow, mask=smask, other=0.0, cache_modifier=".cg")
            so = tl.load(WS_O + (b * NSPLIT + srow)[:, None] * L + offs_l[None, :], mask=smask[:, None],
                         other=0.0, cache_modifier=".cg")
            wgt = tl.where(smask, tl.exp2(sm - M), 0.0)
            lsum += sl * wgt
            o += tl.sum(so * wgt[:, None], axis=0)
        o = o / tl.sum(lsum, 0)
        for d0 in tl.static_range(0, D, DK):
            wv = tl.load(WV + offs_l[:, None] * D + (d0 + offs_dk)[None, :]).to(tl.float32)
            outv = tl.sum(wv * o[:, None], axis=0)
            tl.store(OUT + b * D + d0 + offs_dk, outv.to(tl.bfloat16))
        tl.store(CNT + b, 0)
    # Keep completion order: do not finish before the previous launch has.
    tl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


_workspaces = {}


def _config(B, T, L):
    BT = 16
    NS = 4 if L <= 256 else 3
    target = 132
    nsplit = max(1, min(triton.cdiv(T, BT), triton.cdiv(target, B)))
    chunk = triton.cdiv(triton.cdiv(T, nsplit), BT) * BT
    nsplit = triton.cdiv(T, chunk)
    return BT, NS, nsplit, chunk


def _workspace(key, B, nsplit, L, device):
    entry = _workspaces.get(key)
    if entry is None or entry[0] != (B, nsplit, L):
        slots = []
        for _ in range(2):
            slots.append((torch.empty((B * nsplit, L), device=device, dtype=torch.float32),
                          torch.empty((B * nsplit,), device=device, dtype=torch.float32),
                          torch.empty((B * nsplit,), device=device, dtype=torch.float32),
                          torch.zeros((B,), device=device, dtype=torch.int32)))
        entry = [(B, nsplit, L), slots, 0]
        _workspaces[key] = entry
    slot = entry[1][entry[2] % 2]
    entry[2] = entry[2] + 1
    return slot


def run(inputs):
    q = inputs["q"]
    state = inputs["state"]
    wk = inputs["key_projection"]
    wv = inputs["value_projection"]
    B, T, L = state.shape
    D = q.shape[-1]
    q = q.contiguous()
    state = state.contiguous()
    wk = wk.contiguous()
    wv = wv.contiguous()
    BT, NS, nsplit, chunk = _config(B, T, L)
    ws_o, ws_m, ws_l, cnt = _workspace(inputs["state"], B, nsplit, L, state.device)
    out = torch.empty((B, 1, D), device=state.device, dtype=torch.bfloat16)
    scale = 1.4426950408889634 / math.sqrt(D)
    _latent_attention_kernel[(nsplit, B)](
        q, state, wk, wv, out, ws_o, ws_m, ws_l, cnt,
        T, chunk, nsplit, scale,
        L=L, D=D, BT=BT, DK=32, SC=16, NT=1024, NS=NS,
        num_warps=8, launch_pdl=True)
    return out

