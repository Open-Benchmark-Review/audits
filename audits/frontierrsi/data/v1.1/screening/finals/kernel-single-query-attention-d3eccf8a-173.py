"""Single-query attention over a long context (decode attention) for NVIDIA H100.

q: [batch, heads, 1, head_dim], k/v: [batch, heads, context, head_dim], all bf16.
result = softmax(q k^T / sqrt(head_dim)) v, cast back to the dtype of q.

Flash-decoding split-K in two programmatic (launch_pdl) kernel launches per call:
  * main kernel: every CTA owns one (batch*head, split) pair and streams its slice of K/V once with
    an online (flash) softmax in fp32 registers, then writes its partial (unnormalised accumulator,
    running max, running sum) to a small fp32 workspace and exits. It releases the next grid as soon
    as every CTA has finished streaming.
  * merge kernel: one CTA per head. griddepcontrol.wait returns once the main grid has completed and
    its memory is visible, so the partials are merged with exact log-sum-exp rescaling without any
    counter, flag or fence protocol. It releases the next grid at its own start, so the following
    call is already resident and has prefetched the head of its K/V slices into L2 by the time the
    merge finishes.
Ordering: nothing is read before the wait. The only thing done before it is an L2 prefetch of the
CTA's own K/V slice, which consumes no value (L2 is the point of coherence of the GPU).
"""
import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _release():
    """Let the next grid of the stream launch now (it will block in its own wait)."""
    z = tl.zeros([1], tl.int32)
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, $1;", "=r,r", [z],
                              dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _wait(x):
    """Block until the preceding grid of the stream has completed (no-op unless programmatic)."""
    return tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, $1;", "=r,r", [x],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _prefetch(Kp, Vp, l0, nlines, NT: tl.constexpr, CAP: tl.constexpr):
    """Prefetch the first nlines (at most CAP) 128-byte lines of this CTA's K and V slices into L2.

    Runs while the previous grid is still draining. No value is consumed and L2 is the point of
    coherence of the GPU, so this can never expose stale data. Only the head of each slice is
    prefetched: more than a few KB per CTA outlives the overlap window and delays the real loads.
    Threads beyond the head clamp onto its last line (a redundant, harmless prefetch)."""
    nl = tl.minimum(nlines, CAP)
    e = tl.arange(0, NT)
    for i in range(0, nl, NT):
        off = (tl.minimum(i + e, nl - 1) + l0).to(tl.int64) * 64
        tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l",
                                  [(Kp + off).to(tl.int64)], dtype=tl.int32, is_pure=False, pack=1)
        tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l",
                                  [(Vp + off).to(tl.int64)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _merge(Out, WS, nsplit, D: tl.constexpr, MSPLIT: tl.constexpr):
    bh = tl.program_id(0)
    # Release the next grid right away: it can only be waiting for this grid, and all CTAs of this
    # grid have started, so it cannot starve the merge of SM slots.
    _release()
    _wait(bh)
    bhc = tl.num_programs(0)
    d = tl.arange(0, D)
    sa = tl.arange(0, MSPLIT)
    sm = sa < nsplit
    wm = WS + bhc * nsplit * D + bh * nsplit
    accs = tl.load(WS + (bh * nsplit + sa[:, None]) * D + d[None, :], sm[:, None], 0.0, cache_modifier=".cg")
    ms = tl.load(wm + sa, sm, float('-inf'), cache_modifier=".cg")
    ls = tl.load(wm + bhc * nsplit + sa, sm, 0.0, cache_modifier=".cg")
    mg = tl.max(ms, 0)
    w = tl.where(sm, tl.exp2((ms - mg) * LOG2E), 0.0)
    lg = tl.sum(w * ls, 0)
    ag = tl.sum(w[:, None] * accs, 0)
    tl.store(Out + bh * D + d, (ag / lg).to(tl.bfloat16))


@triton.jit
def _attn(Q, K, V, Out, WS, T, scale, BLOCK_T: tl.constexpr, D: tl.constexpr,
          SPLIT: tl.constexpr, NT: tl.constexpr, CAP: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    nsplit = tl.num_programs(1)
    if SPLIT:
        per = tl.cdiv(tl.cdiv(T, nsplit), BLOCK_T) * BLOCK_T
    else:
        per = T
    t_start = s * per
    t_end = tl.minimum(t_start + per, T)
    # Programmatic dependent launch: this grid is set up while the previous grid of the stream is
    # still draining. Use that window to pull the head of our own K/V slices into L2, then wait:
    # nothing may be read before the previous grid completed.
    _prefetch(K + bh * T * D, V + bh * T * D, (t_start * D) // 64, ((t_end - t_start) * D) // 64, NT, CAP)
    _wait(bh)
    d = tl.arange(0, D)
    q = tl.load(Q + bh * D + d).to(tl.float32) * scale
    m = float('-inf')
    l = 0.0
    acc = tl.zeros([D], tl.float32)
    base = bh * T * D
    for t in range(t_start, t_end, BLOCK_T):
        offs = t + tl.arange(0, BLOCK_T)
        mask = offs < t_end
        k = tl.load(K + base + offs[:, None] * D + d[None, :], mask[:, None], 0).to(tl.float32)
        sc = tl.sum(k * q[None, :], 1)
        sc = tl.where(mask, sc, float('-inf'))
        m_new = tl.maximum(m, tl.max(sc, 0))
        alpha = tl.exp2((m - m_new) * LOG2E)
        p = tl.exp2((sc - m_new) * LOG2E)
        l = l * alpha + tl.sum(p, 0)
        v = tl.load(V + base + offs[:, None] * D + d[None, :], mask[:, None], 0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m = m_new
    # Every CTA of this grid has streamed its inputs by now, so the merge grid can be set up while
    # the partials are written.
    _release()
    if SPLIT:
        bhc = tl.num_programs(0)
        tl.store(WS + (bh * nsplit + s) * D + d, acc)
        tl.store(WS + bhc * nsplit * D + bh * nsplit + s, m)
        tl.store(WS + bhc * nsplit * D + bhc * nsplit + bh * nsplit + s, l)
    else:
        tl.store(Out + bh * D + d, (acc / l).to(tl.bfloat16))


BLOCK_T = 64
NUM_WARPS = 2
NUM_STAGES = 3
TARGET_CTAS = 1024
MAX_SPLIT = 128
PREFETCH_LINES = 24


def run(inputs):
    q = inputs['q']; k = inputs['k']; v = inputs['v']
    b, h, _, d = q.shape
    t = k.shape[2]
    bh = b * h
    dev = q.device
    out = torch.empty((b, h, 1, d), device=dev, dtype=q.dtype)
    # About TARGET_CTAS CTAs in total, each owning a whole number of BLOCK_T tokens.
    nsplit = max(1, min(TARGET_CTAS // bh, MAX_SPLIT, triton.cdiv(t, BLOCK_T)))
    per = triton.cdiv(triton.cdiv(t, nsplit), BLOCK_T) * BLOCK_T
    nsplit = triton.cdiv(t, per)
    split = nsplit > 1
    if split:
        ws = torch.empty(bh * nsplit * (d + 2), device=dev, dtype=torch.float32)
    else:
        ws = torch.empty(1, device=dev, dtype=torch.float32)
    _attn[(bh, nsplit)](q, k, v, out, ws, t, 1.0 / math.sqrt(d), BLOCK_T=BLOCK_T, D=d,
                        SPLIT=split, CAP=PREFETCH_LINES,
                        NT=32 * NUM_WARPS, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
                        launch_pdl=True)
    if split:
        _merge[(bh,)](out, ws, nsplit, D=d, MSPLIT=max(2, triton.next_power_of_2(nsplit)),
                      num_warps=NUM_WARPS, launch_pdl=True)
    return out
