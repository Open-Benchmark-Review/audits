import torch
import triton
import triton.language as tl

WORKSPACE = {}


@triton.jit
def k1_1stage_unrolled(logits_ptr, probs_ptr, samples_ptr, V, S, W: tl.constexpr, IS_S1: tl.constexpr, N_ITERS: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.arange(0, W)
    best = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid * V
    row_probs = probs_ptr + pid * V
    z = tl.zeros([W], dtype=tl.float32)
    if N_ITERS > 0:
        for c in tl.static_range(N_ITERS):
            offs = c * W + t
            x = tl.load(row_logits + offs, eviction_policy='evict_first')
            tl.store(row_probs + offs, z, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = (ord16 << 16) | inv_idx
            best = tl.maximum(best, packed)
    else:
        for base in range(0, V, W):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
            best = tl.maximum(best, packed)

    win_packed = tl.max(best, axis=0)
    win_idx = (65535 - (win_packed & 0xFFFF)).to(tl.int64)
    tl.store(row_probs + win_idx, 1.0)
    if IS_S1:
        tl.store(samples_ptr + pid, win_idx)
    else:
        for s_base in range(0, S, W):
            s_offs = s_base + t
            tl.store(samples_ptr + pid * S + s_offs, win_idx, mask=s_offs < S)


@triton.jit
def split_k1_s1_unrolled(logits_ptr, probs_ptr, scratch_ptr, V, W: tl.constexpr, G: tl.constexpr, N_ITERS: tl.constexpr):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = tl.arange(0, W)
    best = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid_b * V
    row_probs = probs_ptr + pid_b * V
    z = tl.zeros([W], dtype=tl.float32)
    stride: tl.constexpr = G * W
    if N_ITERS > 0:
        for c in tl.static_range(N_ITERS):
            offs = (c * G + pid_g) * W + t
            x = tl.load(row_logits + offs, eviction_policy='evict_first')
            tl.store(row_probs + offs, z, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = (ord16 << 16) | inv_idx
            best = tl.maximum(best, packed)
    else:
        for base in range(pid_g * W, V, stride):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
            best = tl.maximum(best, packed)
    win = tl.max(best, axis=0)
    tl.store(scratch_ptr + pid_b * G + pid_g, win.to(tl.int32, bitcast=True))


@triton.jit
def split_k1_s2(scratch_ptr, probs_ptr, samples_ptr, V, S, G: tl.constexpr, IS_S1: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, G)
    cand = tl.load(scratch_ptr + pid * G + offs).to(tl.uint32, bitcast=True)
    win_packed = tl.max(cand, axis=0)
    win_idx = (65535 - (win_packed & 0xFFFF)).to(tl.int64)
    tl.store(probs_ptr + pid * V + win_idx, 1.0)
    if IS_S1:
        tl.store(samples_ptr + pid, win_idx)
    else:
        for s_base in range(0, S, G):
            s_offs = s_base + offs
            tl.store(samples_ptr + pid * S + s_offs, win_idx, mask=s_offs < S)


@triton.jit
def k1_u64_kernel(logits_ptr, probs_ptr, samples_ptr, V, S, W: tl.constexpr, IS_S1: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.arange(0, W)
    best = tl.zeros([W], dtype=tl.uint64)
    row_logits = logits_ptr + pid * V
    row_probs = probs_ptr + pid * V
    z = tl.zeros([W], dtype=tl.float32)
    sign_mask = tl.full([], 1, dtype=tl.uint32) << 31
    for base in range(0, V, W):
        offs = base + t
        mask = offs < V
        x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first').to(tl.float32) + 0.0
        tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
        bits = x.to(tl.uint32, bitcast=True)
        ord32 = tl.where((bits & sign_mask) != 0, ~bits, bits | sign_mask)
        inv_idx = ~offs.to(tl.uint32)
        packed = tl.where(mask, (ord32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), tl.zeros([W], dtype=tl.uint64))
        best = tl.maximum(best, packed)

    win_packed = tl.max(best, axis=0)
    win_idx = (~win_packed.to(tl.uint32)).to(tl.int64)
    tl.store(row_probs + win_idx, 1.0)
    if IS_S1:
        tl.store(samples_ptr + pid, win_idx)
    else:
        for s_base in range(0, S, W):
            s_offs = s_base + t
            tl.store(samples_ptr + pid * S + s_offs, win_idx, mask=s_offs < S)


@triton.jit
def k1_many_samples_fast(logits_ptr, probs_ptr, samples_ptr, V, S, BLOCK_S: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = tl.arange(0, 16)
    mask = offs < V
    x = tl.load(logits_ptr + pid_b * V + offs, mask=mask, other=-float('inf')).to(tl.float32) + 0.0
    sign_mask = tl.full([], 1, dtype=tl.uint32) << 31
    bits = x.to(tl.uint32, bitcast=True)
    ord32 = tl.where((bits & sign_mask) != 0, ~bits, bits | sign_mask)
    inv_idx = ~offs.to(tl.uint32)
    packed = tl.where(mask, (ord32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), tl.zeros([16], dtype=tl.uint64))
    win_packed = tl.max(packed, axis=0)
    win_idx = (~win_packed.to(tl.uint32)).to(tl.int64)
    if pid_s == 0:
        prob = tl.where(offs == win_idx, 1.0, 0.0)
        tl.store(probs_ptr + pid_b * V + offs, prob, mask=mask)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    tl.store(samples_ptr + pid_b * S + s_offs, win_idx, mask=s_offs < S, cache_modifier='.cs')


@triton.jit
def v16_many_samples_fast(logits_ptr, uniforms_ptr, probs_ptr, samples_ptr, k, p, inv_temp, S, BLOCK_S: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = tl.arange(0, 16)
    x = tl.load(logits_ptr + pid_b * 16 + offs).to(tl.float32) + 0.0
    sign_mask = tl.full([], 1, dtype=tl.uint32) << 31
    bits = x.to(tl.uint32, bitcast=True)
    ord32 = tl.where((bits & sign_mask) != 0, ~bits, bits | sign_mask)
    inv_idx = ~offs.to(tl.uint32)
    packed = (ord32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64)
    sorted_packed = tl.sort(packed, descending=True)
    idx_u32 = ~sorted_packed.to(tl.uint32)
    idx = idx_u32.to(tl.int64)
    ord_out = (sorted_packed >> 32).to(tl.uint32)
    bits_out = tl.where((ord_out & sign_mask) != 0, ord_out ^ sign_mask, ~ord_out)
    val = bits_out.to(tl.float32, bitcast=True) * inv_temp
    val = tl.where(offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    prob_f64 = prob.to(tl.float64)
    cum_f64 = tl.cumsum(prob_f64, axis=0)
    remove = ((cum_f64 - prob_f64) >= p) | (offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob_f64 = prob.to(tl.float64)
    prob = (prob_f64 / tl.sum(prob_f64, axis=0)).to(tl.float32)
    if pid_s == 0:
        tl.store(probs_ptr + pid_b * 16 + idx, prob)

    packed32 = (idx_u32 << 16) | offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    orig_prob = tl.gather(prob, (sorted32 & 0xFFFF).to(tl.int32), 0)
    orig_f64 = orig_prob.to(tl.float64)
    cdf_f64 = tl.cumsum(orig_f64, axis=0) / tl.sum(orig_f64, axis=0)
    last_idx = tl.max(tl.where(orig_prob > 0.0, offs, 0), axis=0)
    cdf_f64 = tl.where(offs >= last_idx, 2.0, cdf_f64)
    c_f32 = cdf_f64.to(tl.float32)
    bump = (c_f32.to(tl.float64) < cdf_f64) & (cdf_f64 > 0.0)
    c_ceil = tl.where(bump, (c_f32.to(tl.int32, bitcast=True) + 1).to(tl.float32, bitcast=True), c_f32)

    c0 = tl.sum(tl.where(offs == 0, c_ceil, 0.0), axis=0)
    c1 = tl.sum(tl.where(offs == 1, c_ceil, 0.0), axis=0)
    c2 = tl.sum(tl.where(offs == 2, c_ceil, 0.0), axis=0)
    c3 = tl.sum(tl.where(offs == 3, c_ceil, 0.0), axis=0)
    c4 = tl.sum(tl.where(offs == 4, c_ceil, 0.0), axis=0)
    c5 = tl.sum(tl.where(offs == 5, c_ceil, 0.0), axis=0)
    c6 = tl.sum(tl.where(offs == 6, c_ceil, 0.0), axis=0)
    c7 = tl.sum(tl.where(offs == 7, c_ceil, 0.0), axis=0)
    c8 = tl.sum(tl.where(offs == 8, c_ceil, 0.0), axis=0)
    c9 = tl.sum(tl.where(offs == 9, c_ceil, 0.0), axis=0)
    c10 = tl.sum(tl.where(offs == 10, c_ceil, 0.0), axis=0)
    c11 = tl.sum(tl.where(offs == 11, c_ceil, 0.0), axis=0)
    c12 = tl.sum(tl.where(offs == 12, c_ceil, 0.0), axis=0)
    c13 = tl.sum(tl.where(offs == 13, c_ceil, 0.0), axis=0)
    c14 = tl.sum(tl.where(offs == 14, c_ceil, 0.0), axis=0)

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < S
    u = tl.load(uniforms_ptr + pid_b * S + s_offs, mask=s_mask, other=0.0, eviction_policy='evict_first')
    cnt = (
        (u >= c0).to(tl.int32) + (u >= c1).to(tl.int32) + (u >= c2).to(tl.int32) +
        (u >= c3).to(tl.int32) + (u >= c4).to(tl.int32) + (u >= c5).to(tl.int32) +
        (u >= c6).to(tl.int32) + (u >= c7).to(tl.int32) + (u >= c8).to(tl.int32) +
        (u >= c9).to(tl.int32) + (u >= c10).to(tl.int32) + (u >= c11).to(tl.int32) +
        (u >= c12).to(tl.int32) + (u >= c13).to(tl.int32) + (u >= c14).to(tl.int32)
    )
    tl.store(samples_ptr + pid_b * S + s_offs, cnt.to(tl.int64), mask=s_mask, cache_modifier='.cs')


@triton.jit
def split_k8_s1_unrolled(logits_ptr, probs_ptr, scratch_ptr, V, W: tl.constexpr, G: tl.constexpr, N_ITERS: tl.constexpr):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = tl.arange(0, W)
    m1 = tl.zeros([W], dtype=tl.uint32)
    m2 = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid_b * V
    row_probs = probs_ptr + pid_b * V
    z = tl.zeros([W], dtype=tl.float32)
    stride: tl.constexpr = G * W
    if N_ITERS > 0:
        for c in tl.static_range(N_ITERS):
            offs = (c * G + pid_g) * W + t
            x = tl.load(row_logits + offs, eviction_policy='evict_first')
            tl.store(row_probs + offs, z, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = (ord16 << 16) | inv_idx
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            m2 = tl.maximum(m2, rem1)
            m1 = t1
    else:
        for base in range(pid_g * W, V, stride):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            m2 = tl.maximum(m2, rem1)
            m1 = t1

    top8 = tl.topk(m1, 8)
    k_offs = tl.arange(0, 8)
    best2 = tl.max(m2, axis=0)
    top8 = tl.where(k_offs == 7, tl.maximum(top8, best2), top8)
    tl.store(scratch_ptr + (pid_b * G + pid_g) * 8 + k_offs, top8.to(tl.int32, bitcast=True))


@triton.jit
def split_k8_s2_nodiv(scratch_ptr, uniforms_ptr, probs_ptr, samples_ptr, V, S, k, p, inv_temp, CAND_N: tl.constexpr, IS_S1: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, CAND_N)
    cand = tl.load(scratch_ptr + pid * CAND_N + offs).to(tl.uint32, bitcast=True)
    top1 = tl.topk(cand, 8)
    k_offs = tl.arange(0, 8)

    idx_u32 = 65535 - (top1 & 0xFFFF)
    idx = idx_u32.to(tl.int64)
    ord_out = top1 >> 16
    bits_out = tl.where((ord_out & 0x8000) != 0, ord_out & 0x7FFF, (~ord_out) | 0x8000).to(tl.int16)
    val = bits_out.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    cum = tl.cumsum(prob, axis=0)
    remove = ((cum - prob) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob = prob / tl.sum(prob, axis=0)
    tl.store(probs_ptr + pid * V + idx, prob, mask=k_offs < k)

    idx_key = tl.where(remove, 0xFFFF, idx_u32)
    packed32 = (idx_key << 16) | k_offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    s_idx = (sorted32 >> 16).to(tl.int64)
    src_pos = (sorted32 & 0xFFFF).to(tl.int32)
    s_prob = tl.gather(prob, src_pos, 0)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((~remove).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


@triton.jit
def split_131k_s1_fast(logits_ptr, probs_ptr, scratch_ptr, V, W: tl.constexpr, G: tl.constexpr, IS_EXACT_131K: tl.constexpr):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = tl.arange(0, W)
    row_logits = logits_ptr + pid_b * V
    row_probs = probs_ptr + pid_b * V
    z = tl.zeros([W], dtype=tl.float32)
    k_offs = tl.arange(0, 8)
    if IS_EXACT_131K:
        offs = pid_g * W + t
        x = tl.load(row_logits + offs, eviction_policy='evict_first')
        tl.store(row_probs + offs, z, cache_modifier='.cs')
        bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
        ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
        inv_idx = (65535 - t).to(tl.uint32)
        packed = (ord16 << 16) | inv_idx
        top8 = tl.topk(packed, 8)
        t_win = 65535 - (top8 & 0xFFFF)
        global_offs = pid_g.to(tl.uint32) * W + t_win
        ord_win = top8 >> 16
        packed64 = (ord_win.to(tl.uint64) << 32) | (~global_offs).to(tl.uint64)
        tl.store(scratch_ptr + (pid_b * G + pid_g) * 8 + k_offs, packed64.to(tl.int64, bitcast=True))
    else:
        m1 = tl.zeros([W], dtype=tl.uint32)
        m2 = tl.zeros([W], dtype=tl.uint32)
        stride = G * W
        c = 0
        for base in range(pid_g * W, V, stride):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            local_idx = c * W + t
            inv_local = (65535 - local_idx).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_local, tl.zeros([W], dtype=tl.uint32))
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            m2 = tl.maximum(m2, rem1)
            m1 = t1
            c += 1
        top8 = tl.topk(m1, 8)
        best2 = tl.max(m2, axis=0)
        top8 = tl.where(k_offs == 7, tl.maximum(top8, best2), top8)
        local_win = 65535 - (top8 & 0xFFFF)
        c_win = local_win // W
        t_win = local_win % W
        global_offs = (c_win * G + pid_g.to(tl.uint32)) * W + t_win
        ord_win = top8 >> 16
        packed64 = tl.where(top8 > 0, (ord_win.to(tl.uint64) << 32) | (~global_offs).to(tl.uint64), tl.zeros([8], dtype=tl.uint64))
        tl.store(scratch_ptr + (pid_b * G + pid_g) * 8 + k_offs, packed64.to(tl.int64, bitcast=True))


@triton.jit
def split_131k_s2_nodiv(scratch_ptr, uniforms_ptr, probs_ptr, samples_ptr, V, S, k, p, inv_temp, IS_S1: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, 256)
    packed = tl.load(scratch_ptr + pid * 256 + offs).to(tl.uint64, bitcast=True)
    top1 = tl.topk(packed, 8)
    k_offs = tl.arange(0, 8)

    idx_u32 = ~top1.to(tl.uint32)
    idx = idx_u32.to(tl.int64)
    ord_out = (top1 >> 32).to(tl.uint32)
    bits_out = tl.where((ord_out & 0x8000) != 0, ord_out & 0x7FFF, (~ord_out) | 0x8000).to(tl.int16)
    val = bits_out.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    cum = tl.cumsum(prob, axis=0)
    remove = ((cum - prob) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob = prob / tl.sum(prob, axis=0)
    tl.store(probs_ptr + pid * V + idx, prob, mask=k_offs < k)

    max_u32 = ~tl.zeros([8], dtype=tl.uint32)
    idx_for_sort = tl.where(remove, max_u32, idx_u32)
    packed32 = (idx_for_sort << 8) | k_offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    s_idx = (sorted32 >> 8).to(tl.int64)
    src_pos = (sorted32 & 0xFF).to(tl.int32)
    s_prob = tl.gather(prob, src_pos, 0)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((~remove).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


@triton.jit
def small_k_bf16_kernel(
    logits_ptr, uniforms_ptr, probs_ptr, samples_ptr,
    V, S, k, p, inv_temp,
    W: tl.constexpr, IS_S1: tl.constexpr
):
    pid = tl.program_id(0)
    t = tl.arange(0, W)
    m1 = tl.zeros([W], dtype=tl.uint32)
    m2 = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid * V
    row_probs = probs_ptr + pid * V
    z = tl.zeros([W], dtype=tl.float32)
    for base in range(0, V, W):
        offs = base + t
        mask = offs < V
        x = tl.load(row_logits + offs, mask=mask, other=-float('inf'))
        tl.store(row_probs + offs, z, mask=mask)
        bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
        ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
        inv_idx = (65535 - offs).to(tl.uint32)
        packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
        t1 = tl.maximum(m1, packed)
        rem1 = tl.minimum(m1, packed)
        m2 = tl.maximum(m2, rem1)
        m1 = t1

    k_offs = tl.arange(0, 8)
    top1 = tl.zeros([8], dtype=tl.uint32)
    for s in tl.static_range(8):
        best = tl.max(m1, axis=0)
        win = m1 == best
        m1 = tl.where(win, m2, m1)
        m2 = tl.where(win, 0, m2)
        top1 = tl.where(k_offs == s, best, top1)

    idx_u32 = 65535 - (top1 & 0xFFFF)
    idx = idx_u32.to(tl.int64)
    ord_out = top1 >> 16
    bits_out = tl.where((ord_out & 0x8000) != 0, ord_out & 0x7FFF, (~ord_out) | 0x8000).to(tl.int16)
    val = bits_out.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    cum = tl.cumsum(prob, axis=0)
    remove = ((cum - prob) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob = prob / tl.sum(prob, axis=0)
    tl.store(row_probs + idx, prob, mask=k_offs < k)

    idx_key = tl.where(remove, 0xFFFF, idx_u32)
    packed32 = (idx_key << 16) | k_offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    s_idx = (sorted32 >> 16).to(tl.int64)
    src_pos = (sorted32 & 0xFFFF).to(tl.int32)
    s_prob = tl.gather(prob, src_pos, 0)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((~remove).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


@triton.jit
def split_k100_s1_unrolled(logits_ptr, probs_ptr, scratch_ptr, V, W: tl.constexpr, G: tl.constexpr, N_ITERS: tl.constexpr):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = tl.arange(0, W)
    m1 = tl.zeros([W], dtype=tl.uint32)
    m2 = tl.zeros([W], dtype=tl.uint32)
    m3 = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid_b * V
    row_probs = probs_ptr + pid_b * V
    z = tl.zeros([W], dtype=tl.float32)
    stride: tl.constexpr = G * W
    if N_ITERS > 0:
        for c in tl.static_range(N_ITERS):
            offs = (c * G + pid_g) * W + t
            x = tl.load(row_logits + offs, eviction_policy='evict_first')
            tl.store(row_probs + offs, z, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = (ord16 << 16) | inv_idx
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            t2 = tl.maximum(m2, rem1)
            rem2 = tl.minimum(m2, rem1)
            m3 = tl.maximum(m3, rem2)
            m2 = t2
            m1 = t1
    else:
        for base in range(pid_g * W, V, stride):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            t2 = tl.maximum(m2, rem1)
            rem2 = tl.minimum(m2, rem1)
            m3 = tl.maximum(m3, rem2)
            m2 = t2
            m1 = t1

    top32 = tl.topk(m1, 32)
    top4 = tl.topk(m2, 4)
    best3 = tl.max(m3, axis=0)
    k_offs = tl.arange(0, 32)
    top4_rep = tl.reshape(tl.broadcast_to(top4[None, :], [8, 4]), [32])
    top32 = tl.where(k_offs >= 28, tl.maximum(top32, top4_rep), top32)
    top32 = tl.where(k_offs == 27, tl.maximum(top32, best3), top32)
    tl.store(scratch_ptr + (pid_b * G + pid_g) * 32 + k_offs, top32.to(tl.int32, bitcast=True))


@triton.jit
def split_k100_s2_nodiv(scratch_ptr, uniforms_ptr, probs_ptr, samples_ptr, V, S, k, p, inv_temp, IS_S1: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, 256)
    cand = tl.load(scratch_ptr + pid * 256 + offs).to(tl.uint32, bitcast=True)
    top1 = tl.topk(cand, 128)
    k_offs = tl.arange(0, 128)

    idx_u32 = 65535 - (top1 & 0xFFFF)
    idx = idx_u32.to(tl.int64)
    ord_out = top1 >> 16
    bits_out = tl.where((ord_out & 0x8000) != 0, ord_out & 0x7FFF, (~ord_out) | 0x8000).to(tl.int16)
    val = bits_out.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    cum = tl.cumsum(prob, axis=0)
    remove = ((cum - prob) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob = prob / tl.sum(prob, axis=0)
    tl.store(probs_ptr + pid * V + idx, prob, mask=k_offs < k)

    idx_key = tl.where(remove, 0xFFFF, idx_u32)
    packed32 = (idx_key << 16) | k_offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    s_idx = (sorted32 >> 16).to(tl.int64)
    src_pos = (sorted32 & 0xFFFF).to(tl.int32)
    s_prob = tl.gather(prob, src_pos, 0)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((~remove).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


@triton.jit
def b256_k100_nodiv(
    logits_ptr, uniforms_ptr, probs_ptr, samples_ptr,
    V, S, k, p, inv_temp,
    W: tl.constexpr, IS_S1: tl.constexpr, N_ITERS: tl.constexpr
):
    pid = tl.program_id(0)
    t = tl.arange(0, W)
    m1 = tl.zeros([W], dtype=tl.uint32)
    m2 = tl.zeros([W], dtype=tl.uint32)
    m3 = tl.zeros([W], dtype=tl.uint32)
    row_logits = logits_ptr + pid * V
    row_probs = probs_ptr + pid * V
    z = tl.zeros([W], dtype=tl.float32)
    if N_ITERS > 0:
        for c in tl.static_range(N_ITERS):
            offs = c * W + t
            x = tl.load(row_logits + offs, eviction_policy='evict_first')
            tl.store(row_probs + offs, z, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = (ord16 << 16) | inv_idx
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            t2 = tl.maximum(m2, rem1)
            rem2 = tl.minimum(m2, rem1)
            m3 = tl.maximum(m3, rem2)
            m2 = t2
            m1 = t1
    else:
        for base in range(0, V, W):
            offs = base + t
            mask = offs < V
            x = tl.load(row_logits + offs, mask=mask, other=-float('inf'), eviction_policy='evict_first')
            tl.store(row_probs + offs, z, mask=mask, cache_modifier='.cs')
            bits16 = x.to(tl.int16, bitcast=True).to(tl.uint32) & 0xFFFF
            ord16 = tl.where(bits16 <= 0x8000, (bits16 & 0x7FFF) | 0x8000, (~bits16) & 0x7FFF)
            inv_idx = (65535 - offs).to(tl.uint32)
            packed = tl.where(mask, (ord16 << 16) | inv_idx, tl.zeros([W], dtype=tl.uint32))
            t1 = tl.maximum(m1, packed)
            rem1 = tl.minimum(m1, packed)
            t2 = tl.maximum(m2, rem1)
            rem2 = tl.minimum(m2, rem1)
            m3 = tl.maximum(m3, rem2)
            m2 = t2
            m1 = t1

    top1 = tl.topk(m1, 128)
    top2 = tl.topk(m2, 16)
    top3 = tl.topk(m3, 4)
    k_offs = tl.arange(0, 128)
    top2_rep = tl.reshape(tl.broadcast_to(top2[None, :], [8, 16]), [128])
    top3_rep = tl.reshape(tl.broadcast_to(top3[None, :], [32, 4]), [128])
    top1 = tl.where(k_offs >= 108, top3_rep, top1)
    top1 = tl.where(k_offs >= 112, top2_rep, top1)
    top1 = tl.sort(top1, descending=True)

    idx_u32 = 65535 - (top1 & 0xFFFF)
    idx = idx_u32.to(tl.int64)
    ord_out = top1 >> 16
    bits_out = tl.where((ord_out & 0x8000) != 0, ord_out & 0x7FFF, (~ord_out) | 0x8000).to(tl.int16)
    val = bits_out.to(tl.bfloat16, bitcast=True).to(tl.float32) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    cum = tl.cumsum(prob, axis=0)
    remove = ((cum - prob) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob = prob / tl.sum(prob, axis=0)
    tl.store(row_probs + idx, prob, mask=k_offs < k)

    idx_key = tl.where(remove, 0xFFFF, idx_u32)
    packed32 = (idx_key << 16) | k_offs.to(tl.uint32)
    sorted32 = tl.sort(packed32, descending=False)
    s_idx = (sorted32 >> 16).to(tl.int64)
    src_pos = (sorted32 & 0xFFFF).to(tl.int32)
    s_prob = tl.gather(prob, src_pos, 0)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((~remove).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


@triton.jit
def topk_topp_fused_u64_kernel(
    logits_ptr, uniforms_ptr, probs_ptr, samples_ptr,
    V, S, k, p, inv_temp,
    W: tl.constexpr, K_PAD: tl.constexpr, IS_S1: tl.constexpr
):
    pid = tl.program_id(0)
    t = tl.arange(0, W)
    m1 = tl.zeros([W], dtype=tl.uint64)
    m2 = tl.zeros([W], dtype=tl.uint64)
    m3 = tl.zeros([W], dtype=tl.uint64)
    row_logits = logits_ptr + pid * V
    row_probs = probs_ptr + pid * V
    z = tl.zeros([W], dtype=tl.float32)
    sign_mask = tl.full([], 1, dtype=tl.uint32) << 31
    for base in range(0, V, W):
        offs = base + t
        mask = offs < V
        x = tl.load(row_logits + offs, mask=mask, other=-float('inf')).to(tl.float32) + 0.0
        tl.store(row_probs + offs, z, mask=mask)
        bits = x.to(tl.uint32, bitcast=True)
        ord32 = tl.where((bits & sign_mask) != 0, ~bits, bits | sign_mask)
        inv_idx = ~offs.to(tl.uint32)
        packed = tl.where(mask, (ord32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), tl.zeros([W], dtype=tl.uint64))
        t1 = tl.maximum(m1, packed)
        rem1 = tl.minimum(m1, packed)
        t2 = tl.maximum(m2, rem1)
        rem2 = tl.minimum(m2, rem1)
        m3 = tl.maximum(m3, rem2)
        m2 = t2
        m1 = t1

    top1 = tl.topk(m1, K_PAD)
    k_offs = tl.arange(0, K_PAD)
    thresh = tl.max(tl.where(k_offs == (k - 1), top1, 0), axis=0)
    s = K_PAD - 1
    best = tl.max(m2, axis=0)
    while (best > thresh) & (s >= k):
        win = m2 == best
        m2 = tl.where(win, m3, m2)
        m3 = tl.where(win, 0, m3)
        top1 = tl.where(k_offs == s, best, top1)
        s -= 1
        best = tl.max(m2, axis=0)

    if s < K_PAD - 1:
        top1 = tl.sort(top1, descending=True)

    idx = (~top1.to(tl.uint32)).to(tl.int64)
    ord_out = (top1 >> 32).to(tl.uint32)
    bits_out = tl.where((ord_out & sign_mask) != 0, ord_out ^ sign_mask, ~ord_out)
    val = bits_out.to(tl.float32, bitcast=True) * inv_temp
    val = tl.where(k_offs < k, val, -float('inf'))
    val_max = tl.max(val, axis=0)
    exp_val = tl.exp(val - val_max)
    prob = exp_val / tl.sum(exp_val, axis=0)
    prob_f64 = prob.to(tl.float64)
    cum_f64 = tl.cumsum(prob_f64, axis=0)
    remove = ((cum_f64 - prob_f64) >= p) | (k_offs >= k)
    prob = tl.where(remove, 0.0, prob)
    prob_f64 = prob.to(tl.float64)
    prob = (prob_f64 / tl.sum(prob_f64, axis=0)).to(tl.float32)
    tl.store(row_probs + idx, prob, mask=k_offs < k)

    max_u32 = ~tl.zeros([K_PAD], dtype=tl.uint32)
    idx_for_sort = tl.where(remove, max_u32, idx.to(tl.uint32)).to(tl.uint64)
    packed_ip = (idx_for_sort << 32) | prob.to(tl.uint32, bitcast=True).to(tl.uint64)
    sorted_ip = tl.sort(packed_ip, descending=False)
    s_idx = (sorted_ip >> 32).to(tl.int64)
    s_prob = sorted_ip.to(tl.uint32).to(tl.float32, bitcast=True)
    s_prob_f64 = s_prob.to(tl.float64)
    cum_f64 = tl.cumsum(s_prob_f64, axis=0)
    tot_f64 = tl.sum(s_prob_f64, axis=0)
    num_ret = tl.sum((s_prob > 0.0).to(tl.int32), axis=0)
    cum_f64 = tl.where(k_offs >= (num_ret - 1), 2.0, cum_f64)

    if IS_S1:
        u = tl.load(uniforms_ptr + pid).to(tl.float64) * tot_f64
        pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
        sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
        tl.store(samples_ptr + pid, sampled)
    else:
        for s_base in range(0, S):
            u = tl.load(uniforms_ptr + pid * S + s_base).to(tl.float64) * tot_f64
            pos = tl.sum((u >= cum_f64).to(tl.int32), axis=0)
            sampled = tl.sum(tl.where(k_offs == pos, s_idx, 0), axis=0)
            tl.store(samples_ptr + pid * S + s_base, sampled)


def run(inputs: dict[str, torch.Tensor | int | float]) -> tuple[torch.Tensor, ...]:
    logits = inputs['logits']
    uniforms = inputs['uniforms']
    B, V = logits.shape
    S = uniforms.shape[1]
    k = min(int(inputs['k']), V)
    p = float(inputs['p'])
    inv_temp = 1.0 / float(inputs['temperature'])
    dev = logits.device
    probs = torch.empty((B, V), dtype=torch.float32, device=dev)
    samples = torch.empty((B, S), dtype=torch.int64, device=dev)
    is_s1 = S == 1

    ws = WORKSPACE.get(dev)
    if ws is None:
        ws = (
            torch.empty((256, 256), dtype=torch.int32, device=dev),
            torch.empty((256, 256), dtype=torch.int64, device=dev),
        )
        WORKSPACE[dev] = ws
    scratch32, scratch64 = ws

    if k == 1:
        if S > 64 and V <= 16:
            k1_many_samples_fast[(triton.cdiv(S, 2048), B)](logits, probs, samples, V, S, 2048, num_warps=4)
        elif logits.dtype == torch.bfloat16 and V <= 65536 and B <= 16 and V >= 8192:
            if V <= 12288:
                n_iters = 3 if V == 12288 else 0
                k1_1stage_unrolled[(B,)](logits, probs, samples, V, S, 4096, is_s1, n_iters, num_warps=16)
            else:
                G = 16
                W = 512
                n_iters = 3 if V == 24576 else 0
                split_k1_s1_unrolled[(G, B)](logits, probs, scratch32, V, W, G, n_iters, num_warps=4)
                split_k1_s2[(B,)](scratch32, probs, samples, V, S, G, is_s1, num_warps=1)
        elif logits.dtype == torch.bfloat16 and V <= 65536:
            k1_1stage_unrolled[(B,)](logits, probs, samples, V, S, 4096, is_s1, 0, num_warps=16)
        else:
            k1_u64_kernel[(B,)](logits, probs, samples, V, S, 4096, is_s1, num_warps=16)
        return (probs, samples)

    if V == 16 and S > 64:
        v16_many_samples_fast[(triton.cdiv(S, 2048), B)](logits, uniforms, probs, samples, k, p, inv_temp, S, 2048, num_warps=4)
        return (probs, samples)

    if k <= 8 and logits.dtype == torch.bfloat16:
        if V <= 65536 and B <= 32 and V >= 8192:
            G = 8 if V <= 12288 else 16
            W = 512
            n_iters = 3 if V == G * W * 3 else 0
            split_k8_s1_unrolled[(G, B)](logits, probs, scratch32, V, W, G, n_iters, num_warps=4)
            split_k8_s2_nodiv[(B,)](scratch32, uniforms, probs, samples, V, S, k, p, inv_temp, G * 8, is_s1, num_warps=2)
        elif V > 65536:
            split_131k_s1_fast[(32, B)](logits, probs, scratch64, V, 4096, 32, V == 131072, num_warps=8)
            split_131k_s2_nodiv[(B,)](scratch64, uniforms, probs, samples, V, S, k, p, inv_temp, is_s1, num_warps=2)
        else:
            small_k_bf16_kernel[(B,)](logits, uniforms, probs, samples, V, S, k, p, inv_temp, 1024, is_s1, num_warps=16)
        return (probs, samples)

    if logits.dtype == torch.bfloat16 and V <= 65536:
        if B <= 32 and V >= 8192:
            G = 8
            W = 512
            n_iters = 3 if V == 12288 else (6 if V == 24576 else 0)
            split_k100_s1_unrolled[(G, B)](logits, probs, scratch32, V, W, G, n_iters, num_warps=4)
            split_k100_s2_nodiv[(B,)](scratch32, uniforms, probs, samples, V, S, k, p, inv_temp, is_s1, num_warps=2)
        elif V >= 8192:
            W = 1024
            n_iters = 8 if V == 8192 else 0
            b256_k100_nodiv[(B,)](logits, uniforms, probs, samples, V, S, k, p, inv_temp, W, is_s1, n_iters, num_warps=8)
        else:
            b256_k100_nodiv[(B,)](logits, uniforms, probs, samples, V, S, k, p, inv_temp, 1024, is_s1, 0, num_warps=8)
    else:
        K_PAD = 16 if k <= 8 else (32 if k <= 24 else 128)
        topk_topp_fused_u64_kernel[(B,)](logits, uniforms, probs, samples, V, S, k, p, inv_temp, 1024, K_PAD, is_s1, num_warps=16)
    return (probs, samples)
