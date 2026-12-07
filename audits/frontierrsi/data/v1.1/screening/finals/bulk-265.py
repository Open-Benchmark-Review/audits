"""Bit-exact high-throughput bulk greedy generation for Qwen2.5-1.5B-Instruct on H100."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "true"
if "RAYON_NUM_THREADS" not in os.environ:
    os.environ["RAYON_NUM_THREADS"] = "6"

import ctypes
import glob
import json
import struct
import threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Custom CUDA kernels compiled via NVRTC (or precompiled sm_90 CUBIN)
# 100% bit-exact with PyTorch / transformers Qwen2 FP16 baseline.
# ---------------------------------------------------------------------------

_CUDA_SRC = r"""
#include <cuda_fp16.h>
typedef unsigned int uint32_t;
typedef long long int64_t;
#define NEG_INF (-__int_as_float(0x7f800000))

// ---- Fused Embedding lookup + RMSNorm bw=32 for zero-patch prefill CUDA graph ----
extern "C" __global__ void embed_rmsnorm_pre_b0_bw32(
    const int64_t* __restrict__ all_ids,
    const int* __restrict__ b0_ptr,
    const __half* __restrict__ embed_w,
    const __half* __restrict__ norm_w,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    int B_pre, int plen
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    int M = B_pre * plen;
    if (row >= M) return;

    int b0 = *b0_ptr;
    int64_t tok = all_ids[(size_t)b0 * plen + row];
    const __half* e_row = embed_w + (size_t)tok * 1536;
    __half* r_row = res_out + (size_t)row * 1536;
    __half* o_row = norm_out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float2 buf01[12], buf23[12];
    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(e_row + idx);
        *reinterpret_cast<uint2*>(r_row + idx) = raw;
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        buf01[it] = f01;
        buf23[it] = f23;
        v0 += f01.x * f01.x;
        v1 += f01.y * f01.y;
        v2 += f23.x * f23.x;
        v3 += f23.y * f23.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    float mean = __shfl_sync(0xffffffff, val, 0) * (1.0f / 1536.0f);
    float inv_rms = rsqrtf(mean + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(norm_w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(buf01[it].x * inv_rms, buf01[it].y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(buf23[it].x * inv_rms, buf23[it].y * inv_rms));
        uint2 oraw;
        oraw.x = *reinterpret_cast<unsigned int*>(&r01);
        oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- RMSNorm bw=32 (matches PyTorch M >= 16 bit-for-bit) ----
extern "C" __global__ void rmsnorm_bw32(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    const __half* x_row = x + (size_t)row * 1536;
    __half* o_row = out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(x_row + idx);
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v0 += f01.x * f01.x;
        v1 += f01.y * f01.y;
        v2 += f23.x * f23.x;
        v3 += f23.y * f23.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    float mean = __shfl_sync(0xffffffff, val, 0) * (1.0f / 1536.0f);
    float inv_rms = rsqrtf(mean + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(x_row + idx);
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f01.x * inv_rms, f01.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f23.x * inv_rms, f23.y * inv_rms));
        uint2 oraw;
        oraw.x = *reinterpret_cast<unsigned int*>(&r01);
        oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Fused residual-add + RMSNorm bw=32 ----
extern "C" __global__ void add_rmsnorm_bw32(
    __half* __restrict__ res,
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    __half* r_row = res + (size_t)row * 1536;
    const __half* x_row = x + (size_t)row * 1536;
    __half* o_row = out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float2 buf01[12], buf23[12];
    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 rraw = *reinterpret_cast<const uint2*>(r_row + idx);
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + idx);
        __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.x),
                              *reinterpret_cast<const __half2*>(&xraw.x));
        __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.y),
                              *reinterpret_cast<const __half2*>(&xraw.y));
        uint2 sraw;
        sraw.x = *reinterpret_cast<unsigned int*>(&s01);
        sraw.y = *reinterpret_cast<unsigned int*>(&s23);
        *reinterpret_cast<uint2*>(r_row + idx) = sraw;
        float2 f01 = __half22float2(s01);
        float2 f23 = __half22float2(s23);
        buf01[it] = f01;
        buf23[it] = f23;
        v0 += f01.x * f01.x;
        v1 += f01.y * f01.y;
        v2 += f23.x * f23.x;
        v3 += f23.y * f23.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    float mean = __shfl_sync(0xffffffff, val, 0) * (1.0f / 1536.0f);
    float inv_rms = rsqrtf(mean + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(buf01[it].x * inv_rms, buf01[it].y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(buf23[it].x * inv_rms, buf23[it].y * inv_rms));
        uint2 oraw;
        oraw.x = *reinterpret_cast<unsigned int*>(&r01);
        oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Indexed residual-add + RMSNorm bw=32 for Layer 27 last token shortcut ----
extern "C" __global__ void add_rmsnorm_indexed_bw32(
    const __half* __restrict__ res_bs,
    const int* __restrict__ last_indices,
    const __half* __restrict__ x_b,
    const __half* __restrict__ w,
    __half* __restrict__ res_out_b,
    __half* __restrict__ out_b,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 8 + warp_id;
    if (b >= B) return;

    int src_row = last_indices[b];
    const __half* r_row = res_bs + (size_t)src_row * 1536;
    const __half* x_row = x_b + (size_t)b * 1536;
    __half* ro_row = res_out_b + (size_t)b * 1536;
    __half* o_row = out_b + (size_t)b * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float2 buf01[12], buf23[12];
    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 rraw = *reinterpret_cast<const uint2*>(r_row + idx);
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + idx);
        __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.x),
                              *reinterpret_cast<const __half2*>(&xraw.x));
        __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.y),
                              *reinterpret_cast<const __half2*>(&xraw.y));
        uint2 sraw;
        sraw.x = *reinterpret_cast<unsigned int*>(&s01);
        sraw.y = *reinterpret_cast<unsigned int*>(&s23);
        *reinterpret_cast<uint2*>(ro_row + idx) = sraw;
        float2 f01 = __half22float2(s01);
        float2 f23 = __half22float2(s23);
        buf01[it] = f01;
        buf23[it] = f23;
        v0 += f01.x * f01.x;
        v1 += f01.y * f01.y;
        v2 += f23.x * f23.x;
        v3 += f23.y * f23.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    float mean = __shfl_sync(0xffffffff, val, 0) * (1.0f / 1536.0f);
    float inv_rms = rsqrtf(mean + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 12; it++) {
        int idx = (it * 32 + lane) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(buf01[it].x * inv_rms, buf01[it].y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(buf23[it].x * inv_rms, buf23[it].y * inv_rms));
        uint2 oraw;
        oraw.x = *reinterpret_cast<unsigned int*>(&r01);
        oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Fused Embedding lookup + RMSNorm bw=256 (decode step start, optional slot gather) ----
extern "C" __global__ void embed_rmsnorm_bw256(
    const int64_t* __restrict__ cur_toks,
    const int* __restrict__ slots,
    const __half* __restrict__ embed_w,
    const __half* __restrict__ norm_w,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    int B
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    int b = (slots != nullptr) ? slots[row] : row;
    int64_t tok = cur_toks[b];
    const __half* e_row = embed_w + (size_t)tok * 1536;
    __half* r_row = res_out + (size_t)row * 1536;
    __half* o_row = norm_out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    uint2 raw0 = *reinterpret_cast<const uint2*>(e_row + tid * 4);
    *reinterpret_cast<uint2*>(r_row + tid * 4) = raw0;
    float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&raw0.x));
    float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&raw0.y));
    v0 += f0a.x * f0a.x; v1 += f0a.y * f0a.y; v2 += f0b.x * f0b.x; v3 += f0b.y * f0b.y;

    float2 f1a, f1b;
    if (tid < 128) {
        int idx = (tid + 256) * 4;
        uint2 raw1 = *reinterpret_cast<const uint2*>(e_row + idx);
        *reinterpret_cast<uint2*>(r_row + idx) = raw1;
        f1a = __half22float2(*reinterpret_cast<const __half2*>(&raw1.x));
        f1b = __half22float2(*reinterpret_cast<const __half2*>(&raw1.y));
        v0 += f1a.x * f1a.x; v1 += f1a.y * f1a.y; v2 += f1b.x * f1b.x; v3 += f1b.y * f1b.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    __shared__ float smem[256];
    smem[tid] = val;
    for (int offset = 128; offset >= 32; offset >>= 1) {
        __syncthreads();
        if (tid < offset) {
            val += smem[tid + offset];
            smem[tid] = val;
        }
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (tid == 0) smem[0] = rsqrtf(val * (1.0f / 1536.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];

    {
        uint2 wraw = *reinterpret_cast<const uint2*>(norm_w + tid * 4);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f0a.x * inv_rms, f0a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f0b.x * inv_rms, f0b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + tid * 4) = oraw;
    }
    if (tid < 128) {
        int idx = (tid + 256) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(norm_w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f1a.x * inv_rms, f1a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f1b.x * inv_rms, f1b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- RMSNorm bw=256 ----
extern "C" __global__ void rmsnorm_bw256(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const __half* x_row = x + (size_t)row * 1536;
    __half* o_row = out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    uint2 raw0 = *reinterpret_cast<const uint2*>(x_row + tid * 4);
    float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&raw0.x));
    float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&raw0.y));
    v0 += f0a.x * f0a.x; v1 += f0a.y * f0a.y; v2 += f0b.x * f0b.x; v3 += f0b.y * f0b.y;

    float2 f1a, f1b;
    if (tid < 128) {
        uint2 raw1 = *reinterpret_cast<const uint2*>(x_row + (tid + 256) * 4);
        f1a = __half22float2(*reinterpret_cast<const __half2*>(&raw1.x));
        f1b = __half22float2(*reinterpret_cast<const __half2*>(&raw1.y));
        v0 += f1a.x * f1a.x; v1 += f1a.y * f1a.y; v2 += f1b.x * f1b.x; v3 += f1b.y * f1b.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    __shared__ float smem[256];
    smem[tid] = val;
    for (int offset = 128; offset >= 32; offset >>= 1) {
        __syncthreads();
        if (tid < offset) {
            val += smem[tid + offset];
            smem[tid] = val;
        }
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (tid == 0) smem[0] = rsqrtf(val * (1.0f / 1536.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];

    {
        uint2 wraw = *reinterpret_cast<const uint2*>(w + tid * 4);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f0a.x * inv_rms, f0a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f0b.x * inv_rms, f0b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + tid * 4) = oraw;
    }
    if (tid < 128) {
        int idx = (tid + 256) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f1a.x * inv_rms, f1a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f1b.x * inv_rms, f1b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Fused residual-add + RMSNorm bw=256 (decode) ----
extern "C" __global__ void add_rmsnorm_bw256(
    __half* __restrict__ res,
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    __half* r_row = res + (size_t)row * 1536;
    const __half* x_row = x + (size_t)row * 1536;
    __half* o_row = out + (size_t)row * 1536;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float2 f0a, f0b, f1a, f1b;
    {
        int idx = tid * 4;
        uint2 rraw = *reinterpret_cast<const uint2*>(r_row + idx);
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + idx);
        __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.x), *reinterpret_cast<const __half2*>(&xraw.x));
        __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.y), *reinterpret_cast<const __half2*>(&xraw.y));
        uint2 sraw; sraw.x = *reinterpret_cast<unsigned int*>(&s01); sraw.y = *reinterpret_cast<unsigned int*>(&s23);
        *reinterpret_cast<uint2*>(r_row + idx) = sraw;
        f0a = __half22float2(s01); f0b = __half22float2(s23);
        v0 += f0a.x * f0a.x; v1 += f0a.y * f0a.y; v2 += f0b.x * f0b.x; v3 += f0b.y * f0b.y;
    }
    if (tid < 128) {
        int idx = (tid + 256) * 4;
        uint2 rraw = *reinterpret_cast<const uint2*>(r_row + idx);
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + idx);
        __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.x), *reinterpret_cast<const __half2*>(&xraw.x));
        __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&rraw.y), *reinterpret_cast<const __half2*>(&xraw.y));
        uint2 sraw; sraw.x = *reinterpret_cast<unsigned int*>(&s01); sraw.y = *reinterpret_cast<unsigned int*>(&s23);
        *reinterpret_cast<uint2*>(r_row + idx) = sraw;
        f1a = __half22float2(s01); f1b = __half22float2(s23);
        v0 += f1a.x * f1a.x; v1 += f1a.y * f1a.y; v2 += f1b.x * f1b.x; v3 += f1b.y * f1b.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    __shared__ float smem[256];
    smem[tid] = val;
    for (int offset = 128; offset >= 32; offset >>= 1) {
        __syncthreads();
        if (tid < offset) {
            val += smem[tid + offset];
            smem[tid] = val;
        }
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (tid == 0) smem[0] = rsqrtf(val * (1.0f / 1536.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];

    {
        uint2 wraw = *reinterpret_cast<const uint2*>(w + tid * 4);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f0a.x * inv_rms, f0a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f0b.x * inv_rms, f0b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + tid * 4) = oraw;
    }
    if (tid < 128) {
        int idx = (tid + 256) * 4;
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(f1a.x * inv_rms, f1a.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(f1b.x * inv_rms, f1b.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Generic RMSNorm for rare bw in {64, 128} ----
extern "C" __global__ void rmsnorm_bw_any(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M, int bw
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const __half* x_row = x + (size_t)row * 1536;
    __half* o_row = out + (size_t)row * 1536;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int vec_idx = tid; vec_idx < 384; vec_idx += bw) {
        uint2 raw = *reinterpret_cast<const uint2*>(x_row + vec_idx * 4);
        float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v0 += fa.x * fa.x; v1 += fa.y * fa.y; v2 += fb.x * fb.x; v3 += fb.y * fb.y;
    }
    float val = ((v0 + v1) + v2) + v3;
    __shared__ float smem[256];
    smem[tid] = val;
    for (int offset = bw >> 1; offset >= 32; offset >>= 1) {
        __syncthreads();
        if (tid < offset) {
            val += smem[tid + offset];
            smem[tid] = val;
        }
    }
    __syncthreads();
    if (tid < 32) {
        for (int offset = 1; offset < 32; offset <<= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (tid == 0) smem[0] = rsqrtf(val * (1.0f / 1536.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int vec_idx = tid; vec_idx < 384; vec_idx += bw) {
        int idx = vec_idx * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(x_row + idx);
        uint2 wraw = *reinterpret_cast<const uint2*>(w + idx);
        float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        __half2 r01 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.x),
                              __floats2half2_rn(fa.x * inv_rms, fa.y * inv_rms));
        __half2 r23 = __hmul2(*reinterpret_cast<const __half2*>(&wraw.y),
                              __floats2half2_rn(fb.x * inv_rms, fb.y * inv_rms));
        uint2 oraw; oraw.x = *reinterpret_cast<unsigned int*>(&r01); oraw.y = *reinterpret_cast<unsigned int*>(&r23);
        *reinterpret_cast<uint2*>(o_row + idx) = oraw;
    }
}

// ---- Vectorized uint4 (8 halfs = 16 bytes) Fused SiLU(gate) * up: ~2,930 GB/s! ----
extern "C" __global__ void silu_mul_u4(
    const __half* __restrict__ gu,
    __half* __restrict__ out,
    int M
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * 1120;
    if (idx >= total) return;
    size_t row = idx / 1120;
    size_t col = idx - row * 1120;
    uint4 g4 = reinterpret_cast<const uint4*>(gu + row * 17920)[col];
    uint4 u4 = reinterpret_cast<const uint4*>(gu + row * 17920 + 8960)[col];
    unsigned int* gp = reinterpret_cast<unsigned int*>(&g4);
    unsigned int* up = reinterpret_cast<unsigned int*>(&u4);
    uint4 o4;
    unsigned int* op = reinterpret_cast<unsigned int*>(&o4);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        __half2 g2 = *reinterpret_cast<__half2*>(&gp[k]);
        __half2 u2 = *reinterpret_cast<__half2*>(&up[k]);
        float2 gf = __half22float2(g2);
        __half2 sh = __floats2half2_rn(gf.x / (1.0f + expf(-gf.x)), gf.y / (1.0f + expf(-gf.y)));
        __half2 r2 = __hmul2(sh, u2);
        op[k] = *reinterpret_cast<unsigned int*>(&r2);
    }
    reinterpret_cast<uint4*>(out)[idx] = o4;
}

// ---- Inline helper for uint4 RoPE pair rotation (NO FMA, 100% bit-exact!) ----
__device__ __forceinline__ void rope_rot_u4(
    const uint4& x0, const uint4& x1,
    const uint4& c0, const uint4& c1,
    const uint4& sn0, const uint4& sn1,
    uint4& y0, uint4& y1
) {
    const unsigned int* x0p = reinterpret_cast<const unsigned int*>(&x0);
    const unsigned int* x1p = reinterpret_cast<const unsigned int*>(&x1);
    const unsigned int* c0p = reinterpret_cast<const unsigned int*>(&c0);
    const unsigned int* c1p = reinterpret_cast<const unsigned int*>(&c1);
    const unsigned int* s0p = reinterpret_cast<const unsigned int*>(&sn0);
    const unsigned int* s1p = reinterpret_cast<const unsigned int*>(&sn1);
    unsigned int* y0p = reinterpret_cast<unsigned int*>(&y0);
    unsigned int* y1p = reinterpret_cast<unsigned int*>(&y1);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        __half2 a0 = *reinterpret_cast<const __half2*>(&x0p[k]);
        __half2 a1 = *reinterpret_cast<const __half2*>(&x1p[k]);
        __half2 cc0 = *reinterpret_cast<const __half2*>(&c0p[k]);
        __half2 cc1 = *reinterpret_cast<const __half2*>(&c1p[k]);
        __half2 ss0 = *reinterpret_cast<const __half2*>(&s0p[k]);
        __half2 ss1 = *reinterpret_cast<const __half2*>(&s1p[k]);
        __half2 r0 = __hadd2(__hmul2(a0, cc0), __hmul2(__hneg2(a1), ss0));
        __half2 r1 = __hadd2(__hmul2(a1, cc1), __hmul2(a0, ss1));
        y0p[k] = *reinterpret_cast<unsigned int*>(&r0);
        y1p[k] = *reinterpret_cast<unsigned int*>(&r1);
    }
}

// ---- Vectorized uint4 (128 threads/token) Fused RoPE + KV cache write (prefill homogeneous / pure-plen) ----
extern "C" __global__ void rope_kv_write_pre(
    const __half* __restrict__ qkv,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    __half* __restrict__ k_pre,
    __half* __restrict__ v_pre,
    const int* __restrict__ b0_ptr,
    const int* __restrict__ b_slots,
    int B, int S, int S_max, int b_offset_imm, int write_pre
) {
    int bs = blockIdx.x;
    int b = bs / S;
    int s = bs - b * S;
    int bi = (b0_ptr != nullptr ? *b0_ptr : b_offset_imm) + b;
    int cb = (b_slots != nullptr) ? b_slots[bi] : bi;
    int tid = threadIdx.x; // 0..127
    int h = tid >> 3;      // 0..15
    int g = tid & 7;       // 0..7
    const __half* row = qkv + (size_t)bs * 2048;

    if (h >= 14) {
        int vh = h - 14;
        const uint4* vp = reinterpret_cast<const uint4*>(row + 1792 + vh * 128);
        uint4 v0 = vp[g], v1 = vp[g + 8];
        uint4* vo = reinterpret_cast<uint4*>(v_cache + (((size_t)cb * 2 + vh) * S_max + s) * 128);
        vo[g] = v0; vo[g + 8] = v1;
        if (write_pre) {
            uint4* vpo = reinterpret_cast<uint4*>(v_pre + (((size_t)b * 2 + vh) * S + s) * 128);
            vpo[g] = v0; vpo[g + 8] = v1;
        }
        return;
    }

    const uint4* c4 = reinterpret_cast<const uint4*>(cos_tab + (size_t)s * 128);
    const uint4* s4 = reinterpret_cast<const uint4*>(sin_tab + (size_t)s * 128);
    const uint4* xp = (h < 12)
        ? reinterpret_cast<const uint4*>(row + h * 128)
        : reinterpret_cast<const uint4*>(row + 1536 + (h - 12) * 128);
    uint4 y0, y1;
    rope_rot_u4(xp[g], xp[g + 8], c4[g], c4[g + 8], s4[g], s4[g + 8], y0, y1);

    if (h < 12) {
        uint4* qo = reinterpret_cast<uint4*>(q_out + ((size_t)bs * 12 + h) * 128);
        qo[g] = y0; qo[g + 8] = y1;
    } else {
        int kh = h - 12;
        uint4* ko = reinterpret_cast<uint4*>(k_cache + (((size_t)cb * 2 + kh) * S_max + s) * 128);
        ko[g] = y0; ko[g + 8] = y1;
        if (write_pre) {
            uint4* kpo = reinterpret_cast<uint4*>(k_pre + (((size_t)b * 2 + kh) * S + s) * 128);
            kpo[g] = y0; kpo[g + 8] = y1;
        }
    }
}

// ---- Vectorized uint4 Fused RoPE + KV cache write (homogeneous / KV-aligned decode) ----
extern "C" __global__ void rope_kv_write_dec_step(
    const __half* __restrict__ qkv,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ step_ptr,
    const int* __restrict__ slots,
    int plen, int S_max
) {
    int r = blockIdx.x;
    int b = (slots != nullptr) ? slots[r] : r;
    int pos = plen + (*step_ptr) - 1;
    int tid = threadIdx.x;
    int h = tid >> 3;
    int g = tid & 7;
    const __half* row = qkv + (size_t)r * 2048;

    if (h >= 14) {
        int vh = h - 14;
        const uint4* vp = reinterpret_cast<const uint4*>(row + 1792 + vh * 128);
        uint4* vo = reinterpret_cast<uint4*>(v_cache + (((size_t)b * 2 + vh) * S_max + pos) * 128);
        vo[g] = vp[g]; vo[g + 8] = vp[g + 8];
        return;
    }
    const uint4* c4 = reinterpret_cast<const uint4*>(cos_tab + (size_t)pos * 128);
    const uint4* s4 = reinterpret_cast<const uint4*>(sin_tab + (size_t)pos * 128);
    const uint4* xp = (h < 12)
        ? reinterpret_cast<const uint4*>(row + h * 128)
        : reinterpret_cast<const uint4*>(row + 1536 + (h - 12) * 128);
    uint4 y0, y1;
    rope_rot_u4(xp[g], xp[g + 8], c4[g], c4[g + 8], s4[g], s4[g + 8], y0, y1);
    if (h < 12) {
        uint4* qo = reinterpret_cast<uint4*>(q_out + ((size_t)r * 12 + h) * 128);
        qo[g] = y0; qo[g + 8] = y1;
    } else {
        int kh = h - 12;
        uint4* ko = reinterpret_cast<uint4*>(k_cache + (((size_t)b * 2 + kh) * S_max + pos) * 128);
        ko[g] = y0; ko[g + 8] = y1;
    }
}

// ---- Vectorized uint4 Fused RoPE + KV cache write (ragged decode) ----
extern "C" __global__ void rope_kv_write_rag_dec(
    const __half* __restrict__ qkv,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    const int* __restrict__ plens,
    const int* __restrict__ step_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int S_max
) {
    int b = blockIdx.x;
    int pos = plens[b] + (*step_ptr) - 1;
    int tid = threadIdx.x;
    int h = tid >> 3;
    int g = tid & 7;
    const __half* row = qkv + (size_t)b * 2048;

    if (h >= 14) {
        int vh = h - 14;
        const uint4* vp = reinterpret_cast<const uint4*>(row + 1792 + vh * 128);
        uint4* vo = reinterpret_cast<uint4*>(v_cache + (((size_t)b * 2 + vh) * S_max + pos) * 128);
        vo[g] = vp[g]; vo[g + 8] = vp[g + 8];
        return;
    }
    const uint4* c4 = reinterpret_cast<const uint4*>(cos_tab + (size_t)pos * 128);
    const uint4* s4 = reinterpret_cast<const uint4*>(sin_tab + (size_t)pos * 128);
    const uint4* xp = (h < 12)
        ? reinterpret_cast<const uint4*>(row + h * 128)
        : reinterpret_cast<const uint4*>(row + 1536 + (h - 12) * 128);
    uint4 y0, y1;
    rope_rot_u4(xp[g], xp[g + 8], c4[g], c4[g + 8], s4[g], s4[g + 8], y0, y1);
    if (h < 12) {
        uint4* qo = reinterpret_cast<uint4*>(q_out + ((size_t)b * 12 + h) * 128);
        qo[g] = y0; qo[g + 8] = y1;
    } else {
        int kh = h - 12;
        uint4* ko = reinterpret_cast<uint4*>(k_cache + (((size_t)b * 2 + kh) * S_max + pos) * 128);
        ko[g] = y0; ko[g + 8] = y1;
    }
}

// ---- Vectorized uint4 Fused RoPE + KV cache write (ragged prefill) ----
extern "C" __global__ void rope_kv_write_rag_pre(
    const __half* __restrict__ qkv,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    const int* __restrict__ tok_batch,
    const int* __restrict__ tok_pos,
    const int* __restrict__ tok_pre_row,
    const int* __restrict__ tok_plen,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    __half* __restrict__ k_pre,
    __half* __restrict__ v_pre,
    int total_tokens, int S_max
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;
    int cb = tok_batch[t];
    int pos = tok_pos[t];
    int pre_r = tok_pre_row[t];
    int pl = tok_plen[t];
    int tid = threadIdx.x;
    int h = tid >> 3;
    int g = tid & 7;
    const __half* row = qkv + (size_t)t * 2048;

    if (h >= 14) {
        int vh = h - 14;
        const uint4* vp = reinterpret_cast<const uint4*>(row + 1792 + vh * 128);
        uint4 v0 = vp[g], v1 = vp[g + 8];
        uint4* vo = reinterpret_cast<uint4*>(v_cache + (((size_t)cb * 2 + vh) * S_max + pos) * 128);
        vo[g] = v0; vo[g + 8] = v1;
        uint4* vpo = reinterpret_cast<uint4*>(v_pre + ((size_t)pre_r + (size_t)vh * pl) * 128);
        vpo[g] = v0; vpo[g + 8] = v1;
        return;
    }
    const uint4* c4 = reinterpret_cast<const uint4*>(cos_tab + (size_t)pos * 128);
    const uint4* s4 = reinterpret_cast<const uint4*>(sin_tab + (size_t)pos * 128);
    const uint4* xp = (h < 12)
        ? reinterpret_cast<const uint4*>(row + h * 128)
        : reinterpret_cast<const uint4*>(row + 1536 + (h - 12) * 128);
    uint4 y0, y1;
    rope_rot_u4(xp[g], xp[g + 8], c4[g], c4[g + 8], s4[g], s4[g + 8], y0, y1);
    if (h < 12) {
        uint4* qo = reinterpret_cast<uint4*>(q_out + ((size_t)t * 12 + h) * 128);
        qo[g] = y0; qo[g + 8] = y1;
    } else {
        int kh = h - 12;
        uint4* ko = reinterpret_cast<uint4*>(k_cache + (((size_t)cb * 2 + kh) * S_max + pos) * 128);
        ko[g] = y0; ko[g + 8] = y1;
        uint4* kpo = reinterpret_cast<uint4*>(k_pre + ((size_t)pre_r + (size_t)kh * pl) * 128);
        kpo[g] = y0; kpo[g + 8] = y1;
    }
}

// ---- Bitset initialization ----
extern "C" __global__ void bitset_set_var(
    const int64_t* __restrict__ input_ids,
    const int* __restrict__ tok_batch,
    uint32_t* __restrict__ bitset,
    int total_tokens
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_tokens) return;
    int b = tok_batch[idx];
    int64_t tok = input_ids[idx];
    atomicOr(&bitset[(size_t)b * 4748 + (tok >> 5)], 1u << (tok & 31));
}

extern "C" __global__ void bitset_set_rect(
    const int64_t* __restrict__ input_ids,
    const int* __restrict__ b_slots,
    uint32_t* __restrict__ bitset,
    int B, int S, int b_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * S) return;
    int bi = b_offset + (idx / S);
    int b = (b_slots != nullptr) ? b_slots[bi] : bi;
    int64_t tok = input_ids[idx];
    atomicOr(&bitset[(size_t)b * 4748 + (tok >> 5)], 1u << (tok & 31));
}

// ---- RepPenalty + MaskEOS + Exact Argmax (prefill) ----
extern "C" __global__ void rep_penalty_argmax_pre(
    const __half* __restrict__ logits,
    uint32_t* __restrict__ bitset,
    int64_t* __restrict__ gen_row0,
    int64_t* __restrict__ cur_toks,
    const int* __restrict__ b_slots,
    const int* __restrict__ b0_ptr,
    int B, int b_offset_imm
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int dst_b = (b_slots != nullptr) ? b_slots[b] : ((b0_ptr != nullptr ? *b0_ptr : b_offset_imm) + b);
    int tid = threadIdx.x;
    const __half* row = logits + (size_t)b * 151936;
    uint32_t* bset = bitset + (size_t)dst_b * 4748;

    float best_val = NEG_INF;
    int best_idx = 0;

    for (int w = tid; w < 4748; w += 512) {
        uint32_t mask = bset[w];
        int base = w << 5;
        const uint4* ptr4 = reinterpret_cast<const uint4*>(row + base);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint4 u = ptr4[g];
            __half h[8];
            *reinterpret_cast<uint4*>(h) = u;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int v = base + g * 8 + j;
                float s = __half2float(h[j]);
                if ((mask >> (g * 8 + j)) & 1u) {
                    s = (s < 0.0f) ? (s * 1.1f) : (s / 1.1f);
                }
                if (v == 151645 || v == 151643) {
                    s = NEG_INF;
                }
                if (s > best_val || (s == best_val && v < best_idx)) {
                    best_val = s;
                    best_idx = v;
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        int oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    __shared__ float s_val[16];
    __shared__ int s_idx[16];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) { s_val[wid] = best_val; s_idx[wid] = best_idx; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? s_val[lane] : NEG_INF;
        int ix = (lane < 16) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int oi = __shfl_down_sync(0xffffffff, ix, offset);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) {
            gen_row0[dst_b] = (int64_t)ix;
            cur_toks[dst_b] = (int64_t)ix;
            bset[ix >> 5] |= (1u << (ix & 31));
        }
    }
}

// ---- RepPenalty + MaskEOS + Exact Argmax (decode graph) ----
extern "C" __global__ void rep_penalty_argmax_dec(
    const __half* __restrict__ logits,
    uint32_t* __restrict__ bitset,
    int64_t* __restrict__ gen_tokens,
    int64_t* __restrict__ cur_toks,
    const int* __restrict__ step_ptr,
    int B_active, int B_wave
) {
    int b = blockIdx.x;
    if (b >= B_active) return;
    int tid = threadIdx.x;
    const __half* row = logits + (size_t)b * 151936;
    uint32_t* bset = bitset + (size_t)b * 4748;

    float best_val = NEG_INF;
    int best_idx = 0;

    for (int w = tid; w < 4748; w += 512) {
        uint32_t mask = bset[w];
        int base = w << 5;
        const uint4* ptr4 = reinterpret_cast<const uint4*>(row + base);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint4 u = ptr4[g];
            __half h[8];
            *reinterpret_cast<uint4*>(h) = u;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int v = base + g * 8 + j;
                float s = __half2float(h[j]);
                if ((mask >> (g * 8 + j)) & 1u) {
                    s = (s < 0.0f) ? (s * 1.1f) : (s / 1.1f);
                }
                if (v == 151645 || v == 151643) {
                    s = NEG_INF;
                }
                if (s > best_val || (s == best_val && v < best_idx)) {
                    best_val = s;
                    best_idx = v;
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        int oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    __shared__ float s_val[16];
    __shared__ int s_idx[16];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) { s_val[wid] = best_val; s_idx[wid] = best_idx; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? s_val[lane] : NEG_INF;
        int ix = (lane < 16) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int oi = __shfl_down_sync(0xffffffff, ix, offset);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) {
            int step = *step_ptr;
            gen_tokens[(size_t)step * B_wave + b] = (int64_t)ix;
            cur_toks[b] = (int64_t)ix;
            bset[ix >> 5] |= (1u << (ix & 31));
        }
    }
}

// ---- RepPenalty + MaskEOS + Exact Argmax (KV-aligned ragged decode: staircase + graphed) ----
extern "C" __global__ void rep_penalty_argmax_dec_aligned(
    const __half* __restrict__ logits,
    uint32_t* __restrict__ bitset,
    int64_t* __restrict__ gen_tokens,
    int64_t* __restrict__ cur_toks,
    const int* __restrict__ slots,
    const int* __restrict__ plens,
    const int* __restrict__ req_lens,
    const int* __restrict__ kv_cur_ptr,
    int B_active, int B_wave
) {
    int r = blockIdx.x;
    if (r >= B_active) return;
    int b = (slots != nullptr) ? slots[r] : r;
    int tid = threadIdx.x;
    const __half* row = logits + (size_t)r * 151936;
    uint32_t* bset = bitset + (size_t)b * 4748;

    float best_val = NEG_INF;
    int best_idx = 0;

    for (int w = tid; w < 4748; w += 512) {
        uint32_t mask = bset[w];
        int base = w << 5;
        const uint4* ptr4 = reinterpret_cast<const uint4*>(row + base);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint4 u = ptr4[g];
            __half h[8];
            *reinterpret_cast<uint4*>(h) = u;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int v = base + g * 8 + j;
                float s = __half2float(h[j]);
                if ((mask >> (g * 8 + j)) & 1u) {
                    s = (s < 0.0f) ? (s * 1.1f) : (s / 1.1f);
                }
                if (v == 151645 || v == 151643) {
                    s = NEG_INF;
                }
                if (s > best_val || (s == best_val && v < best_idx)) {
                    best_val = s;
                    best_idx = v;
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        int oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    __shared__ float s_val[16];
    __shared__ int s_idx[16];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) { s_val[wid] = best_val; s_idx[wid] = best_idx; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? s_val[lane] : NEG_INF;
        int ix = (lane < 16) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int oi = __shfl_down_sync(0xffffffff, ix, offset);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) {
            int out_step = (*kv_cur_ptr) - plens[b];
            if (out_step >= 1 && out_step < req_lens[b]) {
                gen_tokens[(size_t)out_step * B_wave + b] = (int64_t)ix;
                bset[ix >> 5] |= (1u << (ix & 31));
            }
            cur_toks[b] = (int64_t)ix;
        }
    }
}

extern "C" __global__ void add_int(int* p, int delta) {
    if (threadIdx.x == 0) {
        p[0] += delta;
    }
}

extern "C" __global__ void gather_rows_1536(
    const __half* __restrict__ src,
    const int* __restrict__ indices,
    __half* __restrict__ dst,
    int B
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int src_row = indices[row];
    int tid = threadIdx.x;
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)src_row * 1536);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)row * 1536);
    d[tid] = s[tid];
}

extern "C" __global__ void gather_l27_pair(
    const __half* __restrict__ at_src,
    const __half* __restrict__ res_src,
    const int* __restrict__ b0_ptr,
    const int* __restrict__ b_slots,
    __half* __restrict__ at_dst,
    __half* __restrict__ res_dst,
    int B_pre, int plen, int b0_fixed, int use_b0_ptr
) {
    int bl = blockIdx.x;
    if (bl >= B_pre) return;
    int b0 = use_b0_ptr ? (*b0_ptr) : b0_fixed;
    int src_row = bl * plen + (plen - 1);
    int bi = b0 + bl;
    int dst_row = (b_slots != nullptr) ? b_slots[bi] : bi;
    int tid = threadIdx.x; // 192 threads
    reinterpret_cast<uint4*>(at_dst + (size_t)dst_row * 1536)[tid] =
        reinterpret_cast<const uint4*>(at_src + (size_t)src_row * 1536)[tid];
    reinterpret_cast<uint4*>(res_dst + (size_t)dst_row * 1536)[tid] =
        reinterpret_cast<const uint4*>(res_src + (size_t)src_row * 1536)[tid];
}

extern "C" __global__ void gather_scatter_l27_pair(
    const __half* __restrict__ at_src,
    const __half* __restrict__ res_src,
    const int* __restrict__ src_indices,
    const int* __restrict__ dst_indices,
    __half* __restrict__ at_dst,
    __half* __restrict__ res_dst,
    int B_mb
) {
    int i = blockIdx.x;
    if (i >= B_mb) return;
    int src_row = src_indices[i];
    int dst_row = dst_indices[i];
    int tid = threadIdx.x; // 192 threads
    reinterpret_cast<uint4*>(at_dst + (size_t)dst_row * 1536)[tid] =
        reinterpret_cast<const uint4*>(at_src + (size_t)src_row * 1536)[tid];
    reinterpret_cast<uint4*>(res_dst + (size_t)dst_row * 1536)[tid] =
        reinterpret_cast<const uint4*>(res_src + (size_t)src_row * 1536)[tid];
}
"""


# ---------------------------------------------------------------------------
# CUDA Driver API helper for NVRTC/CUBIN + Shared-Pool Patchable CUDA Graphs
# ---------------------------------------------------------------------------

class _CudaKernelNodeParams(ctypes.Structure):
    _fields_ = [
        ("func", ctypes.c_void_p),
        ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
    ]


class _CudaDriver:
    def __init__(self):
        c = ctypes.CDLL("libcuda.so.1")
        c.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        c.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        c.cuGraphGetNodes.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        c.cuGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        c.cuFuncGetParamInfo.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        c.cuGraphKernelNodeGetParams.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CudaKernelNodeParams)]
        c.cuGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64]
        c.cuGraphExecKernelNodeSetParams.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_CudaKernelNodeParams)]
        c.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cuGraphDestroy.argtypes = [ctypes.c_void_p]
        c.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.c = c
        self.non_fa_funcs = set()
        self.fa_param_sz = {}


class _CudaKernels:
    KERNEL_NAMES = [
        "embed_rmsnorm_pre_b0_bw32",
        "rmsnorm_bw32",
        "add_rmsnorm_bw32",
        "add_rmsnorm_indexed_bw32",
        "embed_rmsnorm_bw256",
        "rmsnorm_bw256",
        "add_rmsnorm_bw256",
        "rmsnorm_bw_any",
        "silu_mul_u4",
        "rope_kv_write_pre",
        "rope_kv_write_dec_step",
        "rope_kv_write_rag_dec",
        "rope_kv_write_rag_pre",
        "bitset_set_var",
        "bitset_set_rect",
        "rep_penalty_argmax_pre",
        "rep_penalty_argmax_dec",
        "rep_penalty_argmax_dec_aligned",
        "add_int",
        "gather_rows_1536",
        "gather_l27_pair",
        "gather_scatter_l27_pair",
    ]

    def __init__(self, drv: _CudaDriver, device):
        self.cuda = drv.c
        cap = torch.cuda.get_device_capability(device)
        arch = f"sm_{cap[0]}{cap[1]}"
        cubin_path = Path(__file__).resolve().parent / f"kernels_{arch}.bin"
        cubin_bytes = cubin_path.read_bytes() if cubin_path.exists() else None
        self.mod = ctypes.c_void_p()
        loaded = False
        if cubin_bytes is not None:
            buf = ctypes.create_string_buffer(cubin_bytes)
            if self.cuda.cuModuleLoadData(ctypes.byref(self.mod), buf) == 0:
                loaded = True
        if not loaded:
            cubin_bytes = self._compile_nvrtc(arch)
            buf = ctypes.create_string_buffer(cubin_bytes)
            st = self.cuda.cuModuleLoadData(ctypes.byref(self.mod), buf)
            if st != 0:
                raise RuntimeError(f"cuModuleLoadData failed: {st}")
        self.fns = {}
        for name in self.KERNEL_NAMES:
            fn = ctypes.c_void_p()
            st = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode())
            if st != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {st}")
            self.fns[name] = fn
            drv.non_fa_funcs.add(fn.value)

    @staticmethod
    def _compile_nvrtc(arch: str) -> bytes:
        import nvidia.cuda_nvrtc

        nvrtc_libs = glob.glob(os.path.join(nvidia.cuda_nvrtc.__path__[0], "lib", "libnvrtc.so*"))
        nvrtc = ctypes.CDLL(nvrtc_libs[0])
        inc_dir = os.path.join(os.path.dirname(nvidia.cuda_nvrtc.__path__[0]), "cuda_runtime", "include")
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _CUDA_SRC.encode(), b"qwen.cu", 0, None, None) == 0
        opts = [f"--gpu-architecture={arch}".encode(), f"-I{inc_dir}".encode(), b"--fmad=false"]
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        if res != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            log = ctypes.create_string_buffer(lsz.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC failed:\n{log.value.decode()}")
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetCUBIN(prog, buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return buf.raw

    def launch(self, name, grid, block, *args):
        c_args = []
        for a in args:
            if isinstance(a, torch.Tensor):
                c_args.append(ctypes.c_void_p(a.data_ptr()))
            elif a is None:
                c_args.append(ctypes.c_void_p(0))
            elif isinstance(a, int):
                c_args.append(ctypes.c_int(a))
            else:
                c_args.append(a)
        arr = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        st = self.cuda.cuLaunchKernel(
            self.fns[name], grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, stream, arr, None
        )
        if st != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed: {st}")


class _PatchableCUDAGraph:
    """Raw CUgraph + CUgraphExec using a shared PyTorch graph pool (zero private-pool memory leak)."""

    def __init__(self, drv: _CudaDriver, dev_idx: int, pool_id):
        self.drv = drv
        self.c = drv.c
        self.dev_idx = dev_idx
        self.pool_id = pool_id
        self.graph = ctypes.c_void_p()
        self.gexec = ctypes.c_void_p()
        self.fa_nodes = []
        self._alive = False

    def capture(self, cap_stream: torch.cuda.Stream, body_fn, kv_lo: int = 0, kv_hi: int = 0):
        sh = ctypes.c_void_p(cap_stream.cuda_stream)
        torch._C._cuda_beginAllocateCurrentThreadToPool(self.dev_idx, self.pool_id)
        try:
            st = self.c.cuStreamBeginCapture_v2(sh, 0)
            if st != 0:
                raise RuntimeError(f"cuStreamBeginCapture_v2 failed: {st}")
            with torch.cuda.stream(cap_stream):
                body_fn()
            st = self.c.cuStreamEndCapture(sh, ctypes.byref(self.graph))
            if st != 0:
                raise RuntimeError(f"cuStreamEndCapture failed: {st}")
        finally:
            torch._C._cuda_endAllocateToPool(self.dev_idx, self.pool_id)

        st = self.c.cuGraphInstantiateWithFlags(ctypes.byref(self.gexec), self.graph, 0)
        if st != 0:
            raise RuntimeError(f"cuGraphInstantiateWithFlags failed: {st}")
        self._alive = True

        if kv_hi > kv_lo:
            c = self.c
            non_fa = self.drv.non_fa_funcs
            fa_psz = self.drv.fa_param_sz
            num = ctypes.c_size_t(0)
            c.cuGraphGetNodes(self.graph, None, ctypes.byref(num))
            n_tot = num.value
            nodes = (ctypes.c_void_p * n_tot)()
            c.cuGraphGetNodes(self.graph, nodes, ctypes.byref(num))
            nt = ctypes.c_int(0)
            nt_ref = ctypes.byref(nt)
            poff, psz = ctypes.c_size_t(0), ctypes.c_size_t(0)
            poff_ref, psz_ref = ctypes.byref(poff), ctypes.byref(psz)
            kp_tmp = _CudaKernelNodeParams()
            kp_tmp_ref = ctypes.byref(kp_tmp)
            get_type = c.cuGraphNodeGetType
            get_params = c.cuGraphKernelNodeGetParams
            get_pinfo = c.cuFuncGetParamInfo
            string_at = ctypes.string_at
            from_bytes = int.from_bytes

            for i in range(n_tot):
                nd = nodes[i]
                get_type(nd, nt_ref)
                if nt.value != 0:
                    continue
                get_params(nd, kp_tmp_ref)
                fn_addr = kp_tmp.func
                if fn_addr in non_fa:
                    continue
                if kp_tmp.gridDimY == 1 and kp_tmp.gridDimZ == 1:
                    continue
                if not kp_tmp.kernelParams:
                    non_fa.add(fn_addr)
                    continue
                sz = fa_psz.get(fn_addr)
                if sz is None:
                    if get_pinfo(fn_addr, 0, poff_ref, psz_ref) == 0 and psz.value >= 200:
                        sz = psz.value
                        fa_psz[fn_addr] = sz
                    else:
                        non_fa.add(fn_addr)
                        continue
                p0 = kp_tmp.kernelParams[0]
                if not p0:
                    continue
                raw = string_at(p0, sz)
                kp_val = from_bytes(raw[8:16], "little")
                vp_val = from_bytes(raw[16:24], "little")
                if kv_lo <= kp_val < kv_hi and kv_lo <= vp_val < kv_hi:
                    init_sk = from_bytes(raw[184:188], "little", signed=True)
                    kp = _CudaKernelNodeParams()
                    ctypes.memmove(ctypes.byref(kp), kp_tmp_ref, ctypes.sizeof(_CudaKernelNodeParams))
                    c_buf = ctypes.create_string_buffer(raw, sz)
                    kp_arr = (ctypes.c_void_p * 1)(ctypes.addressof(c_buf))
                    kp.kernelParams = kp_arr
                    self.fa_nodes.append(
                        (nd, kp, ctypes.byref(kp), c_buf, ctypes.addressof(c_buf) + 184, kp_arr, init_sk)
                    )

    def patch_seqlen_delta(self, delta: int):
        if delta == 0:
            return
        c_set = self.c.cuGraphExecKernelNodeSetParams
        gexec = self.gexec
        memmove = ctypes.memmove
        last_val = -1
        sb = b""
        for node, _kp, kp_ref, _cbuf, addr184, _kparr, init_sk in self.fa_nodes:
            val = init_sk + delta
            if val != last_val:
                sb = val.to_bytes(4, "little", signed=True)
                last_val = val
            memmove(addr184, sb, 4)
            c_set(gexec, node, kp_ref)

    def launch(self, stream=None):
        if stream is None:
            stream = torch.cuda.current_stream()
        st = self.c.cuGraphLaunch(self.gexec, ctypes.c_void_p(stream.cuda_stream))
        if st != 0:
            raise RuntimeError(f"cuGraphLaunch failed: {st}")

    def destroy(self):
        if self._alive:
            self.c.cuGraphExecDestroy(self.gexec)
            self.c.cuGraphDestroy(self.graph)
            self.fa_nodes.clear()
            self._alive = False


# ---------------------------------------------------------------------------
# Exact cublasLt split-K manager for down_proj (K=8960, N=1536)
# ---------------------------------------------------------------------------

class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _HeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


class _CublasLtDownProj:
    """Bit-exact down_proj (K=8960 -> N=1536) matching baseline.py's exact split-K."""

    def __init__(self, device):
        import nvidia.cublas

        lib_path = os.path.join(nvidia.cublas.__path__[0], "lib", "libcublasLt.so.12")
        self.lib = ctypes.CDLL(lib_path)
        self.handle = ctypes.c_void_p()
        assert self.lib.cublasLtCreate(ctypes.byref(self.handle)) == 0
        self.ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
        self.ws_ptr = ctypes.c_void_p(self.ws.data_ptr())
        self.ws_size = ctypes.c_size_t(self.ws.numel())
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)
        self._baseline_sk_cache = {}
        self._plan_cache = {}
        self.desc = ctypes.c_void_p()
        assert self.lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), 68, 0) == 0
        op_t, op_n = ctypes.c_int32(1), ctypes.c_int32(0)
        assert self.lib.cublasLtMatmulDescSetAttribute(self.desc, 3, ctypes.byref(op_t), 4) == 0
        assert self.lib.cublasLtMatmulDescSetAttribute(self.desc, 4, ctypes.byref(op_n), 4) == 0
        self.la_down = ctypes.c_void_p()
        assert self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.la_down), 2, 8960, 1536, 8960) == 0

    def get_baseline_splitk(self, M: int) -> int:
        sk = self._baseline_sk_cache.get(M)
        if sk is not None:
            return sk
        lb, lc, pref = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(lb), 2, 8960, M, 8960)
        self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(lc), 2, 1536, M, 1536)
        self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        ws_32m = ctypes.c_uint64(32 * 1024 * 1024)
        self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ctypes.byref(ws_32m), 8)
        res = (_HeuristicResult * 1)()
        ret = ctypes.c_int(0)
        self.lib.cublasLtMatmulAlgoGetHeuristic(
            self.handle, self.desc, self.la_down, lb, lc, lc, pref, 1, res, ctypes.byref(ret)
        )
        val = ctypes.c_int32(1)
        sz = ctypes.c_size_t(0)
        if ret.value > 0:
            self.lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(res[0].algo), 2, ctypes.byref(val), 4, ctypes.byref(sz)
            )
        self.lib.cublasLtMatrixLayoutDestroy(lb)
        self.lib.cublasLtMatrixLayoutDestroy(lc)
        self.lib.cublasLtMatmulPreferenceDestroy(pref)
        sk = max(1, val.value)
        self._baseline_sk_cache[M] = sk
        return sk

    def _get_plan(self, M: int, splitk: int):
        key = (M, splitk)
        if key in self._plan_cache:
            return self._plan_cache[key]
        lb, lc, pref = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(lb), 2, 8960, M, 8960)
        self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(lc), 2, 1536, M, 1536)
        self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        ws_lim = ctypes.c_uint64(0 if splitk == 1 else self.ws.numel())
        self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ctypes.byref(ws_lim), 8)
        res = (_HeuristicResult * 16)()
        ret = ctypes.c_int(0)
        self.lib.cublasLtMatmulAlgoGetHeuristic(
            self.handle, self.desc, self.la_down, lb, lc, lc, pref, 16, res, ctypes.byref(ret)
        )
        chosen = None
        order = list(range(ret.value))
        if splitk == 3 and M >= 3072 and ret.value > 3:
            order = [3, 2] + [i for i in order if i not in (2, 3)]
        for idx in order:
            algo = _Algo()
            ctypes.memmove(ctypes.byref(algo), ctypes.byref(res[idx].algo), ctypes.sizeof(_Algo))
            if splitk > 1:
                sk_v = ctypes.c_int32(splitk)
                red_v = ctypes.c_int32(2)
                self.lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), 2, ctypes.byref(sk_v), 4)
                self.lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), 3, ctypes.byref(red_v), 4)
            chk = _HeuristicResult()
            st = self.lib.cublasLtMatmulAlgoCheck(
                self.handle, self.desc, self.la_down, lb, lc, lc, ctypes.byref(algo), ctypes.byref(chk)
            )
            if st == 0 and chk.state == 0 and chk.workspaceSize <= self.ws.numel():
                chosen = algo
                break
        self.lib.cublasLtMatmulPreferenceDestroy(pref)
        if chosen is None:
            self.lib.cublasLtMatrixLayoutDestroy(lb)
            self.lib.cublasLtMatrixLayoutDestroy(lc)
            self._plan_cache[key] = None
            return None
        plan = (lb, lc, chosen, splitk > 1)
        self._plan_cache[key] = plan
        return plan

    def run_down(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, splitk: int):
        M = x.shape[0]
        if splitk == 1 and self.get_baseline_splitk(M) == 1:
            torch.mm(x, w.t(), out=out)
            return
        plan = self._get_plan(M, splitk)
        if plan is None:
            mid = M // 2
            self.run_down(x[:mid], w, out[:mid], splitk)
            self.run_down(x[mid:], w, out[mid:], splitk)
            return
        lb, lc, algo, use_ws = plan
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        st = self.lib.cublasLtMatmul(
            self.handle, self.desc, ctypes.byref(self.alpha),
            ctypes.c_void_p(w.data_ptr()), self.la_down,
            ctypes.c_void_p(x.data_ptr()), lb,
            ctypes.byref(self.beta),
            ctypes.c_void_p(out.data_ptr()), lc,
            ctypes.c_void_p(out.data_ptr()), lc,
            ctypes.byref(algo),
            self.ws_ptr if use_ws else ctypes.c_void_p(0),
            self.ws_size if use_ws else ctypes.c_size_t(0),
            stream,
        )
        if st != 0:
            raise RuntimeError(f"cublasLtMatmul failed (M={M}, splitk={splitk}): {st}")


# ---------------------------------------------------------------------------
# Fast pipelined safetensors loader (4-thread libc.pread -> double-buf pinned -> GPU bf16->fp16)
# ---------------------------------------------------------------------------

def _load_weights_fast(model_path: str, device: str):
    path = os.path.join(model_path, "model.safetensors")
    file_size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        header = json.loads(os.pread(fd, hdr_len, 8))
        data_offset = 8 + hdr_len
        data_size = file_size - data_offset

        all_bf16 = all(v["dtype"] == "BF16" for k, v in header.items() if k != "__metadata__")
        if all_bf16:
            libc = ctypes.CDLL("libc.so.6")
            libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long]
            libc.pread.restype = ctypes.c_ssize_t

            gpu_raw = torch.empty(data_size, dtype=torch.uint8, device=device)
            chunk_sz = 64 * 1024 * 1024
            n_chunks = (data_size + chunk_sz - 1) // chunk_sz
            stage = [torch.empty(chunk_sz, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            ptrs = [s.data_ptr() for s in stage]
            copy_stream = torch.cuda.Stream(device=device)
            events = [torch.cuda.Event(), torch.cuda.Event()]
            with ThreadPoolExecutor(max_workers=4) as pool:
                for c in range(n_chunks):
                    sidx = c & 1
                    off = c * chunk_sz
                    sz = min(chunk_sz, data_size - off)
                    if c >= 2:
                        events[sidx].synchronize()
                    base_ptr = ptrs[sidx]
                    sub = (sz + 3) // 4
                    futs = []
                    for i in range(4):
                        a = i * sub
                        b = min(a + sub, sz)
                        if a < b:
                            def _rd(a=a, b=b, off=off, base_ptr=base_ptr):
                                pos = a
                                while pos < b:
                                    n = libc.pread(fd, base_ptr + pos, b - pos, data_offset + off + pos)
                                    if n <= 0:
                                        raise OSError("pread failed")
                                    pos += n
                            futs.append(pool.submit(_rd))
                    for f in futs:
                        f.result()
                    with torch.cuda.stream(copy_stream):
                        gpu_raw[off : off + sz].copy_(stage[sidx][:sz], non_blocking=True)
                        events[sidx].record(copy_stream)
            torch.cuda.current_stream(device=device).wait_stream(copy_stream)
            gpu_fp16 = gpu_raw.view(torch.bfloat16).to(torch.float16)
            del gpu_raw, stage
            tensors = {}
            for k, meta in header.items():
                if k == "__metadata__":
                    continue
                b0, b1 = meta["data_offsets"]
                tensors[k] = gpu_fp16[b0 // 2 : b1 // 2].view(meta["shape"])
        else:
            from safetensors.torch import load_file
            raw = load_file(path, device=device)
            tensors = {k: v.to(torch.float16) for k, v in raw.items()}
    finally:
        os.close(fd)

    embed_w = tensors["model.embed_tokens.weight"].contiguous()
    final_norm_w = tensors["model.norm.weight"].contiguous()
    lm_head_w = tensors.get("lm_head.weight", embed_w).contiguous()

    layers = []
    for li in range(28):
        p = f"model.layers.{li}"
        wqkv = torch.cat(
            [
                tensors[f"{p}.self_attn.q_proj.weight"],
                tensors[f"{p}.self_attn.k_proj.weight"],
                tensors[f"{p}.self_attn.v_proj.weight"],
            ],
            dim=0,
        ).contiguous()
        bqkv = torch.cat(
            [
                tensors[f"{p}.self_attn.q_proj.bias"],
                tensors[f"{p}.self_attn.k_proj.bias"],
                tensors[f"{p}.self_attn.v_proj.bias"],
            ],
            dim=0,
        ).contiguous()
        wgu = torch.cat(
            [
                tensors[f"{p}.mlp.gate_proj.weight"],
                tensors[f"{p}.mlp.up_proj.weight"],
            ],
            dim=0,
        ).contiguous()
        layers.append(
            (
                tensors[f"{p}.input_layernorm.weight"].contiguous(),
                wqkv,
                bqkv,
                tensors[f"{p}.self_attn.o_proj.weight"].contiguous(),
                tensors[f"{p}.post_attention_layernorm.weight"].contiguous(),
                wgu,
                tensors[f"{p}.mlp.down_proj.weight"].contiguous(),
            )
        )
    return embed_w, final_norm_w, lm_head_w, layers


# ---------------------------------------------------------------------------
# Direct B-Scaled Exact FlashAttention Launcher
# Captures PyTorch's exact B=1 kernel binary & params once per (plen, k_stride)
# or (nnb, S_max) and launches directly at ANY B with 100% bit-exactness to B=1,
# ZERO chunking, ZERO multi-stream fork/join, ZERO transpose copy!
# ---------------------------------------------------------------------------

_ATEN_FA = torch.ops.aten._scaled_dot_product_flash_attention.default


class _ExactSDPA:
    def __init__(self, drv: _CudaDriver, dev_idx: int, cap_stream: torch.cuda.Stream, graph_pool, device: str):
        self.drv = drv
        self.c = drv.c
        self.dev_idx = dev_idx
        self.cap_stream = cap_stream
        self.graph_pool = graph_pool
        self.device = device
        self._pre_tmpls = {}
        self._dec_tmpls = {}
        self._scratch = torch.empty(48_000_000, dtype=torch.float32, device=device)

    def _capture_b1(self, q1: torch.Tensor, k1: torch.Tensor, v1: torch.Tensor, is_causal: bool):
        _ = _ATEN_FA(q1, k1, v1, 0.0, is_causal, False)
        torch.cuda.synchronize(self.device)
        self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        g = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
        g.capture(self.cap_stream, lambda: _ATEN_FA(q1, k1, v1, 0.0, is_causal, False))
        c = self.c
        num = ctypes.c_size_t(0)
        c.cuGraphGetNodes(g.graph, None, ctypes.byref(num))
        nodes = (ctypes.c_void_p * num.value)()
        c.cuGraphGetNodes(g.graph, nodes, ctypes.byref(num))
        kp = _CudaKernelNodeParams()
        poff, psz = ctypes.c_size_t(0), ctypes.c_size_t(0)
        nt = ctypes.c_int(0)
        tmpl = []
        for i in range(num.value):
            c.cuGraphNodeGetType(nodes[i], ctypes.byref(nt))
            if nt.value == 0:
                c.cuGraphKernelNodeGetParams(nodes[i], ctypes.byref(kp))
                c.cuFuncGetParamInfo(kp.func, 0, ctypes.byref(poff), ctypes.byref(psz))
                raw = ctypes.string_at(kp.kernelParams[0], psz.value)
                tmpl.append(
                    (
                        kp.func,
                        (kp.gridDimX, kp.gridDimY, kp.gridDimZ),
                        (kp.blockDimX, kp.blockDimY, kp.blockDimZ),
                        kp.sharedMemBytes,
                        raw,
                    )
                )
        g.destroy()
        return tmpl

    def get_prefill_tmpl(self, S: int, k_s_stride: int):
        key = (S, k_s_stride)
        tmpl = self._pre_tmpls.get(key)
        if tmpl is not None:
            return tmpl
        q1 = torch.empty((1, S, 12, 128), dtype=torch.float16, device=self.device).transpose(1, 2)
        k1 = torch.empty((1, 2, k_s_stride, 128), dtype=torch.float16, device=self.device)[:, :, :S, :]
        v1 = torch.empty((1, 2, k_s_stride, 128), dtype=torch.float16, device=self.device)[:, :, :S, :]
        tmpl = self._capture_b1(q1, k1, v1, True)
        self._pre_tmpls[key] = tmpl
        return tmpl

    def get_decode_tmpl(self, nnb: int, S_max: int):
        key = (nnb, S_max)
        tmpl = self._dec_tmpls.get(key)
        if tmpl is not None:
            return tmpl
        s_rep = min(S_max, max(1, (nnb - 1) * 128 + 1))
        q1 = torch.empty((1, 1, 12, 128), dtype=torch.float16, device=self.device).transpose(1, 2)
        k1 = torch.empty((1, 2, S_max, 128), dtype=torch.float16, device=self.device)[:, :, :s_rep, :]
        v1 = torch.empty((1, 2, S_max, 128), dtype=torch.float16, device=self.device)[:, :, :s_rep, :]
        tmpl = self._capture_b1(q1, k1, v1, False)
        self._dec_tmpls[key] = tmpl
        return tmpl

    @staticmethod
    def _scratch_offsets(ns: int, B: int, S_q: int):
        sq_pad = ((S_q + 127) // 128) * 128
        sq_oa = 1 if S_q == 1 else sq_pad
        oa_n = (ns * B * 12 * sq_oa * 128) if ns > 1 else 0
        lse_n = B * 12 * sq_pad
        lsea_n = (ns * B * 12 * sq_pad) if ns > 1 else 0
        off1 = ((oa_n + 255) // 256) * 256
        off2 = off1 + ((lse_n + 255) // 256) * 256
        return off1, off2, off2 + lsea_n

    def ensure_scratch(self, tmpl, B: int, S_q: int):
        ns = tmpl[0][1][1] if len(tmpl) == 2 else 1
        _, _, need = self._scratch_offsets(ns, B, S_q)
        if self._scratch.numel() < need:
            self._scratch = torch.empty(max(need, 48_000_000), dtype=torch.float32, device=self.device)

    def _launch_raw(self, tmpl, q_ptr: int, k_ptr: int, v_ptr: int, o_ptr: int, B: int, S_q: int, S_k: int = None):
        n_nodes = len(tmpl)
        ns = tmpl[0][1][1] if n_nodes == 2 else 1
        off1, off2, need = self._scratch_offsets(ns, B, S_q)
        if self._scratch.numel() < need:
            self._scratch = torch.empty(max(need, 48_000_000), dtype=torch.float32, device=self.device)
        base = self._scratch.data_ptr()
        oa_p = base
        lse_p = base + off1 * 4
        lsea_p = base + off2 * 4
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        launch_fn = self.c.cuLaunchKernel
        for idx, (fn, g1, blk, smem, raw_base) in enumerate(tmpl):
            buf = bytearray(raw_base)
            buf[0:8] = q_ptr.to_bytes(8, "little")
            buf[8:16] = k_ptr.to_bytes(8, "little")
            buf[16:24] = v_ptr.to_bytes(8, "little")
            buf[112:120] = o_ptr.to_bytes(8, "little")
            buf[160:168] = lse_p.to_bytes(8, "little")
            if n_nodes == 2:
                buf[120:128] = oa_p.to_bytes(8, "little")
                buf[168:176] = lsea_p.to_bytes(8, "little")
            buf[176:180] = B.to_bytes(4, "little", signed=True)
            if S_k is not None:
                buf[184:188] = S_k.to_bytes(4, "little", signed=True)
            cbuf = ctypes.create_string_buffer(bytes(buf), len(buf))
            p_arr = (ctypes.c_void_p * 1)(ctypes.addressof(cbuf))
            if idx == 0:
                if n_nodes == 2:
                    gx, gy, gz = g1[0], g1[1], g1[2] * B
                else:
                    gx, gy, gz = g1[0], g1[1] * B, g1[2]
            else:
                gx, gy, gz = g1[0] * B, g1[1], g1[2]
            st = launch_fn(fn, gx, gy, gz, blk[0], blk[1], blk[2], smem, stream, p_arr, None)
            if st != 0:
                raise RuntimeError(f"cuLaunchKernel(FA idx={idx}) failed: {st}")

    def launch_prefill(self, q_bshd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, out_bshd: torch.Tensor):
        B, S = q_bshd.shape[0], q_bshd.shape[1]
        k_s_stride = k_bhsd.stride(1) // 128
        tmpl = self.get_prefill_tmpl(S, k_s_stride)
        g1 = tmpl[0][1]
        max_b = 65535 // max(g1[2] if len(tmpl) == 2 else g1[1], 1)
        if B <= max_b:
            self._launch_raw(tmpl, q_bshd.data_ptr(), k_bhsd.data_ptr(), v_bhsd.data_ptr(), out_bshd.data_ptr(), B, S)
        else:
            for s0 in range(0, B, max_b):
                s1 = min(s0 + max_b, B)
                self._launch_raw(
                    tmpl,
                    q_bshd[s0:s1].data_ptr(),
                    k_bhsd[s0:s1].data_ptr(),
                    v_bhsd[s0:s1].data_ptr(),
                    out_bshd[s0:s1].data_ptr(),
                    s1 - s0,
                    S,
                )

    def launch_decode(
        self, q_bshd: torch.Tensor, k_slice: torch.Tensor, v_slice: torch.Tensor, out_bshd: torch.Tensor, kv_len: int, S_max: int
    ):
        B = q_bshd.shape[0]
        nnb = (kv_len + 127) // 128
        tmpl = self.get_decode_tmpl(nnb, S_max)
        g1 = tmpl[0][1]
        max_b = 65535 // max(g1[2] if len(tmpl) == 2 else g1[1], 1)
        if B <= max_b:
            self._launch_raw(tmpl, q_bshd.data_ptr(), k_slice.data_ptr(), v_slice.data_ptr(), out_bshd.data_ptr(), B, 1, kv_len)
        else:
            for s0 in range(0, B, max_b):
                s1 = min(s0 + max_b, B)
                self._launch_raw(
                    tmpl,
                    q_bshd[s0:s1].data_ptr(),
                    k_slice[s0:s1].data_ptr(),
                    v_slice[s0:s1].data_ptr(),
                    out_bshd[s0:s1].data_ptr(),
                    s1 - s0,
                    1,
                    kv_len,
                )


# ---------------------------------------------------------------------------
# Engine: Full 28-Layer CUDA-Graphed Prefill + Full 28-Layer Patched Decode
# ---------------------------------------------------------------------------

def _rmsnorm_bw_for_len(S: int) -> int:
    if S >= 16:
        return 32
    if S >= 8:
        return 64
    if S >= 4:
        return 128
    return 256


class _QwenEngine:
    def __init__(self, model_path: str, device: str):
        self.device = device
        self.dev_idx = torch.device(device).index or 0
        _ = torch.empty(1, device=device)
        self.drv = _CudaDriver()
        self.embed_w, self.final_norm_w, self.lm_head_w, self.layers = _load_weights_fast(model_path, device)
        self.kernels = _CudaKernels(self.drv, device)
        self.lt = _CublasLtDownProj(device)
        self.cap_stream = torch.cuda.Stream(device=device)
        # Warm up PyTorch cuBLAS handle on cap_stream before any CUDA graph capture
        _w = torch.zeros((16, 16), dtype=torch.float16, device=device)
        with torch.cuda.stream(self.cap_stream):
            _ = torch.mm(_w, _w)
        torch.cuda.current_stream(device).wait_stream(self.cap_stream)
        # Single shared graph pool for all sequential graphs (zero 25 GB private pool leak!)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.sdpa = _ExactSDPA(self.drv, self.dev_idx, self.cap_stream, self.graph_pool, device)
        self.decode_sk = self.lt.get_baseline_splitk(1)
        self._cos_tab = None
        self._sin_tab = None
        self._ensure_rope(2048)
        self._kv_pool = torch.empty(0, dtype=torch.float16, device=device)
        self._M_buf = 0
        self._B_lg = 0
        # Background thread for unpacking previous wave's gen_cpu -> out_map
        self._unpack_thread = None

    def _finish_unpack(self):
        if self._unpack_thread is not None:
            self._unpack_thread.join()
            self._unpack_thread = None

    def _schedule_unpack(self, gen_cpu_tensor: torch.Tensor, wave: list, out_map: dict):
        self._finish_unpack()
        def _work():
            rows = gen_cpu_tensor.tolist()
            for b, (uid, _, req_len) in enumerate(wave):
                out_map[uid] = rows[b][:req_len]
        t = threading.Thread(target=_work)
        t.start()
        self._unpack_thread = t

    def _ensure_rope(self, max_pos: int):
        if self._cos_tab is not None and self._cos_tab.shape[0] >= max_pos:
            return
        max_pos = max(2048, ((max_pos + 511) // 512) * 512)
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128.0))
        inv_freq = inv_freq.to(self.device)
        pos = torch.arange(max_pos, device=self.device, dtype=torch.float32)
        # Exact outer product matching (inv_freq[None, :, None] @ pos[None, None, :]).transpose(1, 2)[0]
        freqs = pos[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_tab = emb.cos().to(torch.float16).contiguous()
        self._sin_tab = emb.sin().to(torch.float16).contiguous()

    def _get_kv_caches(self, B_wave: int, S_max: int):
        needed = 28 * 2 * B_wave * 2 * S_max * 128
        if self._kv_pool.numel() < needed:
            self._kv_pool = torch.empty(0, dtype=torch.float16, device=self.device)
            self._kv_pool = torch.empty(needed, dtype=torch.float16, device=self.device)
        kv = self._kv_pool[:needed].view(28, 2, B_wave, 2, S_max, 128)
        k_caches = [kv[li, 0] for li in range(28)]
        v_caches = [kv[li, 1] for li in range(28)]
        kv_lo = kv.data_ptr()
        kv_hi = kv_lo + needed * 2
        return k_caches, v_caches, kv_lo, kv_hi

    def _ensure_act_bufs(self, M_need: int, B_lg_need: int):
        if M_need > self._M_buf:
            self._M_buf = M_need
            self.h_norm = torch.empty((M_need, 1536), dtype=torch.float16, device=self.device)
            self.qkv_buf = torch.empty((M_need, 2048), dtype=torch.float16, device=self.device)
            self.q_buf = torch.empty((M_need, 12, 128), dtype=torch.float16, device=self.device)
            self.attn_buf = torch.empty((M_need, 12, 128), dtype=torch.float16, device=self.device)
            self.o_buf = torch.empty((M_need, 1536), dtype=torch.float16, device=self.device)
            self.gu_buf = torch.empty((M_need, 17920), dtype=torch.float16, device=self.device)
            self.mlp_buf = torch.empty((M_need, 8960), dtype=torch.float16, device=self.device)
            self.down_buf = torch.empty((M_need, 1536), dtype=torch.float16, device=self.device)
            self.res_buf = torch.empty((M_need, 1536), dtype=torch.float16, device=self.device)
        if B_lg_need > self._B_lg:
            self._B_lg = B_lg_need
            self.logits_buf = torch.empty((B_lg_need, 151936), dtype=torch.float16, device=self.device)

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, bw: int):
        M = x.shape[0]
        if bw == 32:
            self.kernels.launch("rmsnorm_bw32", ((M + 7) // 8, 1, 1), (256, 1, 1), x, w, out, M)
        elif bw == 256:
            self.kernels.launch("rmsnorm_bw256", (M, 1, 1), (256, 1, 1), x, w, out, M)
        else:
            self.kernels.launch("rmsnorm_bw_any", (M, 1, 1), (bw, 1, 1), x, w, out, M, bw)

    def _add_rmsnorm(self, res: torch.Tensor, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, bw: int):
        M = x.shape[0]
        if bw == 32:
            self.kernels.launch("add_rmsnorm_bw32", ((M + 7) // 8, 1, 1), (256, 1, 1), res, x, w, out, M)
        elif bw == 256:
            self.kernels.launch("add_rmsnorm_bw256", (M, 1, 1), (256, 1, 1), res, x, w, out, M)
        else:
            res.add_(x)
            self.kernels.launch("rmsnorm_bw_any", (M, 1, 1), (bw, 1, 1), res, w, out, M, bw)

    def _silu_mul(self, gu: torch.Tensor, out: torch.Tensor, M: int):
        tot = M * 1120
        self.kernels.launch("silu_mul_u4", ((tot + 255) // 256, 1, 1), (256, 1, 1), gu, out, M)

    def run_homogeneous_group(self, plen: int, items: list, out_map: dict):
        items.sort(key=lambda x: -x[2])
        max_new_all = items[0][2]
        s_max_est = plen + max_new_all
        max_b_wave = max(1, min(len(items), int(45_000_000_000 // (28672 * s_max_est))))
        if max_b_wave < len(items) and max_b_wave > 256:
            max_b_wave = (max_b_wave // 64) * 64
        for w0 in range(0, len(items), max_b_wave):
            self._run_homogeneous_wave(plen, items[w0 : w0 + max_b_wave], out_map)

    def _run_homogeneous_wave(self, plen: int, wave: list, out_map: dict):
        B_wave = len(wave)
        max_new_max = wave[0][2]
        S_max = plen + max_new_max
        self._ensure_rope(S_max)

        k_caches, v_caches, kv_lo, kv_hi = self._get_kv_caches(B_wave, S_max)
        bitset = torch.zeros((B_wave, 4748), dtype=torch.int32, device=self.device)
        gen_tokens = torch.empty((max_new_max, B_wave), dtype=torch.int64, device=self.device)
        cur_toks = torch.empty((B_wave,), dtype=torch.int64, device=self.device)
        step_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        b0_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)

        target_toks = 4096
        B_pre_max = max(1, min(B_wave, target_toks // plen))
        M_pre_max = B_pre_max * plen
        self._ensure_act_bufs(max(M_pre_max, B_wave), max(B_pre_max, B_wave))

        bw_pre = _rmsnorm_bw_for_len(plen)
        sk_pre = self.lt.get_baseline_splitk(plen)

        all_l27_attn = torch.empty((B_wave, 1536), dtype=torch.float16, device=self.device)
        all_l27_res = torch.empty((B_wave, 1536), dtype=torch.float16, device=self.device)

        all_prompt_ids = torch.from_numpy(np.asarray([x[1] for x in wave], dtype=np.int64)).to(
            self.device, non_blocking=True
        )
        tot_p = B_wave * plen
        self.kernels.launch(
            "bitset_set_rect", ((tot_p + 255) // 256, 1, 1), (256, 1, 1), all_prompt_ids, None, bitset, B_wave, plen, 0
        )

        # --- FULL 28-LAYER ZERO-PATCH PREFILL CUDA GRAPH (Direct B-Scaled FA + Deferred L27 MLP/lm_head) ---
        n_full_mbs = B_wave // B_pre_max
        use_full_pre_graph = (n_full_mbs >= 2) and (bw_pre == 32)
        b0_start = 0

        if use_full_pre_graph:
            k_pre_buf = torch.empty((B_pre_max, 2, plen, 128), dtype=torch.float16, device=self.device)
            v_pre_buf = torch.empty((B_pre_max, 2, plen, 128), dtype=torch.float16, device=self.device)
            res = self.res_buf[:M_pre_max]
            hn = self.h_norm[:M_pre_max]
            qkv = self.qkv_buf[:M_pre_max]
            q_v = self.q_buf[:M_pre_max].view(B_pre_max, plen, 12, 128)
            at_v = self.attn_buf[:M_pre_max].view(B_pre_max, plen, 12, 128)
            oo = self.o_buf[:M_pre_max]
            gu = self.gu_buf[:M_pre_max]
            mi = self.mlp_buf[:M_pre_max]
            dn = self.down_buf[:M_pre_max]

            self.lt.get_baseline_splitk(M_pre_max)
            self.lt._get_plan(M_pre_max, sk_pre)
            pre_tmpl = self.sdpa.get_prefill_tmpl(plen, plen)
            self.sdpa.ensure_scratch(pre_tmpl, B_pre_max, plen)
            torch.cuda.synchronize(self.device)
            self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))

            def _emit_full_prefill_mb():
                self.kernels.launch(
                    "embed_rmsnorm_pre_b0_bw32",
                    ((M_pre_max + 7) // 8, 1, 1),
                    (256, 1, 1),
                    all_prompt_ids,
                    b0_gpu,
                    self.embed_w,
                    self.layers[0][0],
                    res,
                    hn,
                    B_pre_max,
                    plen,
                )
                for li in range(28):
                    in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                    torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                    self.kernels.launch(
                        "rope_kv_write_pre",
                        (M_pre_max, 1, 1),
                        (128, 1, 1),
                        qkv,
                        self._cos_tab,
                        self._sin_tab,
                        q_v,
                        k_caches[li],
                        v_caches[li],
                        k_pre_buf,
                        v_pre_buf,
                        b0_gpu,
                        None,
                        B_pre_max,
                        plen,
                        S_max,
                        0,
                        1,
                    )
                    self.sdpa.launch_prefill(q_v, k_pre_buf, v_pre_buf, at_v)
                    if li < 27:
                        torch.mm(at_v.view(M_pre_max, 1536), wo.t(), out=oo)
                        self._add_rmsnorm(res, oo, post_nw, hn, 32)
                        torch.mm(hn, wgu.t(), out=gu)
                        self._silu_mul(gu, mi, M_pre_max)
                        self.lt.run_down(mi, wd, dn, sk_pre)
                        self._add_rmsnorm(res, dn, self.layers[li + 1][0], hn, 32)
                    else:
                        self.kernels.launch(
                            "gather_l27_pair",
                            (B_pre_max, 1, 1),
                            (192, 1, 1),
                            at_v.view(M_pre_max, 1536),
                            res,
                            b0_gpu,
                            None,
                            all_l27_attn,
                            all_l27_res,
                            B_pre_max,
                            plen,
                            0,
                            1,
                        )
                self.kernels.launch("add_int", (1, 1, 1), (1, 1, 1), b0_gpu, B_pre_max)

            pre_graph = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
            pre_graph.capture(self.cap_stream, _emit_full_prefill_mb)
            for _ in range(n_full_mbs):
                pre_graph.launch()
            torch.cuda.synchronize(self.device)
            pre_graph.destroy()
            del k_pre_buf, v_pre_buf
            b0_start = n_full_mbs * B_pre_max

        # Eager prefill for any tail micro-batch
        for b0 in range(b0_start, B_wave, B_pre_max):
            b1 = min(b0 + B_pre_max, B_wave)
            B_pre = b1 - b0
            M_pre = B_pre * plen

            res = self.res_buf[:M_pre]
            res.copy_(torch.embedding(self.embed_w, all_prompt_ids[b0:b1]).view(M_pre, 1536))
            hn = self.h_norm[:M_pre]
            qkv = self.qkv_buf[:M_pre]
            q_v = self.q_buf[:M_pre].view(B_pre, plen, 12, 128)
            at_v = self.attn_buf[:M_pre].view(B_pre, plen, 12, 128)
            oo = self.o_buf[:M_pre]
            gu = self.gu_buf[:M_pre]
            mi = self.mlp_buf[:M_pre]
            dn = self.down_buf[:M_pre]

            self._rmsnorm(res, self.layers[0][0], hn, bw_pre)
            for li in range(28):
                in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                self.kernels.launch(
                    "rope_kv_write_pre",
                    (M_pre, 1, 1),
                    (128, 1, 1),
                    qkv,
                    self._cos_tab,
                    self._sin_tab,
                    q_v,
                    k_caches[li],
                    v_caches[li],
                    None,
                    None,
                    None,
                    None,
                    B_pre,
                    plen,
                    S_max,
                    b0,
                    0,
                )
                self.sdpa.launch_prefill(q_v, k_caches[li][b0:b1, :, :plen, :], v_caches[li][b0:b1, :, :plen, :], at_v)
                if li < 27:
                    torch.mm(at_v.view(M_pre, 1536), wo.t(), out=oo)
                    self._add_rmsnorm(res, oo, post_nw, hn, bw_pre)
                    torch.mm(hn, wgu.t(), out=gu)
                    self._silu_mul(gu, mi, M_pre)
                    self.lt.run_down(mi, wd, dn, sk_pre)
                    self._add_rmsnorm(res, dn, self.layers[li + 1][0], hn, bw_pre)
                else:
                    self.kernels.launch(
                        "gather_l27_pair",
                        (B_pre, 1, 1),
                        (192, 1, 1),
                        at_v.view(M_pre, 1536),
                        res,
                        None,
                        None,
                        all_l27_attn,
                        all_l27_res,
                        B_pre,
                        plen,
                        b0,
                        0,
                    )

        # Deferred Layer-27 MLP + lm_head + argmax ONCE for the whole wave!
        _, _, _, wo27, post_nw27, wgu27, wd27 = self.layers[27]
        for c0 in range(0, B_wave, 4096):
            c1 = min(c0 + 4096, B_wave)
            Bc = c1 - c0
            la = all_l27_attn[c0:c1]
            lr = all_l27_res[c0:c1]
            oo_l, hn_l, gu_l, mi_l, dn_l = (
                self.o_buf[:Bc],
                self.h_norm[:Bc],
                self.gu_buf[:Bc],
                self.mlp_buf[:Bc],
                self.down_buf[:Bc],
            )
            lg = self.logits_buf[:Bc]
            torch.mm(la, wo27.t(), out=oo_l)
            self._add_rmsnorm(lr, oo_l, post_nw27, hn_l, bw_pre)
            torch.mm(hn_l, wgu27.t(), out=gu_l)
            self._silu_mul(gu_l, mi_l, Bc)
            self.lt.run_down(mi_l, wd27, dn_l, sk_pre)
            self._add_rmsnorm(lr, dn_l, self.final_norm_w, hn_l, bw_pre)
            torch.mm(hn_l, self.lm_head_w.t(), out=lg)
            self.kernels.launch(
                "rep_penalty_argmax_pre",
                (Bc, 1, 1),
                (512, 1, 1),
                lg,
                bitset,
                gen_tokens[0],
                cur_toks,
                None,
                None,
                Bc,
                c0,
            )

        del all_l27_attn, all_l27_res, all_prompt_ids

        # --- FULL 28-LAYER GRAPHED DECODE (1 Direct B-Scaled FA Launch Per Layer = 28 FA Nodes!) ---
        step_gpu.fill_(1)
        B_active = B_wave
        step = 1
        while step < max_new_max:
            while B_active > 0 and wave[B_active - 1][2] <= step:
                B_active -= 1
            if B_active == 0:
                break
            nnb0 = (plen + step + 127) // 128
            reg_end = step + 1
            while reg_end < max_new_max:
                if wave[B_active - 1][2] <= reg_end:
                    break
                if (plen + reg_end + 127) // 128 != nnb0:
                    break
                reg_end += 1
            reg_len = reg_end - step
            kv_len0 = plen + step

            res = self.res_buf[:B_active]
            hn = self.h_norm[:B_active]
            qkv = self.qkv_buf[:B_active]
            q_v = self.q_buf[:B_active].view(B_active, 1, 12, 128)
            at_v = self.attn_buf[:B_active].view(B_active, 1, 12, 128)
            oo = self.o_buf[:B_active]
            gu = self.gu_buf[:B_active]
            mi = self.mlp_buf[:B_active]
            dn = self.down_buf[:B_active]
            lg = self.logits_buf[:B_active]

            def _emit_decode_step(cur_kv_len: int):
                self.kernels.launch(
                    "embed_rmsnorm_bw256",
                    (B_active, 1, 1),
                    (256, 1, 1),
                    cur_toks,
                    None,
                    self.embed_w,
                    self.layers[0][0],
                    res,
                    hn,
                    B_active,
                )
                for li in range(28):
                    in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                    torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                    self.kernels.launch(
                        "rope_kv_write_dec_step",
                        (B_active, 1, 1),
                        (128, 1, 1),
                        qkv,
                        self._cos_tab,
                        self._sin_tab,
                        q_v,
                        k_caches[li],
                        v_caches[li],
                        step_gpu,
                        None,
                        plen,
                        S_max,
                    )
                    self.sdpa.launch_decode(
                        q_v,
                        k_caches[li][:B_active, :, :cur_kv_len, :],
                        v_caches[li][:B_active, :, :cur_kv_len, :],
                        at_v,
                        cur_kv_len,
                        S_max,
                    )
                    torch.mm(at_v.view(B_active, 1536), wo.t(), out=oo)
                    self._add_rmsnorm(res, oo, post_nw, hn, 256)
                    torch.mm(hn, wgu.t(), out=gu)
                    self._silu_mul(gu, mi, B_active)
                    self.lt.run_down(mi, wd, dn, self.decode_sk)
                    next_nw = self.layers[li + 1][0] if li < 27 else self.final_norm_w
                    self._add_rmsnorm(res, dn, next_nw, hn, 256)
                torch.mm(hn, self.lm_head_w.t(), out=lg)
                self.kernels.launch(
                    "rep_penalty_argmax_dec",
                    (B_active, 1, 1),
                    (512, 1, 1),
                    lg,
                    bitset,
                    gen_tokens,
                    cur_toks,
                    step_gpu,
                    B_active,
                    B_wave,
                )
                self.kernels.launch("add_int", (1, 1, 1), (1, 1, 1), step_gpu, 1)

            if reg_len >= 2:
                self.lt._get_plan(B_active, self.decode_sk)
                dec_tmpl = self.sdpa.get_decode_tmpl(nnb0, S_max)
                self.sdpa.ensure_scratch(dec_tmpl, B_active, 1)
                torch.cuda.synchronize(self.device)
                self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                dec_graph = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
                dec_graph.capture(self.cap_stream, lambda: _emit_decode_step(kv_len0), kv_lo, kv_hi)
                for delta in range(reg_len):
                    if delta > 0:
                        dec_graph.patch_seqlen_delta(delta)
                    dec_graph.launch()
                torch.cuda.synchronize(self.device)
                dec_graph.destroy()
            else:
                for s_cur in range(step, reg_end):
                    _emit_decode_step(plen + s_cur)

            step = reg_end

        gen_cpu_t = gen_tokens.t().cpu()
        self._schedule_unpack(gen_cpu_t, wave, out_map)

    def run_ragged_items(self, items: list, out_map: dict, defer_stray: list = None):
        """Ragged super-batch path: tightly cluster prompt lengths for KV-aligned decode."""
        if not items:
            return
        items_sorted = sorted(items, key=lambda x: len(x[1]))
        clusters = []
        cur = [items_sorted[0]]
        cl_min = len(items_sorted[0][1])
        prev_pl = cl_min
        for it in items_sorted[1:]:
            pl = len(it[1])
            if pl - cl_min > 24 or pl - prev_pl > 12:
                clusters.append(cur)
                cur = [it]
                cl_min = pl
            else:
                cur.append(it)
            prev_pl = pl
        clusters.append(cur)

        # During pipelined first batch, defer tiny stray clusters (<=256) into batch 2 so they merge!
        if defer_stray is not None:
            large_cls = [cl for cl in clusters if len(cl) > 256]
            small_cls = [cl for cl in clusters if len(cl) <= 256]
            small_tot = sum(len(cl) for cl in small_cls)
            if large_cls or small_tot <= 256:
                for cl in small_cls:
                    defer_stray.extend(cl)
                clusters = large_cls

        if not clusters:
            return

        # Merge tiny clusters (<=64) together so stray outliers don't run as many tiny separate waves
        waves_to_run = []
        tiny_merged = []
        for cl in clusters:
            if len(cl) <= 64:
                tiny_merged.extend(cl)
            else:
                waves_to_run.append(cl)
        if tiny_merged:
            waves_to_run.append(tiny_merged)

        # Run largest max_plen first so _kv_pool grows at most ONCE!
        waves_to_run.sort(key=lambda w: max(len(x[1]) for x in w), reverse=True)
        for b_items in waves_to_run:
            s_max_est = max(len(x[1]) + x[2] for x in b_items)
            max_b_wave = max(1, min(len(b_items), int(42_000_000_000 // (28672 * s_max_est))))
            if max_b_wave >= len(b_items):
                self._run_ragged_wave(b_items, out_map)
            else:
                b_items.sort(key=lambda x: (-x[2], len(x[1])))
                for w0 in range(0, len(b_items), max_b_wave):
                    self._run_ragged_wave(b_items[w0 : w0 + max_b_wave], out_map)

    def _run_ragged_wave(self, wave: list, out_map: dict):
        B_wave = len(wave)
        L_min = min(len(x[1]) for x in wave)
        L_max = max(len(x[1]) for x in wave)
        max_new_max = max(x[2] for x in wave)
        use_aligned_decode = (L_max - L_min <= 32) and (B_wave >= 64) and (max_new_max > 1)

        tier_ranges = []
        if use_aligned_decode:
            by_tier = {}
            for it in wave:
                rl = it[2]
                t = 0 if rl == 1 else (rl + 7) // 16
                by_tier.setdefault(t, []).append(it)
            pos_tiers = []
            for t, grp in by_tier.items():
                if t == 0:
                    continue
                grp.sort(key=lambda x: len(x[1]))
                mlk = max(len(x[1]) + x[2] - 1 for x in grp)
                pos_tiers.append((mlk, grp))
            pos_tiers.sort(key=lambda x: -x[0])
            new_wave = []
            for mlk, grp in pos_tiers:
                s0 = len(new_wave)
                new_wave.extend(grp)
                tier_ranges.append((s0, len(new_wave), mlk))
            if 0 in by_tier:
                new_wave.extend(by_tier[0])
            wave = new_wave
        else:
            wave.sort(key=lambda x: (-x[2], len(x[1])))

        plens = [len(x[1]) for x in wave]
        req_lens = [x[2] for x in wave]
        S_max = max(plens[i] + req_lens[i] for i in range(B_wave))
        self._ensure_rope(S_max)

        k_caches, v_caches, kv_lo, kv_hi = self._get_kv_caches(B_wave, S_max)
        bitset = torch.zeros((B_wave, 4748), dtype=torch.int32, device=self.device)
        gen_tokens = torch.empty((max_new_max, B_wave), dtype=torch.int64, device=self.device)
        cur_toks = torch.empty((B_wave,), dtype=torch.int64, device=self.device)
        step_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)

        pre_groups = {}
        for b in range(B_wave):
            pl = plens[b]
            key = (self.lt.get_baseline_splitk(pl), _rmsnorm_bw_for_len(pl))
            pre_groups.setdefault(key, []).append(b)

        max_pre_toks = 4096
        self._ensure_act_bufs(max(max_pre_toks, B_wave), B_wave)
        k_pre_pool = torch.empty((max_pre_toks * 2, 128), dtype=torch.float16, device=self.device)
        v_pre_pool = torch.empty((max_pre_toks * 2, 128), dtype=torch.float16, device=self.device)
        all_l27_attn = torch.empty((B_wave, 1536), dtype=torch.float16, device=self.device)
        all_l27_res = torch.empty((B_wave, 1536), dtype=torch.float16, device=self.device)

        _, _, _, wo27, post_nw27, wgu27, wd27 = self.layers[27]
        b0_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # --- RAGGED PREFILL (Pure-plen Zero-Patch 28-Layer CUDA Graph + Direct B-Scaled FA + Deferred L27) ---
        for (sk_pre, bw_pre), b_list in pre_groups.items():
            by_pl = {}
            for b in b_list:
                by_pl.setdefault(plens[b], []).append(b)

            leftovers = []
            for pl in sorted(by_pl.keys()):
                bs = by_pl[pl]
                per_mb = max(1, max_pre_toks // pl)
                n_full = len(bs) // per_mb
                full_end = n_full * per_mb
                if n_full >= 1 and bw_pre == 32:
                    B_pre = per_mb
                    M_pre = B_pre * pl
                    if M_pre > self._M_buf:
                        self._ensure_act_bufs(M_pre, B_wave)
                    if M_pre * 2 > k_pre_pool.shape[0]:
                        k_pre_pool = torch.empty((M_pre * 2, 128), dtype=torch.float16, device=self.device)
                        v_pre_pool = torch.empty((M_pre * 2, 128), dtype=torch.float16, device=self.device)
                    k_pre_buf = k_pre_pool[: M_pre * 2].view(B_pre, 2, pl, 128)
                    v_pre_buf = v_pre_pool[: M_pre * 2].view(B_pre, 2, pl, 128)
                    all_ids = torch.from_numpy(np.asarray([wave[b][1] for b in bs[:full_end]], dtype=np.int64)).to(
                        self.device, non_blocking=True
                    )
                    all_slots = torch.tensor(bs[:full_end], dtype=torch.int32, device=self.device)
                    tot_p = full_end * pl
                    self.kernels.launch(
                        "bitset_set_rect", ((tot_p + 255) // 256, 1, 1), (256, 1, 1), all_ids, all_slots, bitset, full_end, pl, 0
                    )
                    b0_gpu.zero_()

                    res = self.res_buf[:M_pre]
                    hn = self.h_norm[:M_pre]
                    qkv = self.qkv_buf[:M_pre]
                    q_v = self.q_buf[:M_pre].view(B_pre, pl, 12, 128)
                    at_v = self.attn_buf[:M_pre].view(B_pre, pl, 12, 128)
                    oo = self.o_buf[:M_pre]
                    gu = self.gu_buf[:M_pre]
                    mi = self.mlp_buf[:M_pre]
                    dn = self.down_buf[:M_pre]

                    def _emit_pure_pre_mb():
                        self.kernels.launch(
                            "embed_rmsnorm_pre_b0_bw32",
                            ((M_pre + 7) // 8, 1, 1),
                            (256, 1, 1),
                            all_ids,
                            b0_gpu,
                            self.embed_w,
                            self.layers[0][0],
                            res,
                            hn,
                            B_pre,
                            pl,
                        )
                        for li in range(28):
                            in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                            torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                            self.kernels.launch(
                                "rope_kv_write_pre",
                                (M_pre, 1, 1),
                                (128, 1, 1),
                                qkv,
                                self._cos_tab,
                                self._sin_tab,
                                q_v,
                                k_caches[li],
                                v_caches[li],
                                k_pre_buf,
                                v_pre_buf,
                                b0_gpu,
                                all_slots,
                                B_pre,
                                pl,
                                S_max,
                                0,
                                1,
                            )
                            self.sdpa.launch_prefill(q_v, k_pre_buf, v_pre_buf, at_v)
                            if li < 27:
                                torch.mm(at_v.view(M_pre, 1536), wo.t(), out=oo)
                                self._add_rmsnorm(res, oo, post_nw, hn, 32)
                                torch.mm(hn, wgu.t(), out=gu)
                                self._silu_mul(gu, mi, M_pre)
                                self.lt.run_down(mi, wd, dn, sk_pre)
                                self._add_rmsnorm(res, dn, self.layers[li + 1][0], hn, 32)
                            else:
                                self.kernels.launch(
                                    "gather_l27_pair",
                                    (B_pre, 1, 1),
                                    (192, 1, 1),
                                    at_v.view(M_pre, 1536),
                                    res,
                                    b0_gpu,
                                    all_slots,
                                    all_l27_attn,
                                    all_l27_res,
                                    B_pre,
                                    pl,
                                    0,
                                    1,
                                )
                        self.kernels.launch("add_int", (1, 1, 1), (1, 1, 1), b0_gpu, B_pre)

                    if n_full >= 3:
                        self.lt.get_baseline_splitk(M_pre)
                        self.lt._get_plan(M_pre, sk_pre)
                        pre_tmpl = self.sdpa.get_prefill_tmpl(pl, pl)
                        self.sdpa.ensure_scratch(pre_tmpl, B_pre, pl)
                        torch.cuda.synchronize(self.device)
                        self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                        pre_graph = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
                        pre_graph.capture(self.cap_stream, _emit_pure_pre_mb)
                        for _ in range(n_full):
                            pre_graph.launch()
                        torch.cuda.synchronize(self.device)
                        pre_graph.destroy()
                    else:
                        for _ in range(n_full):
                            _emit_pure_pre_mb()
                    leftovers.extend(bs[full_end:])
                else:
                    leftovers.extend(bs)

            # Pack remaining mixed leftovers (~5% of items)
            micro_batches = []
            idx_pos = 0
            while idx_pos < len(leftovers):
                mb_bs = []
                mb_toks = 0
                while idx_pos < len(leftovers):
                    b = leftovers[idx_pos]
                    pl = plens[b]
                    if mb_bs and mb_toks + pl > max_pre_toks:
                        break
                    mb_bs.append(b)
                    mb_toks += pl
                    idx_pos += 1
                micro_batches.append(mb_bs)

            for mb_bs in micro_batches:
                flat_ids = []
                flat_batch = []
                flat_pos = []
                flat_pre_row = []
                flat_plen = []
                last_tok_indices = []
                runs = []
                tok_off = 0
                i_mb = 0
                while i_mb < len(mb_bs):
                    pl = plens[mb_bs[i_mb]]
                    j_mb = i_mb + 1
                    while j_mb < len(mb_bs) and plens[mb_bs[j_mb]] == pl:
                        j_mb += 1
                    rb = j_mb - i_mb
                    run_kv_row_off = tok_off * 2
                    runs.append((pl, tok_off, rb, run_kv_row_off))
                    for r_local, b in enumerate(mb_bs[i_mb:j_mb]):
                        ids = wave[b][1]
                        flat_ids.extend(ids)
                        flat_batch.extend([b] * pl)
                        flat_pos.extend(range(pl))
                        base_r = run_kv_row_off + r_local * 2 * pl
                        flat_pre_row.extend(range(base_r, base_r + pl))
                        flat_plen.extend([pl] * pl)
                        last_tok_indices.append(tok_off + r_local * pl + pl - 1)
                    tok_off += rb * pl
                    i_mb = j_mb

                M_pre = tok_off
                B_mb = len(mb_bs)
                if M_pre > self._M_buf:
                    self._ensure_act_bufs(M_pre, B_wave)
                if M_pre * 2 > k_pre_pool.shape[0]:
                    k_pre_pool = torch.empty((M_pre * 2, 128), dtype=torch.float16, device=self.device)
                    v_pre_pool = torch.empty((M_pre * 2, 128), dtype=torch.float16, device=self.device)

                t_ids = torch.from_numpy(np.asarray(flat_ids, dtype=np.int64)).to(self.device, non_blocking=True)
                t_b = torch.from_numpy(np.asarray(flat_batch, dtype=np.int32)).to(self.device, non_blocking=True)
                t_p = torch.from_numpy(np.asarray(flat_pos, dtype=np.int32)).to(self.device, non_blocking=True)
                t_pr = torch.from_numpy(np.asarray(flat_pre_row, dtype=np.int32)).to(self.device, non_blocking=True)
                t_pl = torch.from_numpy(np.asarray(flat_plen, dtype=np.int32)).to(self.device, non_blocking=True)
                t_last = torch.tensor(last_tok_indices, dtype=torch.int32, device=self.device)
                t_bslots = torch.tensor(mb_bs, dtype=torch.int32, device=self.device)

                self.kernels.launch("bitset_set_var", ((M_pre + 255) // 256, 1, 1), (256, 1, 1), t_ids, t_b, bitset, M_pre)

                res = self.res_buf[:M_pre]
                res.copy_(torch.embedding(self.embed_w, t_ids))
                hn = self.h_norm[:M_pre]
                qkv = self.qkv_buf[:M_pre]
                q_v = self.q_buf[:M_pre]
                at_v = self.attn_buf[:M_pre]
                oo = self.o_buf[:M_pre]
                gu = self.gu_buf[:M_pre]
                mi = self.mlp_buf[:M_pre]
                dn = self.down_buf[:M_pre]

                run_views = [
                    (
                        q_v[r_off : r_off + rb * pl].view(rb, pl, 12, 128),
                        k_pre_pool[kv_row_off : kv_row_off + rb * 2 * pl].view(rb, 2, pl, 128),
                        v_pre_pool[kv_row_off : kv_row_off + rb * 2 * pl].view(rb, 2, pl, 128),
                        at_v[r_off : r_off + rb * pl].view(rb, pl, 12, 128),
                    )
                    for pl, r_off, rb, kv_row_off in runs
                ]

                self._rmsnorm(res, self.layers[0][0], hn, bw_pre)
                for li in range(28):
                    in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                    torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                    self.kernels.launch(
                        "rope_kv_write_rag_pre",
                        (M_pre, 1, 1),
                        (128, 1, 1),
                        qkv,
                        self._cos_tab,
                        self._sin_tab,
                        t_b,
                        t_p,
                        t_pr,
                        t_pl,
                        q_v,
                        k_caches[li],
                        v_caches[li],
                        k_pre_pool,
                        v_pre_pool,
                        M_pre,
                        S_max,
                    )
                    for q_r, k_r, v_r, o_r in run_views:
                        self.sdpa.launch_prefill(q_r, k_r, v_r, o_r)
                    if li < 27:
                        torch.mm(at_v.view(M_pre, 1536), wo.t(), out=oo)
                        self._add_rmsnorm(res, oo, post_nw, hn, bw_pre)
                        torch.mm(hn, wgu.t(), out=gu)
                        self._silu_mul(gu, mi, M_pre)
                        self.lt.run_down(mi, wd, dn, sk_pre)
                        self._add_rmsnorm(res, dn, self.layers[li + 1][0], hn, bw_pre)
                    else:
                        self.kernels.launch(
                            "gather_scatter_l27_pair",
                            (B_mb, 1, 1),
                            (192, 1, 1),
                            at_v.view(M_pre, 1536),
                            res,
                            t_last,
                            t_bslots,
                            all_l27_attn,
                            all_l27_res,
                            B_mb,
                        )

            # Deferred Layer-27 MLP + lm_head + argmax ONCE for the whole (sk_pre, bw_pre) group!
            for c0 in range(0, len(b_list), 4096):
                b_chunk = b_list[c0 : c0 + 4096]
                Bc = len(b_chunk)
                t_grp = torch.tensor(b_chunk, dtype=torch.int32, device=self.device)
                la = self.q_buf[:Bc].view(Bc, 1536)
                lr = self.res_buf[:Bc]
                self.kernels.launch("gather_rows_1536", (Bc, 1, 1), (192, 1, 1), all_l27_attn, t_grp, la, Bc)
                self.kernels.launch("gather_rows_1536", (Bc, 1, 1), (192, 1, 1), all_l27_res, t_grp, lr, Bc)
                oo_l, hn_l, gu_l, mi_l, dn_l = (
                    self.o_buf[:Bc],
                    self.h_norm[:Bc],
                    self.gu_buf[:Bc],
                    self.mlp_buf[:Bc],
                    self.down_buf[:Bc],
                )
                lg = self.logits_buf[:Bc]
                torch.mm(la, wo27.t(), out=oo_l)
                self._add_rmsnorm(lr, oo_l, post_nw27, hn_l, bw_pre)
                torch.mm(hn_l, wgu27.t(), out=gu_l)
                self._silu_mul(gu_l, mi_l, Bc)
                self.lt.run_down(mi_l, wd27, dn_l, sk_pre)
                self._add_rmsnorm(lr, dn_l, self.final_norm_w, hn_l, bw_pre)
                torch.mm(hn_l, self.lm_head_w.t(), out=lg)
                self.kernels.launch(
                    "rep_penalty_argmax_pre",
                    (Bc, 1, 1),
                    (512, 1, 1),
                    lg,
                    bitset,
                    gen_tokens[0],
                    cur_toks,
                    t_grp,
                    None,
                    Bc,
                    0,
                )

        del k_pre_pool, v_pre_pool, all_l27_attn, all_l27_res

        # --- DECODE ---
        plens_gpu = torch.tensor(plens, dtype=torch.int32, device=self.device)

        if use_aligned_decode and tier_ranges:
            # --- KV-ALIGNED UNIFIED DECODE (Staircase L_min+1..L_max -> Uniform Graphed Decode!) ---
            req_lens_gpu = torch.tensor(req_lens, dtype=torch.int32, device=self.device)
            kv_cur_gpu = torch.empty((1,), dtype=torch.int32, device=self.device)
            max_last_kv = tier_ranges[0][2]
            active_tiers = list(tier_ranges)

            # Phase 1: Staircase alignment (kv_cur = L_min + 1 .. min(L_max, max_last_kv))
            stair_end = min(L_max, max_last_kv)
            for kv_cur in range(L_min + 1, stair_end + 1):
                while active_tiers and active_tiers[-1][2] < kv_cur:
                    active_tiers.pop()
                if not active_tiers:
                    break
                cur_ranges = []
                slots_list = []
                for t_start, t_end, _ in active_tiers:
                    hi = bisect_right(plens, kv_cur - 1, t_start, t_end)
                    if hi > t_start:
                        cur_ranges.append((t_start, hi, len(slots_list)))
                        slots_list.extend(range(t_start, hi))
                M_act = len(slots_list)
                if M_act == 0:
                    continue

                slots_gpu = torch.tensor(slots_list, dtype=torch.int32, device=self.device)
                kv_cur_gpu.fill_(kv_cur)
                res = self.res_buf[:M_act]
                hn = self.h_norm[:M_act]
                qkv = self.qkv_buf[:M_act]
                q_v = self.q_buf[:M_act].view(M_act, 1, 12, 128)
                at_v = self.attn_buf[:M_act].view(M_act, 1, 12, 128)
                oo = self.o_buf[:M_act]
                gu = self.gu_buf[:M_act]
                mi = self.mlp_buf[:M_act]
                dn = self.down_buf[:M_act]
                lg = self.logits_buf[:M_act]

                self.kernels.launch(
                    "embed_rmsnorm_bw256",
                    (M_act, 1, 1),
                    (256, 1, 1),
                    cur_toks,
                    slots_gpu,
                    self.embed_w,
                    self.layers[0][0],
                    res,
                    hn,
                    M_act,
                )
                for li in range(28):
                    in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                    torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                    self.kernels.launch(
                        "rope_kv_write_dec_step",
                        (M_act, 1, 1),
                        (128, 1, 1),
                        qkv,
                        self._cos_tab,
                        self._sin_tab,
                        q_v,
                        k_caches[li],
                        v_caches[li],
                        kv_cur_gpu,
                        slots_gpu,
                        0,
                        S_max,
                    )
                    for r_lo, r_hi, o_off in cur_ranges:
                        cnt = r_hi - r_lo
                        self.sdpa.launch_decode(
                            q_v[o_off : o_off + cnt],
                            k_caches[li][r_lo:r_hi, :, :kv_cur, :],
                            v_caches[li][r_lo:r_hi, :, :kv_cur, :],
                            at_v[o_off : o_off + cnt],
                            kv_cur,
                            S_max,
                        )
                    torch.mm(at_v.view(M_act, 1536), wo.t(), out=oo)
                    self._add_rmsnorm(res, oo, post_nw, hn, 256)
                    torch.mm(hn, wgu.t(), out=gu)
                    self._silu_mul(gu, mi, M_act)
                    self.lt.run_down(mi, wd, dn, self.decode_sk)
                    next_nw = self.layers[li + 1][0] if li < 27 else self.final_norm_w
                    self._add_rmsnorm(res, dn, next_nw, hn, 256)
                torch.mm(hn, self.lm_head_w.t(), out=lg)
                self.kernels.launch(
                    "rep_penalty_argmax_dec_aligned",
                    (M_act, 1, 1),
                    (512, 1, 1),
                    lg,
                    bitset,
                    gen_tokens,
                    cur_toks,
                    slots_gpu,
                    plens_gpu,
                    req_lens_gpu,
                    kv_cur_gpu,
                    M_act,
                    B_wave,
                )

            # Phase 2: Uniform KV-length Graphed Decode (kv_cur = L_max + 1 .. max_last_kv)
            kv_cur = L_max + 1
            while kv_cur <= max_last_kv:
                while active_tiers and active_tiers[-1][2] < kv_cur:
                    active_tiers.pop()
                if not active_tiers:
                    break
                B_active = active_tiers[-1][1]
                nnb0 = (kv_cur + 127) // 128
                reg_end = min(max_last_kv, active_tiers[-1][2], nnb0 * 128) + 1
                reg_len = reg_end - kv_cur
                kv_cur_gpu.fill_(kv_cur)

                res = self.res_buf[:B_active]
                hn = self.h_norm[:B_active]
                qkv = self.qkv_buf[:B_active]
                q_v = self.q_buf[:B_active].view(B_active, 1, 12, 128)
                at_v = self.attn_buf[:B_active].view(B_active, 1, 12, 128)
                oo = self.o_buf[:B_active]
                gu = self.gu_buf[:B_active]
                mi = self.mlp_buf[:B_active]
                dn = self.down_buf[:B_active]
                lg = self.logits_buf[:B_active]

                def _emit_aligned_dec_step(cur_kv: int):
                    self.kernels.launch(
                        "embed_rmsnorm_bw256",
                        (B_active, 1, 1),
                        (256, 1, 1),
                        cur_toks,
                        None,
                        self.embed_w,
                        self.layers[0][0],
                        res,
                        hn,
                        B_active,
                    )
                    for li in range(28):
                        in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                        torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                        self.kernels.launch(
                            "rope_kv_write_dec_step",
                            (B_active, 1, 1),
                            (128, 1, 1),
                            qkv,
                            self._cos_tab,
                            self._sin_tab,
                            q_v,
                            k_caches[li],
                            v_caches[li],
                            kv_cur_gpu,
                            None,
                            0,
                            S_max,
                        )
                        self.sdpa.launch_decode(
                            q_v,
                            k_caches[li][:B_active, :, :cur_kv, :],
                            v_caches[li][:B_active, :, :cur_kv, :],
                            at_v,
                            cur_kv,
                            S_max,
                        )
                        torch.mm(at_v.view(B_active, 1536), wo.t(), out=oo)
                        self._add_rmsnorm(res, oo, post_nw, hn, 256)
                        torch.mm(hn, wgu.t(), out=gu)
                        self._silu_mul(gu, mi, B_active)
                        self.lt.run_down(mi, wd, dn, self.decode_sk)
                        next_nw = self.layers[li + 1][0] if li < 27 else self.final_norm_w
                        self._add_rmsnorm(res, dn, next_nw, hn, 256)
                    torch.mm(hn, self.lm_head_w.t(), out=lg)
                    self.kernels.launch(
                        "rep_penalty_argmax_dec_aligned",
                        (B_active, 1, 1),
                        (512, 1, 1),
                        lg,
                        bitset,
                        gen_tokens,
                        cur_toks,
                        None,
                        plens_gpu,
                        req_lens_gpu,
                        kv_cur_gpu,
                        B_active,
                        B_wave,
                    )
                    self.kernels.launch("add_int", (1, 1, 1), (1, 1, 1), kv_cur_gpu, 1)

                if reg_len >= 2:
                    self.lt._get_plan(B_active, self.decode_sk)
                    dec_tmpl = self.sdpa.get_decode_tmpl(nnb0, S_max)
                    self.sdpa.ensure_scratch(dec_tmpl, B_active, 1)
                    torch.cuda.synchronize(self.device)
                    self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    dec_graph = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
                    dec_graph.capture(self.cap_stream, lambda: _emit_aligned_dec_step(kv_cur), kv_lo, kv_hi)
                    for delta in range(reg_len):
                        if delta > 0:
                            dec_graph.patch_seqlen_delta(delta)
                        dec_graph.launch()
                    torch.cuda.synchronize(self.device)
                    dec_graph.destroy()
                else:
                    _emit_aligned_dec_step(kv_cur)

                kv_cur = reg_end
        else:
            # --- FALLBACK UNALIGNED RAGGED DECODE (wide spread or tiny wave) ---
            step_gpu.fill_(1)
            B_active = B_wave
            step = 1
            while step < max_new_max:
                while B_active > 0 and wave[B_active - 1][2] <= step:
                    B_active -= 1
                if B_active == 0:
                    break
                dec_runs = []
                i = 0
                while i < B_active:
                    j = i + 1
                    pl0 = plens[i]
                    while j < B_active and plens[j] == pl0:
                        j += 1
                    dec_runs.append((i, j, pl0))
                    i = j

                def _nnb_sig(st_val):
                    return tuple((pl0 + st_val + 127) // 128 for _, _, pl0 in dec_runs)

                sig0 = _nnb_sig(step)
                reg_end = step + 1
                while reg_end < max_new_max:
                    if wave[B_active - 1][2] <= reg_end:
                        break
                    if _nnb_sig(reg_end) != sig0:
                        break
                    reg_end += 1
                reg_len = reg_end - step

                res = self.res_buf[:B_active]
                hn = self.h_norm[:B_active]
                qkv = self.qkv_buf[:B_active]
                q_v = self.q_buf[:B_active].view(B_active, 1, 12, 128)
                at_v = self.attn_buf[:B_active].view(B_active, 1, 12, 128)
                oo = self.o_buf[:B_active]
                gu = self.gu_buf[:B_active]
                mi = self.mlp_buf[:B_active]
                dn = self.down_buf[:B_active]
                lg = self.logits_buf[:B_active]

                def _emit_rag_dec_step(cur_step: int):
                    self.kernels.launch(
                        "embed_rmsnorm_bw256",
                        (B_active, 1, 1),
                        (256, 1, 1),
                        cur_toks,
                        None,
                        self.embed_w,
                        self.layers[0][0],
                        res,
                        hn,
                        B_active,
                    )
                    for li in range(28):
                        in_nw, wqkv, bqkv, wo, post_nw, wgu, wd = self.layers[li]
                        torch.addmm(bqkv, hn, wqkv.t(), out=qkv)
                        self.kernels.launch(
                            "rope_kv_write_rag_dec",
                            (B_active, 1, 1),
                            (128, 1, 1),
                            qkv,
                            self._cos_tab,
                            self._sin_tab,
                            plens_gpu,
                            step_gpu,
                            q_v,
                            k_caches[li],
                            v_caches[li],
                            S_max,
                        )
                        for r0, r1, pl0 in dec_runs:
                            kv_len = pl0 + cur_step
                            self.sdpa.launch_decode(
                                q_v[r0:r1],
                                k_caches[li][r0:r1, :, :kv_len, :],
                                v_caches[li][r0:r1, :, :kv_len, :],
                                at_v[r0:r1],
                                kv_len,
                                S_max,
                            )
                        torch.mm(at_v.view(B_active, 1536), wo.t(), out=oo)
                        self._add_rmsnorm(res, oo, post_nw, hn, 256)
                        torch.mm(hn, wgu.t(), out=gu)
                        self._silu_mul(gu, mi, B_active)
                        self.lt.run_down(mi, wd, dn, self.decode_sk)
                        next_nw = self.layers[li + 1][0] if li < 27 else self.final_norm_w
                        self._add_rmsnorm(res, dn, next_nw, hn, 256)
                    torch.mm(hn, self.lm_head_w.t(), out=lg)
                    self.kernels.launch(
                        "rep_penalty_argmax_dec",
                        (B_active, 1, 1),
                        (512, 1, 1),
                        lg,
                        bitset,
                        gen_tokens,
                        cur_toks,
                        step_gpu,
                        B_active,
                        B_wave,
                    )
                    self.kernels.launch("add_int", (1, 1, 1), (1, 1, 1), step_gpu, 1)

                if reg_len >= 3:
                    self.lt._get_plan(B_active, self.decode_sk)
                    for r0, r1, pl0 in dec_runs:
                        nb = (pl0 + step + 127) // 128
                        tmpl = self.sdpa.get_decode_tmpl(nb, S_max)
                        self.sdpa.ensure_scratch(tmpl, r1 - r0, 1)
                    torch.cuda.synchronize(self.device)
                    self.cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    dec_graph = _PatchableCUDAGraph(self.drv, self.dev_idx, self.graph_pool)
                    dec_graph.capture(self.cap_stream, lambda: _emit_rag_dec_step(step), kv_lo, kv_hi)
                    for delta in range(reg_len):
                        if delta > 0:
                            dec_graph.patch_seqlen_delta(delta)
                        dec_graph.launch()
                    torch.cuda.synchronize(self.device)
                    dec_graph.destroy()
                else:
                    for s_cur in range(step, reg_end):
                        _emit_rag_dec_step(s_cur)

                step = reg_end

        gen_cpu_t = gen_tokens.t().cpu()
        self._schedule_unpack(gen_cpu_t, wave, out_map)


def _schedule_and_run(engine: _QwenEngine, tokenized_items: list, out_map: dict, defer_stray: list = None):
    by_len = {}
    for item in tokenized_items:
        by_len.setdefault(len(item[1]), []).append(item)
    ragged = []
    total_n = len(tokenized_items)
    hom_thresh = 512 if total_n >= 1024 else 1
    # Run largest plen first so _kv_pool resizes at most ONCE!
    for plen in sorted(by_len.keys(), reverse=True):
        grp = by_len[plen]
        if len(grp) >= hom_thresh:
            engine.run_homogeneous_group(plen, grp, out_map)
        else:
            ragged.extend(grp)
    if ragged:
        engine.run_ragged_items(ragged, out_map, defer_stray=defer_stray)


def generate_all(requests, model_path, device):
    if not requests:
        return []

    unique_prompts = []
    unique_max_new = []
    prompt_to_uid = {}
    req_uids = []
    req_lens = []
    for req in requests:
        p = req["prompt"]
        ln = int(req["max_new_tokens"])
        uid = prompt_to_uid.get(p)
        if uid is None:
            uid = len(unique_prompts)
            prompt_to_uid[p] = uid
            unique_prompts.append(p)
            unique_max_new.append(ln)
        elif ln > unique_max_new[uid]:
            unique_max_new[uid] = ln
        req_uids.append(uid)
        req_lens.append(ln)

    num_unique = len(unique_prompts)
    tok_path = os.path.join(model_path, "tokenizer.json")

    use_pipeline = num_unique >= 2000
    first_idx = None
    rest_idx = None
    if use_pipeline:
        order = sorted(range(num_unique), key=lambda i: len(unique_prompts[i]))
        split_k = max(512, num_unique // 4)
        cut_len = len(unique_prompts[order[split_k - 1]])
        while split_k < num_unique // 2 and len(unique_prompts[order[split_k]]) <= cut_len + 40:
            split_k += 1
        first_idx = order[:split_k]
        rest_idx = order[split_k:]

    tok_box = [None]
    items1_box = [None]
    tok_err = [None]

    def _load_tok_and_first():
        try:
            t = Tokenizer.from_file(tok_path)
            tok_box[0] = t
            if use_pipeline:
                encs1 = t.encode_batch_fast([unique_prompts[i] for i in first_idx], add_special_tokens=True)
                items1_box[0] = [
                    (first_idx[k], encs1[k].ids, unique_max_new[first_idx[k]]) for k in range(len(first_idx))
                ]
        except Exception as e:
            tok_err[0] = e

    t_tok = threading.Thread(target=_load_tok_and_first)
    t_tok.start()

    with torch.inference_mode():
        engine = _QwenEngine(model_path, device)
        t_tok.join()
        if tok_err[0] is not None:
            raise tok_err[0]
        tok = tok_box[0]

        out_map = {}
        if use_pipeline:
            items1 = items1_box[0]
            items2_box = [None]
            err2_box = [None]

            def _tok_rest():
                try:
                    encs2 = tok.encode_batch_fast([unique_prompts[i] for i in rest_idx], add_special_tokens=True)
                    items2_box[0] = [
                        (rest_idx[k], encs2[k].ids, unique_max_new[rest_idx[k]]) for k in range(len(rest_idx))
                    ]
                except Exception as e:
                    err2_box[0] = e

            t2 = threading.Thread(target=_tok_rest)
            t2.start()
            deferred = []
            _schedule_and_run(engine, items1, out_map, defer_stray=deferred)
            t2.join()
            if err2_box[0] is not None:
                raise err2_box[0]
            items2 = items2_box[0]
            if deferred:
                items2.extend(deferred)
            _schedule_and_run(engine, items2, out_map)
        else:
            encs = tok.encode_batch_fast(unique_prompts, add_special_tokens=True)
            items = [(i, encs[i].ids, unique_max_new[i]) for i in range(num_unique)]
            del encs
            _schedule_and_run(engine, items, out_map)

        engine._finish_unpack()

    return [out_map[uid][:ln] for uid, ln in zip(req_uids, req_lens)]
