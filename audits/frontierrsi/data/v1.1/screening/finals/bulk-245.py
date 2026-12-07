"""Zero-PyTorch-import, pure CUDA Driver + cuBLASLt + FlashAttention-2 engine for Qwen2.5-1.5B-Instruct on H100."""

import array
import ctypes
import json
import math
import os
import struct
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


_THIS_DIR = Path(__file__).resolve().parent

# CUDA / cuBLASLt constants
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
_CUDA_R_32F = 0
_CUDA_R_16F = 2
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUBLASLT_MATMUL_DESC_TRANSA = 3
_CUBLASLT_MATMUL_DESC_TRANSB = 4
_CUBLASLT_MATMUL_DESC_EPILOGUE = 7
_CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8
_CUBLASLT_EPILOGUE_BIAS = 4
_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
_CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2
_CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3
_RTLD_LAZY = 1
_RTLD_GLOBAL = 0x100


class _CublasLtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _CublasLtHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _CublasLtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _round_up(x, m):
    return ((x + m - 1) // m) * m


def _pad_gemm_m(M):
    if 7169 <= M <= 8192:
        return 8192
    if M >= 1024:
        return _round_up(M, 256)
    if M >= 128:
        return _round_up(M, 64)
    return _round_up(M, 8) if M >= 32 else M


def _fa_num_splits_heuristic(batch_nheads_mblocks, num_sms_eff, num_n_blocks, max_splits=128):
    if batch_nheads_mblocks >= int(0.8 * num_sms_eff):
        return 1
    max_splits = min(max_splits, num_sms_eff, num_n_blocks)
    max_eff = 0.0
    eff = []
    for ns in range(1, max_splits + 1):
        if ns > 1 and ((num_n_blocks + ns - 1) // ns) == ((num_n_blocks + ns - 2) // (ns - 1)):
            eff.append(0.0)
            continue
        n_waves = float(batch_nheads_mblocks * ns) / num_sms_eff
        e = n_waves / math.ceil(n_waves)
        if e > max_eff:
            max_eff = e
        eff.append(e)
    for ns in range(1, max_splits + 1):
        if eff[ns - 1] >= 0.85 * max_eff:
            return ns
    return 1


def _find_site_packages():
    p = Path(sysconfig.get_paths()["purelib"])
    if (p / "torch" / "lib" / "libtorch_cuda.so").exists():
        return p
    p2 = Path(sysconfig.get_paths()["platlib"])
    if (p2 / "torch" / "lib" / "libtorch_cuda.so").exists():
        return p2
    for d in Path("/opt/conda/lib").glob("python*/site-packages"):
        if (d / "torch" / "lib" / "libtorch_cuda.so").exists():
            return d
    return p


class _CudaRuntime:
    """Thin zero-overhead wrapper over libcuda.so.1, libc.so.6, libcublasLt.so.12, and libtorch_cuda.so."""

    def __init__(self, device_str):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.libc = ctypes.CDLL("libc.so.6")
        self.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long]
        self.libc.pread.restype = ctypes.c_ssize_t

        # Configure CUDA Driver API signatures
        c = self.cuda
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemAllocHost_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        c.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        c.cuMemcpyHtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        c.cuMemcpyDtoHAsync_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        c.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        c.cuMemsetD32Async.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
        c.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        c.cuStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        c.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        c.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        c.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

        # Zero-contention sequential CUDA init -> RTLD_LAZY dlopen -> cubin load
        dev_idx = int(str(device_str).split(":")[1]) if ":" in str(device_str) else 0
        assert c.cuInit(0) == 0
        self.dev = ctypes.c_int(0)
        assert c.cuDeviceGet(ctypes.byref(self.dev), dev_idx) == 0
        self.ctx = ctypes.c_void_p()
        assert c.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev) == 0
        assert c.cuCtxSetCurrent(self.ctx) == 0

        nsms = ctypes.c_int(0)
        assert c.cuDeviceGetAttribute(ctypes.byref(nsms), _CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, self.dev) == 0
        self.num_sms = nsms.value

        self.stream = ctypes.c_void_p()
        assert c.cuStreamCreate(ctypes.byref(self.stream), 0) == 0
        self.copy_stream = ctypes.c_void_p()
        assert c.cuStreamCreate(ctypes.byref(self.copy_stream), 0) == 0

        site = _find_site_packages()
        tlib = site / "torch" / "lib"
        libdl = ctypes.CDLL(None)
        libdl.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
        libdl.dlopen.restype = ctypes.c_void_p

        cudart_p = site / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12"
        cublas_lt_p = site / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12"
        cudart_s = str(cudart_p) if cudart_p.exists() else "libcudart.so.12"
        cublas_lt_s = str(cublas_lt_p) if cublas_lt_p.exists() else "libcublasLt.so.12"

        for lib_path in (
            cudart_s,
            cublas_lt_s,
            str(tlib / "libc10.so"),
            str(tlib / "libc10_cuda.so"),
            str(tlib / "libtorch_cpu.so"),
            str(tlib / "libtorch_cuda.so"),
        ):
            assert libdl.dlopen(lib_path.encode(), _RTLD_LAZY | _RTLD_GLOBAL), f"dlopen failed: {lib_path}"

        self.lt = ctypes.CDLL(cublas_lt_s)
        self.flash_lib = ctypes.CDLL(str(tlib / "libtorch_cuda.so"))

        # Load precompiled SM_90 cubin (~1 ms)
        self._load_kernels()

    def _load_kernels(self):
        cubin_path = _THIS_DIR / "kernels_sm90.cubin"
        if cubin_path.exists():
            data = cubin_path.read_bytes()
        else:
            site = _find_site_packages()
            nvrtc_p = site / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
            nvrtc = ctypes.CDLL(str(nvrtc_p) if nvrtc_p.exists() else "libnvrtc.so.12")
            src = (_THIS_DIR / "kernels.cu").read_bytes()
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"kernels.cu", 0, None, None) == 0
            opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_90", b"--fmad=false")
            assert nvrtc.nvrtcCompileProgram(prog, 2, opts) == 0
            ptx_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx = ctypes.create_string_buffer(ptx_sz.value)
            nvrtc.nvrtcGetPTX(prog, ptx)
            data = ptx.raw

        self.mod = ctypes.c_void_p()
        st = self.cuda.cuModuleLoadData(ctypes.byref(self.mod), data)
        if st != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {st}")

        names = [
            "bf16_to_fp16_vec8",
            "build_prefill_indices",
            "inc_i32_inplace",
            "build_rope_tables",
            "add_rmsnorm_decode_1536",
            "add_rmsnorm_prefill_1536",
            "add_rmsnorm_bw128_1536",
            "add_rmsnorm_bw64_1536",
            "gather_add_rmsnorm_prefill_1536",
            "scatter_rows_1536",
            "fused_silu_mul_8960_vec8",
            "rope_kv_write_prefill",
            "rope_kv_write_decode_v2",
            "unpad_rows_1536",
            "rep_penalty_eos_argmax_vec8",
            "embed_lookup_1536",
        ]
        for n in names:
            fn = ctypes.c_void_p()
            st = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, n.encode())
            if st != 0:
                raise RuntimeError(f"cuModuleGetFunction({n}) failed: {st}")
            setattr(self, "fn_" + n, fn)

        # Pre-allocated reusable ctypes arg slots for fast zero-alloc kernel launches
        self._launch = self.cuda.cuLaunchKernel
        self._u = [ctypes.c_uint64(0) for _ in range(16)]
        self._i = [ctypes.c_int32(0) for _ in range(8)]
        self._f = [ctypes.c_float(0.0) for _ in range(4)]
        self._sz = ctypes.c_size_t(0)
        self._pa = {k: (ctypes.c_void_p * k)() for k in (2, 3, 4, 5, 6, 8, 10, 11, 12)}

    def alloc(self, nbytes):
        ptr = ctypes.c_uint64(0)
        st = self.cuda.cuMemAlloc_v2(ctypes.byref(ptr), max(16, int(nbytes)))
        if st != 0:
            raise RuntimeError(f"cuMemAlloc({nbytes}) failed: {st}")
        return ptr.value

    def free(self, ptr):
        if ptr:
            self.cuda.cuMemFree_v2(ptr)

    def alloc_host(self, nbytes):
        ptr = ctypes.c_void_p(0)
        st = self.cuda.cuMemAllocHost_v2(ctypes.byref(ptr), max(16, int(nbytes)))
        if st != 0:
            raise RuntimeError(f"cuMemAllocHost({nbytes}) failed: {st}")
        return ptr.value

    def free_host(self, ptr):
        if ptr:
            self.cuda.cuMemFreeHost(ptr)

    def h2d(self, dst, src_addr, nbytes, stream=None):
        st = self.cuda.cuMemcpyHtoDAsync_v2(dst, src_addr, nbytes, stream or self.stream)
        if st != 0:
            raise RuntimeError(f"cuMemcpyHtoDAsync failed: {st}")

    def d2h(self, dst_addr, src, nbytes, stream=None):
        st = self.cuda.cuMemcpyDtoHAsync_v2(dst_addr, src, nbytes, stream or self.stream)
        if st != 0:
            raise RuntimeError(f"cuMemcpyDtoHAsync failed: {st}")

    def d2d(self, dst, src, nbytes, stream=None):
        st = self.cuda.cuMemcpyDtoDAsync_v2(dst, src, nbytes, stream or self.stream)
        if st != 0:
            raise RuntimeError(f"cuMemcpyDtoDAsync failed: {st}")

    def memset32(self, dst, val, count, stream=None):
        st = self.cuda.cuMemsetD32Async(dst, val, count, stream or self.stream)
        if st != 0:
            raise RuntimeError(f"cuMemsetD32Async failed: {st}")

    def sync(self, stream=None):
        st = self.cuda.cuStreamSynchronize(stream or self.stream)
        if st != 0:
            raise RuntimeError(f"cuStreamSynchronize failed: {st}")

    # Fast specialized launchers (zero Python allocations in hot loops)
    def launch_rmsnorm(self, fn, gx, bx, res_p, add_p, w_p, out_p, M, eps):
        u, i, f, pa = self._u, self._i, self._f, self._pa[6]
        u[0].value = res_p; u[1].value = add_p; u[2].value = w_p; u[3].value = out_p
        i[0].value = M; f[0].value = eps
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1])
        pa[2] = ctypes.addressof(u[2]); pa[3] = ctypes.addressof(u[3])
        pa[4] = ctypes.addressof(i[0]); pa[5] = ctypes.addressof(f[0])
        self._launch(fn, gx, 1, 1, bx, 1, 1, 0, self.stream, pa, None)

    def launch_silu_mul(self, gu_p, out_p, M):
        u, i, pa = self._u, self._i, self._pa[3]
        if M <= 65535:
            u[0].value = gu_p; u[1].value = out_p; i[0].value = M
            pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(i[0])
            self._launch(self.fn_fused_silu_mul_8960_vec8, 5, M, 1, 224, 1, 1, 0, self.stream, pa, None)
        else:
            for s in range(0, M, 65535):
                c = min(65535, M - s)
                u[0].value = gu_p + s * 17920 * 2
                u[1].value = out_p + s * 8960 * 2
                i[0].value = c
                pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(i[0])
                self._launch(self.fn_fused_silu_mul_8960_vec8, 5, c, 1, 224, 1, 1, 0, self.stream, pa, None)

    def launch_rope_prefill(self, qkv_p, cos_p, sin_p, pos_p, qdst_p, kvc_p, qout_p, kc_p, vc_p, kt_p, vt_p, M):
        u, i, pa = self._u, self._i, self._pa[12]
        u[0].value = qkv_p; u[1].value = cos_p; u[2].value = sin_p; u[3].value = pos_p
        u[4].value = qdst_p; u[5].value = kvc_p; u[6].value = qout_p; u[7].value = kc_p
        u[8].value = vc_p; u[9].value = kt_p; u[10].value = vt_p; i[0].value = M
        for k in range(11):
            pa[k] = ctypes.addressof(u[k])
        pa[11] = ctypes.addressof(i[0])
        self._launch(self.fn_rope_kv_write_prefill, M, 1, 1, 128, 1, 1, 0, self.stream, pa, None)

    def launch_rope_decode(self, qkv_p, cos_p, sin_p, base_pos_p, kv_bases_p, step_off, qout_p, kc_p, vc_p, B):
        u, i, pa = self._u, self._i, self._pa[10]
        u[0].value = qkv_p; u[1].value = cos_p; u[2].value = sin_p
        u[3].value = base_pos_p; u[4].value = kv_bases_p; i[0].value = step_off
        u[5].value = qout_p; u[6].value = kc_p; u[7].value = vc_p; i[1].value = B
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(u[2])
        pa[3] = ctypes.addressof(u[3]); pa[4] = ctypes.addressof(u[4]); pa[5] = ctypes.addressof(i[0])
        pa[6] = ctypes.addressof(u[5]); pa[7] = ctypes.addressof(u[6]); pa[8] = ctypes.addressof(u[7])
        pa[9] = ctypes.addressof(i[1])
        self._launch(self.fn_rope_kv_write_decode_v2, B, 1, 1, 128, 1, 1, 0, self.stream, pa, None)

    def launch_embed(self, emb_p, tok_p, out_p, M):
        u, i, pa = self._u, self._i, self._pa[4]
        u[0].value = emb_p; u[1].value = tok_p; u[2].value = out_p; i[0].value = M
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1])
        pa[2] = ctypes.addressof(u[2]); pa[3] = ctypes.addressof(i[0])
        self._launch(self.fn_embed_lookup_1536, M, 1, 1, 192, 1, 1, 0, self.stream, pa, None)

    def launch_unpad(self, src_p, idx_p, dst_p, M):
        u, i, pa = self._u, self._i, self._pa[4]
        u[0].value = src_p; u[1].value = idx_p; u[2].value = dst_p; i[0].value = M
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1])
        pa[2] = ctypes.addressof(u[2]); pa[3] = ctypes.addressof(i[0])
        self._launch(self.fn_unpad_rows_1536, M, 1, 1, 192, 1, 1, 0, self.stream, pa, None)

    def launch_inc(self, arr_p, n):
        u, i, pa = self._u, self._i, self._pa[2]
        u[0].value = arr_p; i[0].value = n
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(i[0])
        self._launch(self.fn_inc_i32_inplace, (n + 255) // 256, 1, 1, 256, 1, 1, 0, self.stream, pa, None)

    def launch_gather_rmsnorm(self, res_p, add_p, w_p, src_idx_p, dst_slot_p, out_p, B_sub, eps):
        u, i, f, pa = self._u, self._i, self._f, self._pa[8]
        u[0].value = res_p; u[1].value = add_p; u[2].value = w_p
        u[3].value = src_idx_p; u[4].value = dst_slot_p; u[5].value = out_p
        i[0].value = B_sub; f[0].value = eps
        for k in range(6):
            pa[k] = ctypes.addressof(u[k])
        pa[6] = ctypes.addressof(i[0]); pa[7] = ctypes.addressof(f[0])
        self._launch(self.fn_gather_add_rmsnorm_prefill_1536, (B_sub + 7) // 8, 1, 1, 256, 1, 1, 0, self.stream, pa, None)

    def launch_scatter_rows(self, src_p, src_idx_p, dst_slot_p, dst_p, B_sub):
        u, i, pa = self._u, self._i, self._pa[5]
        u[0].value = src_p; u[1].value = src_idx_p; u[2].value = dst_slot_p; u[3].value = dst_p; i[0].value = B_sub
        for k in range(4):
            pa[k] = ctypes.addressof(u[k])
        pa[4] = ctypes.addressof(i[0])
        self._launch(self.fn_scatter_rows_1536, B_sub, 1, 1, 192, 1, 1, 0, self.stream, pa, None)

    def launch_build_prefill_indices(self, toks_p, cu_p, slots_p, kvb_p, max_L, write_qdst, pos_p, kvc_p, qdst_p, last_src_p, seen_p, B_sub):
        u, i, pa = self._u, self._i, self._pa[12]
        u[0].value = toks_p; u[1].value = cu_p; u[2].value = slots_p; u[3].value = kvb_p
        i[0].value = max_L; i[1].value = write_qdst
        u[4].value = pos_p; u[5].value = kvc_p; u[6].value = qdst_p; u[7].value = last_src_p; u[8].value = seen_p
        i[2].value = B_sub
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(u[2]); pa[3] = ctypes.addressof(u[3])
        pa[4] = ctypes.addressof(i[0]); pa[5] = ctypes.addressof(i[1])
        pa[6] = ctypes.addressof(u[4]); pa[7] = ctypes.addressof(u[5]); pa[8] = ctypes.addressof(u[6]); pa[9] = ctypes.addressof(u[7]); pa[10] = ctypes.addressof(u[8])
        pa[11] = ctypes.addressof(i[2])
        self._launch(self.fn_build_prefill_indices, B_sub, 1, 1, 256, 1, 1, 0, self.stream, pa, None)

    def launch_argmax(self, logits_p, seen_p, cur_tok_p, gen_out_p, B, row_off, step, max_gen, pen, eos0, eos1):
        u, i, f, pa = self._u, self._i, self._f, self._pa[11]
        u[0].value = logits_p; u[1].value = seen_p; u[2].value = cur_tok_p; u[3].value = gen_out_p
        i[0].value = B; i[1].value = row_off; i[2].value = step; i[3].value = max_gen
        f[0].value = pen; i[4].value = eos0; i[5].value = eos1
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(u[2]); pa[3] = ctypes.addressof(u[3])
        pa[4] = ctypes.addressof(i[0]); pa[5] = ctypes.addressof(i[1]); pa[6] = ctypes.addressof(i[2]); pa[7] = ctypes.addressof(i[3])
        pa[8] = ctypes.addressof(f[0]); pa[9] = ctypes.addressof(i[4]); pa[10] = ctypes.addressof(i[5])
        self._launch(self.fn_rep_penalty_eos_argmax_vec8, B, 1, 1, 256, 1, 1, 0, self.stream, pa, None)

    def launch_bf16_to_fp16(self, src_p, dst_p, n_elems):
        u, pa = self._u, self._pa[3]
        u[0].value = src_p; u[1].value = dst_p; self._sz.value = n_elems
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1]); pa[2] = ctypes.addressof(self._sz)
        self._launch(self.fn_bf16_to_fp16_vec8, (n_elems + 2047) // 2048, 1, 1, 256, 1, 1, 0, self.stream, pa, None)

    def launch_build_rope(self, cos_p, sin_p, max_pos, theta):
        u, i, f, pa = self._u, self._i, self._f, self._pa[4]
        u[0].value = cos_p; u[1].value = sin_p; i[0].value = max_pos; f[0].value = theta
        pa[0] = ctypes.addressof(u[0]); pa[1] = ctypes.addressof(u[1])
        pa[2] = ctypes.addressof(i[0]); pa[3] = ctypes.addressof(f[0])
        self._launch(self.fn_build_rope_tables, max_pos, 1, 1, 64, 1, 1, 0, self.stream, pa, None)


# ---------------------------------------------------------------------------
# Pure cuBLASLt GEMM engine (ALL 5 GEMMs, runtime autotuned, bitwise exact!)
# ---------------------------------------------------------------------------

class _CublasLtGemm:
    def __init__(self, rt: _CudaRuntime, ws_bytes=256 * 1024 * 1024):
        self.rt = rt
        self.lt = rt.lt
        self.lt.cublasLtMatmul.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self.handle = ctypes.c_void_p()
        assert self.lt.cublasLtCreate(ctypes.byref(self.handle)) == 0

        self.ws_bytes = ws_bytes
        self.ws_ptr = rt.alloc(ws_bytes)
        self.pref = ctypes.c_void_p()
        assert self.lt.cublasLtMatmulPreferenceCreate(ctypes.byref(self.pref)) == 0
        ws_c = ctypes.c_uint64(ws_bytes)
        assert self.lt.cublasLtMatmulPreferenceSetAttribute(
            self.pref, _CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws_c), 8
        ) == 0

        # 32 MiB pref matching PyTorch's default workspace for baseline down_proj splitK queries
        self.pref_pt = ctypes.c_void_p()
        assert self.lt.cublasLtMatmulPreferenceCreate(ctypes.byref(self.pref_pt)) == 0
        ws_pt = ctypes.c_uint64(32 * 1024 * 1024)
        assert self.lt.cublasLtMatmulPreferenceSetAttribute(
            self.pref_pt, _CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws_pt), 8
        ) == 0

        self.desc_plain = self._make_desc(bias_ptr=0)
        self._bias_descs = {}  # bias_ptr -> desc
        self._layout_a = {}    # (N, K) -> layout
        self._plan_cache = {}  # (N, K, has_bias, M, sk, red) -> (la, lb, lc, algo, algo_ref)
        self._splitk_cache = {}

        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)
        self._alpha_p = ctypes.byref(self.alpha)
        self._beta_p = ctypes.byref(self.beta)
        self._mm = self.lt.cublasLtMatmul

    def _make_desc(self, bias_ptr=0):
        desc = ctypes.c_void_p()
        assert self.lt.cublasLtMatmulDescCreate(ctypes.byref(desc), _CUBLAS_COMPUTE_32F, _CUDA_R_32F) == 0
        ta = ctypes.c_int32(_CUBLAS_OP_T)
        tb = ctypes.c_int32(_CUBLAS_OP_N)
        assert self.lt.cublasLtMatmulDescSetAttribute(desc, _CUBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(ta), 4) == 0
        assert self.lt.cublasLtMatmulDescSetAttribute(desc, _CUBLASLT_MATMUL_DESC_TRANSB, ctypes.byref(tb), 4) == 0
        if bias_ptr:
            ep = ctypes.c_int32(_CUBLASLT_EPILOGUE_BIAS)
            bp = ctypes.c_uint64(bias_ptr)
            assert self.lt.cublasLtMatmulDescSetAttribute(desc, _CUBLASLT_MATMUL_DESC_EPILOGUE, ctypes.byref(ep), 4) == 0
            assert self.lt.cublasLtMatmulDescSetAttribute(desc, _CUBLASLT_MATMUL_DESC_BIAS_POINTER, ctypes.byref(bp), 8) == 0
        return desc

    def get_bias_desc(self, bias_ptr):
        d = self._bias_descs.get(bias_ptr)
        if d is None:
            d = self._make_desc(bias_ptr=bias_ptr)
            self._bias_descs[bias_ptr] = d
        return d

    def _get_la(self, N, K):
        la = self._layout_a.get((N, K))
        if la is None:
            la = ctypes.c_void_p()
            assert self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(la), _CUDA_R_16F, K, N, K) == 0
            self._layout_a[(N, K)] = la
        return la

    def _get_attr(self, algo, attr):
        v = ctypes.c_int32(0)
        sz = ctypes.c_size_t(0)
        st = self.lt.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), 4, ctypes.byref(sz))
        return v.value if st == 0 else 0

    def _set_attr(self, algo, attr, val):
        v = ctypes.c_int32(val)
        return self.lt.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), 4)

    def get_down_baseline_splitk(self, M):
        res = self._splitk_cache.get(M)
        if res is not None:
            return res
        la = self._get_la(1536, 8960)
        lb, lc = ctypes.c_void_p(), ctypes.c_void_p()
        self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lb), _CUDA_R_16F, 8960, M, 8960)
        self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lc), _CUDA_R_16F, 1536, M, 1536)
        hr = (_CublasLtHeuristicResult * 1)()
        n_ret = ctypes.c_int(0)
        self.lt.cublasLtMatmulAlgoGetHeuristic(
            self.handle, self.desc_plain, la, lb, lc, lc, self.pref_pt, 1, hr, ctypes.byref(n_ret)
        )
        sk = self._get_attr(hr[0].algo, _CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
        red = self._get_attr(hr[0].algo, _CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)
        self.lt.cublasLtMatrixLayoutDestroy(lb)
        self.lt.cublasLtMatrixLayoutDestroy(lc)
        self._splitk_cache[M] = (sk, red)
        return sk, red

    # 700W steady-state end-to-end verified optimal hr[idx] preferences (all bitwise-exact!)
    _PREF_HR = {
        (2048, 1536, True, 8192, None, None): 4,
        (17920, 1536, False, 8192, None, None): 6,
        (1536, 8960, False, 8192, 1, 0): 1,
        (151936, 1536, False, 1024, None, None): 1,
    }

    def _get_plan(self, N, K, M, desc_for_heur, has_bias, sk, red):
        key = (N, K, has_bias, M, sk, red)
        plan = self._plan_cache.get(key)
        if plan is not None:
            return plan
        la = self._get_la(N, K)
        lb, lc = ctypes.c_void_p(), ctypes.c_void_p()
        assert self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lb), _CUDA_R_16F, K, M, K) == 0
        assert self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lc), _CUDA_R_16F, N, M, N) == 0
        hr = (_CublasLtHeuristicResult * 16)()
        n_ret = ctypes.c_int(0)
        assert self.lt.cublasLtMatmulAlgoGetHeuristic(
            self.handle, desc_for_heur, la, lb, lc, lc, self.pref, 16, hr, ctypes.byref(n_ret)
        ) == 0

        pref_idx = self._PREF_HR.get(key)
        if pref_idx is None and 3000 <= M <= 3600:
            if not has_bias and N == 1536 and K == 1536 and sk is None:
                pref_idx = 4
            elif not has_bias and N == 1536 and K == 8960 and sk == 3:
                pref_idx = 7

        order = list(range(n_ret.value))
        if pref_idx is not None and pref_idx < n_ret.value:
            order.remove(pref_idx)
            order.insert(0, pref_idx)

        chosen = None
        if sk is None:
            # Strictly enforce splitK <= 1 for 100% bitwise exactness with baseline!
            for i in order:
                cand = _CublasLtAlgo()
                ctypes.memmove(ctypes.byref(cand), ctypes.byref(hr[i].algo), ctypes.sizeof(_CublasLtAlgo))
                if self._get_attr(cand, _CUBLASLT_ALGO_CONFIG_SPLITK_NUM) <= 1:
                    chosen = cand
                    break
            if chosen is None and n_ret.value > 0:
                chosen = _CublasLtAlgo()
                ctypes.memmove(ctypes.byref(chosen), ctypes.byref(hr[0].algo), ctypes.sizeof(_CublasLtAlgo))
        else:
            for i in order:
                cand = _CublasLtAlgo()
                ctypes.memmove(ctypes.byref(cand), ctypes.byref(hr[i].algo), ctypes.sizeof(_CublasLtAlgo))
                self._set_attr(cand, _CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk)
                self._set_attr(cand, _CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red)
                chk = _CublasLtHeuristicResult()
                st = self.lt.cublasLtMatmulAlgoCheck(
                    self.handle, desc_for_heur, la, lb, lc, lc, ctypes.byref(cand), ctypes.byref(chk)
                )
                if st == 0 and chk.workspaceSize <= self.ws_bytes:
                    chosen = cand
                    break
            if chosen is None:
                ref_m = 64 if sk == 3 else (128 if sk == 2 else 256)
                lb_r, lc_r = ctypes.c_void_p(), ctypes.c_void_p()
                self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lb_r), _CUDA_R_16F, K, ref_m, K)
                self.lt.cublasLtMatrixLayoutCreate(ctypes.byref(lc_r), _CUDA_R_16F, N, ref_m, N)
                hr_r = (_CublasLtHeuristicResult * 1)()
                n_r = ctypes.c_int(0)
                self.lt.cublasLtMatmulAlgoGetHeuristic(
                    self.handle, desc_for_heur, la, lb_r, lc_r, lc_r, self.pref, 1, hr_r, ctypes.byref(n_r)
                )
                chosen = _CublasLtAlgo()
                ctypes.memmove(ctypes.byref(chosen), ctypes.byref(hr_r[0].algo), ctypes.sizeof(_CublasLtAlgo))
                self.lt.cublasLtMatrixLayoutDestroy(lb_r)
                self.lt.cublasLtMatrixLayoutDestroy(lc_r)

        plan = (la, lb, lc, chosen, ctypes.byref(chosen))
        self._plan_cache[key] = plan
        return plan

    def gemm(self, x_p, w_p, out_p, M, N, K, bias_desc=None, sk=None, red=None):
        desc = bias_desc if bias_desc is not None else self.desc_plain
        has_bias = bias_desc is not None
        if sk is not None and sk > 1:
            max_m = self.ws_bytes // (N * sk * 4)
            if M > max_m:
                step = max(1, (max_m // 64) * 64)
                for s in range(0, M, step):
                    c = min(step, M - s)
                    self.gemm(x_p + s * K * 2, w_p, out_p + s * N * 2, c, N, K, bias_desc, sk, red)
                return
        la, lb, lc, _algo, algo_ref = self._get_plan(N, K, M, desc, has_bias, sk, red)
        st = self._mm(
            self.handle, desc,
            self._alpha_p,
            w_p, la,
            x_p, lb,
            self._beta_p,
            out_p, lc,
            out_p, lc,
            algo_ref,
            self.ws_ptr, self.ws_bytes,
            self.rt.stream,
        )
        if st != 0:
            raise RuntimeError(f"cublasLtMatmul failed: st={st} M={M} N={N} K={K} sk={sk}")

    def close(self):
        self.rt.free(self.ws_ptr)
        self.ws_ptr = 0


# ---------------------------------------------------------------------------
# Direct PyTorch FlashAttention-2 dispatch (pure ctypes, ZERO import torch!)
# ---------------------------------------------------------------------------

class _DirectFlashAttn:
    def __init__(self, rt: _CudaRuntime):
        self.rt = rt
        self.num_sms_eff = rt.num_sms * 2
        fl = rt.flash_lib
        self.run_fwd_causal = fl[
            "_ZN13pytorch_flash12run_mha_fwd_IN7cutlass6half_tELi128ELb1EEEvRNS_16Flash_fwd_paramsEP11CUstream_st"
        ]
        self.run_fwd_noncausal = fl[
            "_ZN13pytorch_flash12run_mha_fwd_IN7cutlass6half_tELi128ELb0EEEvRNS_16Flash_fwd_paramsEP11CUstream_st"
        ]
        self.run_splitkv_causal = fl[
            "_ZN13pytorch_flash28run_mha_fwd_splitkv_dispatchIN7cutlass6half_tELi128ELb1EEEvRNS_16Flash_fwd_paramsEP11CUstream_st"
        ]
        self.run_splitkv_noncausal = fl[
            "_ZN13pytorch_flash28run_mha_fwd_splitkv_dispatchIN7cutlass6half_tELi128ELb0EEEvRNS_16Flash_fwd_paramsEP11CUstream_st"
        ]
        for fn in (self.run_fwd_causal, self.run_fwd_noncausal, self.run_splitkv_causal, self.run_splitkv_noncausal):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        self.scale = 1.0 / math.sqrt(128.0)
        self.scale_log2 = self.scale * math.log2(math.e)
        self._buf = bytearray(512)
        self._cbuf = (ctypes.c_char * 512).from_buffer(self._buf)
        self._cbuf_ref = ctypes.byref(self._cbuf)
        struct.pack_into("<fBxxxff", self._buf, 0x174, 1.0, 255, 1.0, self.scale)

        self._oacc_cap = 52 * 1024 * 1024
        self._lse_cap = 2 * 1024 * 1024
        self._lseacc_cap = 4 * 1024 * 1024
        self._oacc_p = rt.alloc(self._oacc_cap * 4)
        self._lse_p = rt.alloc(self._lse_cap * 4)
        self._lseacc_p = rt.alloc(self._lseacc_cap * 4)

        self._prefill_ns_cache = {}
        self._decode_ns_cache = {}

    def prefill_num_splits(self, L):
        res = self._prefill_ns_cache.get(L)
        if res is None:
            res = _fa_num_splits_heuristic(12 * ((L + 63) // 64), self.num_sms_eff, (L + 127) // 128, 128)
            self._prefill_ns_cache[L] = res
        return res

    def decode_num_splits(self, kvL):
        n128 = (kvL + 127) // 128
        res = self._decode_ns_cache.get(n128)
        if res is None:
            res = _fa_num_splits_heuristic(12, self.num_sms_eff, n128, 128)
            self._decode_ns_cache[n128] = res
        return res

    def _ensure_scratch(self, need_oacc, need_lse, need_lseacc):
        if self._oacc_cap < need_oacc:
            self.rt.free(self._oacc_p)
            self._oacc_cap = need_oacc
            self._oacc_p = self.rt.alloc(need_oacc * 4)
        if self._lse_cap < need_lse:
            self.rt.free(self._lse_p)
            self._lse_cap = need_lse
            self._lse_p = self.rt.alloc(need_lse * 4)
        if self._lseacc_cap < need_lseacc:
            self.rt.free(self._lseacc_p)
            self._lseacc_cap = need_lseacc
            self._lseacc_p = self.rt.alloc(need_lseacc * 4)

    def forward_prefill_dense(self, q_p, k_p, v_p, o_p, B, L, kv_stride_toks, num_splits):
        """Dense causal prefill: Q/O are [B, L, 12, 128], K/V are [B, kv_stride_toks, 2, 128][:, :L]."""
        need_lse = B * 12 * L
        need_oacc = num_splits * B * 12 * L * 128 if num_splits > 1 else 1
        need_lseacc = num_splits * B * 12 * L if num_splits > 1 else 1
        self._ensure_scratch(need_oacc, need_lse, need_lseacc)

        q_bs = L * 1536
        kv_bs = kv_stride_toks * 256
        buf = self._buf
        struct.pack_into("<QQQ", buf, 0x00, q_p, k_p, v_p)
        struct.pack_into("<qqq", buf, 0x18, q_bs, kv_bs, kv_bs)
        struct.pack_into("<qqq", buf, 0x30, 1536, 256, 256)
        struct.pack_into("<qqq", buf, 0x48, 128, 128, 128)
        struct.pack_into("<iii", buf, 0x60, 12, 2, 6)
        struct.pack_into("<QQ", buf, 0x70, o_p, self._oacc_p)
        struct.pack_into("<qqq", buf, 0x80, q_bs, 1536, 128)
        struct.pack_into("<QQQ", buf, 0x98, 0, self._lse_p, self._lseacc_p)
        struct.pack_into("<iiii", buf, 0xB0, B, L, L, 0)
        struct.pack_into("<iiii", buf, 0xC0, 128, _round_up(L, 128), _round_up(L, 128), 128)
        struct.pack_into("<iiff", buf, 0xD0, 0, B * L, self.scale, self.scale_log2)
        struct.pack_into("<QQQQ", buf, 0xE0, 0, 0, 0, 0)
        struct.pack_into("<iif", buf, 0x184, -1, 0, 0.0)
        struct.pack_into("<BBBBi", buf, 0x1B0, 0, 1, 1, 0, num_splits)
        struct.pack_into("<BB", buf, 0x1C8, 0, 0)
        (self.run_fwd_causal if num_splits == 1 else self.run_splitkv_causal)(self._cbuf_ref, self.rt.stream)

    def forward_prefill_varlen_ns1(self, q_p, k_p, v_p, o_p, cu_q_p, B, total_q, max_L):
        """Zero-copy varlen causal prefill (num_splits=1)."""
        self._ensure_scratch(1, 12 * total_q, 1)
        buf = self._buf
        struct.pack_into("<QQQ", buf, 0x00, q_p, k_p, v_p)
        struct.pack_into("<qqq", buf, 0x18, 0, 0, 0)
        struct.pack_into("<qqq", buf, 0x30, 1536, 256, 256)
        struct.pack_into("<qqq", buf, 0x48, 128, 128, 128)
        struct.pack_into("<iii", buf, 0x60, 12, 2, 6)
        struct.pack_into("<QQ", buf, 0x70, o_p, 0)
        struct.pack_into("<qqq", buf, 0x80, 0, 1536, 128)
        struct.pack_into("<QQQ", buf, 0x98, 0, self._lse_p, 0)
        struct.pack_into("<iiii", buf, 0xB0, B, max_L, max_L, 0)
        struct.pack_into("<iiii", buf, 0xC0, 128, _round_up(max_L, 128), _round_up(max_L, 128), 128)
        struct.pack_into("<iiff", buf, 0xD0, 0, total_q, self.scale, self.scale_log2)
        struct.pack_into("<QQQQ", buf, 0xE0, cu_q_p, cu_q_p, 0, 0)
        struct.pack_into("<iif", buf, 0x184, -1, 0, 0.0)
        struct.pack_into("<BBBBi", buf, 0x1B0, 0, 1, 1, 0, 1)
        struct.pack_into("<BB", buf, 0x1C8, 1, 0)
        self.run_fwd_causal(self._cbuf_ref, self.rt.stream)

    def forward_decode_gqa_packed(self, q_p, k_p, v_p, o_p, seqused_k_p, B, kv_cap, max_kvL, num_splits):
        """
        Zero-copy GQA-packed decode attention!
        Q/O memory layout is [B, 12, 128], viewed zero-copy as [B, seqlen_q=6, h=2, d=128]:
          batch_stride = 1536, row_stride (q_idx in 0..5) = 128, head_stride (kv_head in 0..1) = 768!
        K/V layout is [B, kv_cap, 2, 128]:
          batch_stride = kv_cap * 256, row_stride = 256, head_stride = 128!
        """
        need_lse = B * 12
        need_oacc = num_splits * B * 12 * 128 if num_splits > 1 else 1
        need_lseacc = num_splits * B * 12 if num_splits > 1 else 1
        self._ensure_scratch(need_oacc, need_lse, need_lseacc)

        kv_bs = kv_cap * 256
        buf = self._buf
        struct.pack_into("<QQQ", buf, 0x00, q_p, k_p, v_p)
        struct.pack_into("<qqq", buf, 0x18, 1536, kv_bs, kv_bs)
        struct.pack_into("<qqq", buf, 0x30, 128, 256, 256)
        struct.pack_into("<qqq", buf, 0x48, 768, 128, 128)
        struct.pack_into("<iii", buf, 0x60, 2, 2, 1)
        struct.pack_into("<QQ", buf, 0x70, o_p, self._oacc_p)
        struct.pack_into("<qqq", buf, 0x80, 1536, 128, 768)
        struct.pack_into("<QQQ", buf, 0x98, 0, self._lse_p, self._lseacc_p)
        struct.pack_into("<iiii", buf, 0xB0, B, 6, max_kvL, 0)
        struct.pack_into("<iiii", buf, 0xC0, 128, 128, _round_up(max_kvL, 128), 128)
        struct.pack_into("<iiff", buf, 0xD0, 0, B * 6, self.scale, self.scale_log2)
        struct.pack_into("<QQQQ", buf, 0xE0, 0, 0, 0, seqused_k_p)
        struct.pack_into("<iif", buf, 0x184, -1, -1, 0.0)
        struct.pack_into("<BBBBi", buf, 0x1B0, 0, 0, 0, 0, num_splits)
        struct.pack_into("<BB", buf, 0x1C8, 0, 0)
        (self.run_fwd_noncausal if num_splits == 1 else self.run_splitkv_noncausal)(self._cbuf_ref, self.rt.stream)

    def close(self):
        self.rt.free(self._oacc_p)
        self.rt.free(self._lse_p)
        self.rt.free(self._lseacc_p)


# ---------------------------------------------------------------------------
# Fast zero-torch safetensors loading -> GPU BF16->FP16 -> packed slab
# ---------------------------------------------------------------------------

def _load_qwen2_weights(model_path, rt: _CudaRuntime, gemm: _CublasLtGemm):
    model_dir = Path(model_path)
    cfg = json.loads((model_dir / "config.json").read_text())
    gen_cfg = json.loads((model_dir / "generation_config.json").read_text())

    st_path = str(model_dir / "model.safetensors")
    fsize = os.path.getsize(st_path)
    with open(st_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
    data_off = 8 + hdr_len
    data_size = fsize - data_off

    gpu_raw = rt.alloc(data_size)
    chunk_sz = 16 * 1024 * 1024
    pins = [rt.alloc_host(chunk_sz), rt.alloc_host(chunk_sz)]
    evs = [ctypes.c_void_p(), ctypes.c_void_p()]
    rt.cuda.cuEventCreate(ctypes.byref(evs[0]), 2)  # CU_EVENT_DISABLE_TIMING=2
    rt.cuda.cuEventCreate(ctypes.byref(evs[1]), 2)

    fd = os.open(st_path, os.O_RDONLY)
    mm_addr = rt.libc.mmap(None, fsize, 1, 2, fd, 0)
    try:
        use_mmap = (mm_addr is not None and mm_addr != ctypes.c_void_p(-1).value)
        n_threads = 6
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            def _pread_range(dst, s, e, f_off):
                pos = s
                while pos < e:
                    r = rt.libc.pread(fd, dst + pos, e - pos, f_off + pos)
                    if r <= 0:
                        raise IOError(f"pread failed at {f_off + pos}")
                    pos += r

            off = 0
            idx = 0
            while off < data_size:
                n = min(chunk_sz, data_size - off)
                b = idx & 1
                if idx >= 2:
                    rt.cuda.cuEventSynchronize(evs[b])
                dst_ptr = pins[b]
                sub = (n + n_threads - 1) // n_threads
                if use_mmap:
                    src_base = mm_addr + data_off + off
                    futs = [
                        ex.submit(rt.libc.memcpy, dst_ptr + i * sub, src_base + i * sub, min(sub, n - i * sub))
                        for i in range(n_threads)
                        if i * sub < n
                    ]
                else:
                    futs = [
                        ex.submit(_pread_range, dst_ptr, i * sub, min(n, (i + 1) * sub), data_off + off)
                        for i in range(n_threads)
                        if i * sub < n
                    ]
                for fut in futs:
                    fut.result()
                rt.h2d(gpu_raw + off, dst_ptr, n, stream=rt.copy_stream)
                rt.cuda.cuEventRecord(evs[b], rt.copy_stream)
                off += n
                idx += 1
        if idx > 0:
            rt.cuda.cuStreamWaitEvent(rt.stream, evs[(idx - 1) & 1], 0)
        if idx > 1:
            rt.cuda.cuStreamWaitEvent(rt.stream, evs[(idx - 2) & 1], 0)
        rt.sync(rt.copy_stream)
    finally:
        if mm_addr is not None and mm_addr != ctypes.c_void_p(-1).value:
            rt.libc.munmap(ctypes.c_void_p(mm_addr), fsize)
        os.close(fd)
        rt.cuda.cuEventDestroy_v2(evs[0])
        rt.cuda.cuEventDestroy_v2(evs[1])
        rt.free_host(pins[0])
        rt.free_host(pins[1])

    tensor_metas = {k: v for k, v in header.items() if k != "__metadata__"}
    dtypes = set(v["dtype"] for v in tensor_metas.values())
    if dtypes not in ({"BF16"}, {"F16"}):
        rt.free(gpu_raw)
        raise RuntimeError(f"Unsupported safetensors dtypes: {dtypes}")
    is_bf16 = (dtypes == {"BF16"})

    num_layers = int(cfg["num_hidden_layers"])
    def _span(name):
        s, e = tensor_metas[name]["data_offsets"]
        return gpu_raw + s, e - s

    plan_copies = []
    cursor = 0
    def _alloc_copy(src_list):
        nonlocal cursor
        cursor = _round_up(cursor, 256)
        start = cursor
        for sp, nb in src_list:
            plan_copies.append((cursor, sp, nb))
            cursor += nb
        return start

    embed_off = _alloc_copy([_span("model.embed_tokens.weight")])
    lm_off = _alloc_copy([_span("lm_head.weight")]) if "lm_head.weight" in tensor_metas else embed_off
    fnorm_off = _alloc_copy([_span("model.norm.weight")])

    layer_offs = []
    for l in range(num_layers):
        p = f"model.layers.{l}"
        n1_o = _alloc_copy([_span(f"{p}.input_layernorm.weight")])
        qkv_w_o = _alloc_copy([
            _span(f"{p}.self_attn.q_proj.weight"),
            _span(f"{p}.self_attn.k_proj.weight"),
            _span(f"{p}.self_attn.v_proj.weight"),
        ])
        qkv_b_o = _alloc_copy([
            _span(f"{p}.self_attn.q_proj.bias"),
            _span(f"{p}.self_attn.k_proj.bias"),
            _span(f"{p}.self_attn.v_proj.bias"),
        ])
        o_w_o = _alloc_copy([_span(f"{p}.self_attn.o_proj.weight")])
        n2_o = _alloc_copy([_span(f"{p}.post_attention_layernorm.weight")])
        gu_w_o = _alloc_copy([
            _span(f"{p}.mlp.gate_proj.weight"),
            _span(f"{p}.mlp.up_proj.weight"),
        ])
        dn_w_o = _alloc_copy([_span(f"{p}.mlp.down_proj.weight")])
        layer_offs.append((n1_o, qkv_w_o, qkv_b_o, o_w_o, n2_o, gu_w_o, dn_w_o))

    slab_p = rt.alloc(cursor)
    if is_bf16:
        all_aligned = all(((src_p & 15) == 0 and ((slab_p + dst_off) & 15) == 0) for dst_off, src_p, _ in plan_copies)
        if all_aligned:
            for dst_off, src_p, nb in plan_copies:
                rt.launch_bf16_to_fp16(src_p, slab_p + dst_off, nb // 2)
        else:
            gpu_fp16 = rt.alloc(data_size)
            rt.launch_bf16_to_fp16(gpu_raw, gpu_fp16, data_size // 2)
            for dst_off, src_p, nb in plan_copies:
                rt.d2d(slab_p + dst_off, gpu_fp16 + (src_p - gpu_raw), nb)
            rt.free(gpu_fp16)
    else:
        for dst_off, src_p, nb in plan_copies:
            rt.d2d(slab_p + dst_off, src_p, nb)
    rt.free(gpu_raw)

    layers = []
    for n1_o, qkv_w_o, qkv_b_o, o_w_o, n2_o, gu_w_o, dn_w_o in layer_offs:
        qkv_b_desc = gemm.get_bias_desc(slab_p + qkv_b_o)
        layers.append((
            slab_p + n1_o,
            slab_p + qkv_w_o,
            qkv_b_desc,
            slab_p + o_w_o,
            slab_p + n2_o,
            slab_p + gu_w_o,
            slab_p + dn_w_o,
        ))

    eos_raw = gen_cfg.get("eos_token_id", cfg.get("eos_token_id", [151645, 151643]))
    if isinstance(eos_raw, int):
        eos_ids = [eos_raw, eos_raw]
    elif len(eos_raw) == 1:
        eos_ids = [eos_raw[0], eos_raw[0]]
    else:
        eos_ids = [int(eos_raw[0]), int(eos_raw[1])]

    return {
        "slab_p": slab_p,
        "rep_penalty": float(gen_cfg.get("repetition_penalty", 1.1)),
        "eos_ids": eos_ids,
        "rms_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(cfg.get("rope_theta", 1000000.0)),
        "embed_p": slab_p + embed_off,
        "lm_head_p": slab_p + lm_off,
        "final_norm_p": slab_p + fnorm_off,
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Pure-CUDA Qwen2 Engine
# ---------------------------------------------------------------------------

class _Qwen2Engine:
    def __init__(self, model_path, device):
        self.rt = _CudaRuntime(device)
        self.gemm = _CublasLtGemm(self.rt)
        self.fa = _DirectFlashAttn(self.rt)
        self.w = _load_qwen2_weights(model_path, self.rt, self.gemm)

        self.rope_cap = 4096
        self.cos_p = self.rt.alloc(self.rope_cap * 128 * 2)
        self.sin_p = self.rt.alloc(self.rope_cap * 128 * 2)
        self.rt.launch_build_rope(self.cos_p, self.sin_p, self.rope_cap, self.w["rope_theta"])

        # Reusable activation buffers (sized for optimal M = 8192 WGMMA sweet spot!)
        self.M_cap = 0
        self.act_slab = 0
        self._ensure_act_buffers(8192)

        self.lm_chunk = 1024
        self.logits_p = self.rt.alloc(self.lm_chunk * 151936 * 2)

        self.pad_cap = 0
        self.pad_slab = 0
        self.kv_pool_p = 0
        self.kv_pool_toks = 0

    def _ensure_act_buffers(self, M):
        if self.M_cap >= M:
            return
        self.rt.free(self.act_slab)
        self.M_cap = M
        sizes = [
            ("hid_p", M * 1536 * 2),
            ("nrm_p", M * 1536 * 2),
            ("qkv_p", M * 2048 * 2),
            ("q_p",   M * 1536 * 2),
            ("kt_p",  M * 256 * 2),
            ("vt_p",  M * 256 * 2),
            ("aout_p",M * 1536 * 2),
            ("oout_p",M * 1536 * 2),
            ("gu_p",  M * 17920 * 2),
            ("mlp_p", M * 8960 * 2),
            ("dn_p",  M * 1536 * 2),
            ("pos_p", M * 4),
            ("kvc_p", M * 4),
            ("qdst_p",M * 4),
        ]
        off = 0
        offs = {}
        for name, nb in sizes:
            off = _round_up(off, 256)
            offs[name] = off
            off += nb
        off = _round_up(off, 256)
        self.act_slab = self.rt.alloc(off)
        # Zero-init once so padded dummy GEMM rows never hold NaN/Inf/subnormals
        self.rt.memset32(self.act_slab, 0, off // 4)
        for name, o in offs.items():
            setattr(self, name, self.act_slab + o)

    def _ensure_pad_buffers(self, n_tokens):
        if self.pad_cap >= n_tokens:
            return
        self.rt.free(self.pad_slab)
        self.pad_cap = n_tokens
        sizes = [
            ("qpad_p", n_tokens * 1536 * 2),
            ("kpad_p", n_tokens * 256 * 2),
            ("vpad_p", n_tokens * 256 * 2),
            ("opad_p", n_tokens * 1536 * 2),
        ]
        off = 0
        offs = {}
        for name, nb in sizes:
            off = _round_up(off, 256)
            offs[name] = off
            off += nb
        off = _round_up(off, 256)
        self.pad_slab = self.rt.alloc(off)
        self.rt.memset32(self.pad_slab, 0, off // 4)
        for name, o in offs.items():
            setattr(self, name, self.pad_slab + o)

    def _ensure_kv_pool(self, need_toks):
        if self.kv_pool_toks >= need_toks:
            return
        self.rt.free(self.kv_pool_p)
        self.kv_pool_p = 0
        self.kv_pool_toks = 0
        num_layers = len(self.w["layers"])
        # Layout: [num_layers, 2, need_toks, 2, 128] fp16 -> 1024 bytes/tok per layer (512B K + 512B V)
        self.kv_layer_plane_bytes = need_toks * 256 * 2
        self.kv_pool_p = self.rt.alloc(num_layers * 2 * self.kv_layer_plane_bytes)
        self.kv_pool_toks = need_toks

    def _ensure_rope(self, need_pos):
        if self.rope_cap >= need_pos:
            return
        self.rt.free(self.cos_p)
        self.rt.free(self.sin_p)
        self.rope_cap = _round_up(need_pos, 1024)
        self.cos_p = self.rt.alloc(self.rope_cap * 128 * 2)
        self.sin_p = self.rt.alloc(self.rope_cap * 128 * 2)
        self.rt.launch_build_rope(self.cos_p, self.sin_p, self.rope_cap, self.w["rope_theta"])

    def _run_lm_head_and_sample(self, h_norm_p, seen_p, cur_tok_p, gen_out_p, B_act, step, max_gen):
        lm_p = self.w["lm_head_p"]
        rep = self.w["rep_penalty"]
        eos0, eos1 = self.w["eos_ids"]
        rt = self.rt
        gemm = self.gemm
        logits_p = self.logits_p
        for s in range(0, B_act, self.lm_chunk):
            c = min(self.lm_chunk, B_act - s)
            gemm.gemm(h_norm_p + s * 1536 * 2, lm_p, logits_p, c, 151936, 1536)
            rt.launch_argmax(logits_p, seen_p, cur_tok_p, gen_out_p, c, s, step, max_gen, rep, eos0, eos1)

    def run_super_batch(self, batch_items, results):
        if not batch_items:
            return

        # Sort by (max_new_tokens DESC, kv_group ASC, prompt_len ASC)
        batch_items.sort(key=lambda x: (-x[2], (len(x[1]) + 127) // 128, len(x[1])))
        B = len(batch_items)
        prompt_lens = [len(x[1]) for x in batch_items]
        max_news = [x[2] for x in batch_items]
        max_gen = max_news[0]

        # Build tight KV segments
        segments = []
        kv_bases = [0] * B
        slot_to_seg = [0] * B
        tok_cursor = 0
        max_kv_pos = 0
        s0 = 0
        while s0 < B:
            mnt0 = max_news[s0]
            grp0 = (prompt_lens[s0] + 127) // 128
            s1 = s0 + 1
            while s1 < B and max_news[s1] == mnt0 and ((prompt_lens[s1] + 127) // 128) == grp0:
                s1 += 1
            seg_kv_cap = prompt_lens[s1 - 1] + mnt0
            if seg_kv_cap > max_kv_pos:
                max_kv_pos = seg_kv_cap
            seg_id = len(segments)
            segments.append((s0, s1, seg_kv_cap, tok_cursor))
            for i in range(s0, s1):
                kv_bases[i] = tok_cursor + (i - s0) * seg_kv_cap
                slot_to_seg[i] = seg_id
            tok_cursor += (s1 - s0) * seg_kv_cap
            s0 = s1

        self._ensure_rope(max_kv_pos + 16)
        self._ensure_kv_pool(tok_cursor)

        rt = self.rt
        gemm = self.gemm
        fa = self.fa
        eps = self.w["rms_eps"]
        layers = self.w["layers"]
        num_layers = len(layers)
        cos_p, sin_p = self.cos_p, self.sin_p
        embed_p = self.w["embed_p"]
        final_norm_p = self.w["final_norm_p"]

        # Group prefill slots by (down_sk, down_red, nblk, ns, rms_mode)
        groups = {}
        for slot in range(B):
            L = prompt_lens[slot]
            sk, red = gemm.get_down_baseline_splitk(L)
            nblk = (L + 127) // 128
            ns = fa.prefill_num_splits(L)
            rms_mode = 0 if L >= 16 else (1 if L <= 3 else (2 if L <= 7 else 3))
            groups.setdefault((sk, red, nblk, ns, rms_mode), []).append(slot)

        target_chunk_toks = 8192
        planned_chunks = []
        for (sk, red, nblk, ns, rms_mode), slots in groups.items():
            cur = []
            cur_toks = 0
            for sl in slots:
                L = prompt_lens[sl]
                if cur and cur_toks + L > target_chunk_toks:
                    planned_chunks.append((sk, red, ns, rms_mode, cur))
                    cur = [sl]
                    cur_toks = L
                else:
                    cur.append(sl)
                    cur_toks += L
            if cur:
                planned_chunks.append((sk, red, ns, rms_mode, cur))

        bulk_toks = array.array("i")
        bulk_cu_q = array.array("i")
        bulk_slots = array.array("i")
        bulk_kvb = array.array("i")
        max_M_act = B
        max_B_sub = 1
        chunk_descs = []

        for sk, red, ns, rms_mode, sub_slots in planned_chunks:
            B_sub = len(sub_slots)
            if B_sub > max_B_sub:
                max_B_sub = B_sub
            tok_off = len(bulk_toks)
            cu_off = len(bulk_cu_q)
            sl_off = len(bulk_slots)
            sub_lens = [prompt_lens[sl] for sl in sub_slots]
            M = sum(sub_lens)
            M_gemm = _pad_gemm_m(M)
            if M_gemm > max_M_act:
                max_M_act = M_gemm
            max_L = max(sub_lens)
            all_equal_L = (min(sub_lens) == max_L)

            seg0 = slot_to_seg[sub_slots[0]]
            contig_same_seg = (
                slot_to_seg[sub_slots[-1]] == seg0
                and (sub_slots[-1] - sub_slots[0] + 1 == B_sub)
                and (ns > 1 or all_equal_L)
            )
            seg_kv_cap = segments[seg0][2] if contig_same_seg else 0
            seg_start_tok = kv_bases[sub_slots[0]] if contig_same_seg else 0

            rel = 0
            bulk_cu_q.append(0)
            for sl in sub_slots:
                ids = batch_items[sl][1]
                bulk_toks.extend(ids)
                rel += len(ids)
                bulk_cu_q.append(rel)
                bulk_slots.append(sl)
                bulk_kvb.append(kv_bases[sl])

            chunk_descs.append((
                sk, red, ns, rms_mode, B_sub, M, M_gemm, max_L, all_equal_L,
                contig_same_seg, seg_kv_cap, seg_start_tok,
                tok_off, cu_off, sl_off,
            ))

        self._ensure_act_buffers(max_M_act)

        arr_base_pos = array.array("i", prompt_lens)
        arr_kv_bases = array.array("i", kv_bases)
        state_sizes = [
            ("seen_p", B * 4748 * 4),
            ("last_hid_p", B * 1536 * 2),
            ("cur_tok_p", B * 4),
            ("gen_out_p", B * max_gen * 4),
            ("base_pos_p", B * 4),
            ("seq_lens_p", B * 4),
            ("kv_bases_p", B * 4),
            ("last_src_p", max_B_sub * 4),
            ("bulk_toks_p", len(bulk_toks) * 4),
            ("bulk_cu_q_p", len(bulk_cu_q) * 4),
            ("bulk_slots_p", len(bulk_slots) * 4),
            ("bulk_kvb_p", len(bulk_kvb) * 4),
        ]
        soff = 0
        soffs = {}
        for name, nb in state_sizes:
            soff = _round_up(soff, 256)
            soffs[name] = soff
            soff += nb
        state_slab = rt.alloc(soff)

        try:
            seen_p = state_slab + soffs["seen_p"]
            last_hid_p = state_slab + soffs["last_hid_p"]
            cur_tok_p = state_slab + soffs["cur_tok_p"]
            gen_out_p = state_slab + soffs["gen_out_p"]
            base_pos_p = state_slab + soffs["base_pos_p"]
            seq_lens_p = state_slab + soffs["seq_lens_p"]
            kv_bases_p = state_slab + soffs["kv_bases_p"]
            last_src_p = state_slab + soffs["last_src_p"]
            bulk_toks_p = state_slab + soffs["bulk_toks_p"]
            bulk_cu_q_p = state_slab + soffs["bulk_cu_q_p"]
            bulk_slots_p = state_slab + soffs["bulk_slots_p"]
            bulk_kvb_p = state_slab + soffs["bulk_kvb_p"]

            rt.memset32(seen_p, 0, B * 4748)

            for dst_p, arr_obj in (
                (base_pos_p, arr_base_pos),
                (seq_lens_p, arr_base_pos),
                (kv_bases_p, arr_kv_bases),
                (bulk_toks_p, bulk_toks),
                (bulk_cu_q_p, bulk_cu_q),
                (bulk_slots_p, bulk_slots),
                (bulk_kvb_p, bulk_kvb),
            ):
                addr, cnt = arr_obj.buffer_info()
                if cnt > 0:
                    rt.h2d(dst_p, addr, cnt * 4)

            plane_bytes = self.kv_layer_plane_bytes
            kv_k_ptrs = [self.kv_pool_p + (l * 2) * plane_bytes for l in range(num_layers)]
            kv_v_ptrs = [self.kv_pool_p + (l * 2 + 1) * plane_bytes for l in range(num_layers)]

            hid_p, nrm_p, qkv_p = self.hid_p, self.nrm_p, self.qkv_p
            q_p, kt_p_buf, vt_p_buf = self.q_p, self.kt_p, self.vt_p
            aout_p, oout_p, gu_p, mlp_p, dn_p = self.aout_p, self.oout_p, self.gu_p, self.mlp_p, self.dn_p
            pos_p, kvc_p, qdst_p = self.pos_p, self.kvc_p, self.qdst_p

            # ---------------- PREFILL ----------------
            for (
                sk, red, ns, rms_mode, B_sub, M, M_gemm, max_L, all_equal_L,
                contig_same_seg, seg_kv_cap, seg_start_tok,
                tok_off, cu_off, sl_off,
            ) in chunk_descs:
                toks_g_p = bulk_toks_p + tok_off * 4
                cu_q_g_p = bulk_cu_q_p + cu_off * 4
                slots_g_p = bulk_slots_p + sl_off * 4
                kvb_g_p = bulk_kvb_p + sl_off * 4

                use_dense_attn = (ns > 1 or all_equal_L)
                need_pad_scatter = (use_dense_attn and not all_equal_L)

                rt.launch_build_prefill_indices(
                    toks_g_p, cu_q_g_p, slots_g_p, kvb_g_p,
                    max_L, 1 if need_pad_scatter else 0,
                    pos_p, kvc_p, qdst_p, last_src_p, seen_p, B_sub,
                )

                if use_dense_attn:
                    if all_equal_L:
                        q_dst_arg = 0
                        q_attn_p = q_p
                        o_attn_p = aout_p
                        kt_arg = 0 if contig_same_seg else kt_p_buf
                        vt_arg = 0 if contig_same_seg else vt_p_buf
                    else:
                        self._ensure_pad_buffers(B_sub * max_L)
                        q_dst_arg = qdst_p
                        q_attn_p = self.qpad_p
                        o_attn_p = self.opad_p
                        kt_arg = 0 if contig_same_seg else self.kpad_p
                        vt_arg = 0 if contig_same_seg else self.vpad_p
                    kv_stride_toks = seg_kv_cap if contig_same_seg else max_L
                    seg_byte_off = seg_start_tok * 512
                else:
                    q_dst_arg = 0
                    q_attn_p = q_p
                    o_attn_p = aout_p
                    kt_arg = kt_p_buf
                    vt_arg = vt_p_buf

                rt.launch_embed(embed_p, toks_g_p, hid_p, M)

                if rms_mode == 0:
                    rn_fn, gx_rn, bx_rn = rt.fn_add_rmsnorm_prefill_1536, (M + 7) // 8, 256
                elif rms_mode == 1:
                    rn_fn, gx_rn, bx_rn = rt.fn_add_rmsnorm_decode_1536, M, 256
                elif rms_mode == 2:
                    rn_fn, gx_rn, bx_rn = rt.fn_add_rmsnorm_bw128_1536, M, 128
                else:
                    rn_fn, gx_rn, bx_rn = rt.fn_add_rmsnorm_bw64_1536, M, 64

                prev_add_p = 0
                for l in range(num_layers):
                    n1_p, qkv_w_p, qkv_b_desc, o_w_p, n2_p, gu_w_p, dn_w_p = layers[l]

                    rt.launch_rmsnorm(rn_fn, gx_rn, bx_rn, hid_p, prev_add_p, n1_p, nrm_p, M, eps)
                    gemm.gemm(nrm_p, qkv_w_p, qkv_p, M_gemm, 2048, 1536, bias_desc=qkv_b_desc)
                    rt.launch_rope_prefill(
                        qkv_p, cos_p, sin_p, pos_p, q_dst_arg, kvc_p,
                        q_attn_p, kv_k_ptrs[l], kv_v_ptrs[l], kt_arg, vt_arg, M,
                    )

                    if use_dense_attn:
                        if contig_same_seg:
                            k_in = kv_k_ptrs[l] + seg_byte_off
                            v_in = kv_v_ptrs[l] + seg_byte_off
                        else:
                            k_in, v_in = kt_arg, vt_arg
                        fa.forward_prefill_dense(q_attn_p, k_in, v_in, o_attn_p, B_sub, max_L, kv_stride_toks, ns)
                        if need_pad_scatter:
                            rt.launch_unpad(o_attn_p, q_dst_arg, aout_p, M)
                    else:
                        fa.forward_prefill_varlen_ns1(q_attn_p, kt_arg, vt_arg, o_attn_p, cu_q_g_p, B_sub, M, max_L)

                    gemm.gemm(aout_p, o_w_p, oout_p, M_gemm, 1536, 1536)
                    rt.launch_rmsnorm(rn_fn, gx_rn, bx_rn, hid_p, oout_p, n2_p, nrm_p, M, eps)
                    gemm.gemm(nrm_p, gu_w_p, gu_p, M_gemm, 17920, 1536)
                    rt.launch_silu_mul(gu_p, mlp_p, M)
                    gemm.gemm(mlp_p, dn_w_p, dn_p, M_gemm, 1536, 8960, sk=sk, red=red)
                    prev_add_p = dn_p

                if rms_mode == 0:
                    rt.launch_gather_rmsnorm(hid_p, dn_p, final_norm_p, last_src_p, slots_g_p, last_hid_p, B_sub, eps)
                else:
                    rt.launch_rmsnorm(rn_fn, gx_rn, bx_rn, hid_p, dn_p, final_norm_p, nrm_p, M, eps)
                    rt.launch_scatter_rows(nrm_p, last_src_p, slots_g_p, last_hid_p, B_sub)

            # Sample step 0 tokens for all B sequences
            self._run_lm_head_and_sample(last_hid_p, seen_p, cur_tok_p, gen_out_p, B, 0, max_gen)

            # ---------------- DECODE ----------------
            dec_sk, dec_red = gemm.get_down_baseline_splitk(1)
            fn_rn_dec = rt.fn_add_rmsnorm_decode_1536
            B_act = B

            for step in range(1, max_gen):
                while B_act > 0 and max_news[B_act - 1] <= step:
                    B_act -= 1
                if B_act == 0:
                    break

                rt.launch_inc(seq_lens_p, B_act)

                attn_slices = []
                for seg_s, seg_e, seg_kv_cap, seg_tok_base in segments:
                    if seg_s >= B_act:
                        break
                    e_lim = seg_e if seg_e <= B_act else B_act
                    c_s = seg_s
                    ns_cur = fa.decode_num_splits(prompt_lens[seg_s] + step)
                    for idx in range(seg_s + 1, e_lim):
                        ns_i = fa.decode_num_splits(prompt_lens[idx] + step)
                        if ns_i != ns_cur:
                            tok_s = seg_tok_base + (c_s - seg_s) * seg_kv_cap
                            attn_slices.append((
                                c_s * 3072, tok_s * 512, c_s * 4,
                                idx - c_s, seg_kv_cap, prompt_lens[idx - 1] + step, ns_cur,
                            ))
                            c_s = idx
                            ns_cur = ns_i
                    tok_s = seg_tok_base + (c_s - seg_s) * seg_kv_cap
                    attn_slices.append((
                        c_s * 3072, tok_s * 512, c_s * 4,
                        e_lim - c_s, seg_kv_cap, prompt_lens[e_lim - 1] + step, ns_cur,
                    ))

                rt.launch_embed(embed_p, cur_tok_p, hid_p, B_act)
                prev_add_p = 0
                step_off = step - 1

                for l in range(num_layers):
                    n1_p, qkv_w_p, qkv_b_desc, o_w_p, n2_p, gu_w_p, dn_w_p = layers[l]

                    rt.launch_rmsnorm(fn_rn_dec, B_act, 256, hid_p, prev_add_p, n1_p, nrm_p, B_act, eps)
                    gemm.gemm(nrm_p, qkv_w_p, qkv_p, B_act, 2048, 1536, bias_desc=qkv_b_desc)
                    rt.launch_rope_decode(
                        qkv_p, cos_p, sin_p, base_pos_p, kv_bases_p, step_off,
                        q_p, kv_k_ptrs[l], kv_v_ptrs[l], B_act,
                    )

                    kl0 = kv_k_ptrs[l]
                    vl0 = kv_v_ptrs[l]
                    for q_off, k_off, sl_off, c_i, cap_i, maxk_i, ns_i in attn_slices:
                        fa.forward_decode_gqa_packed(
                            q_p + q_off, kl0 + k_off, vl0 + k_off, aout_p + q_off,
                            seq_lens_p + sl_off, c_i, cap_i, maxk_i, ns_i,
                        )

                    gemm.gemm(aout_p, o_w_p, oout_p, B_act, 1536, 1536)
                    rt.launch_rmsnorm(fn_rn_dec, B_act, 256, hid_p, oout_p, n2_p, nrm_p, B_act, eps)
                    gemm.gemm(nrm_p, gu_w_p, gu_p, B_act, 17920, 1536)
                    rt.launch_silu_mul(gu_p, mlp_p, B_act)
                    gemm.gemm(mlp_p, dn_w_p, dn_p, B_act, 1536, 8960, sk=dec_sk, red=dec_red)
                    prev_add_p = dn_p

                rt.launch_rmsnorm(fn_rn_dec, B_act, 256, hid_p, prev_add_p, final_norm_p, nrm_p, B_act, eps)
                self._run_lm_head_and_sample(nrm_p, seen_p, cur_tok_p, gen_out_p, B_act, step, max_gen)

            # Single small D2H transfer for all generated tokens in the super-batch
            out_arr = array.array("i", [0]) * (B * max_gen)
            out_addr, _ = out_arr.buffer_info()
            rt.d2h(out_addr, gen_out_p, B * max_gen * 4)
            rt.sync()
            for slot in range(B):
                orig_idx, _, mnt = batch_items[slot]
                base = slot * max_gen
                results[orig_idx] = out_arr[base : base + mnt].tolist()
        finally:
            rt.free(state_slab)

    def close(self):
        self.rt.free(self.kv_pool_p)
        self.rt.free(self.pad_slab)
        self.rt.free(self.act_slab)
        self.rt.free(self.logits_p)
        self.rt.free(self.cos_p)
        self.rt.free(self.sin_p)
        self.rt.free(self.w["slab_p"])
        self.fa.close()
        self.gemm.close()


def _estimate_super_batch_kv_toks(items):
    seg_cnt = {}
    seg_max = {}
    for _, ids, mnt in items:
        L = len(ids)
        k = (mnt, (L + 127) // 128)
        seg_cnt[k] = seg_cnt.get(k, 0) + 1
        kv = L + mnt
        if kv > seg_max.get(k, 0):
            seg_max[k] = kv
    return sum(seg_cnt[k] * seg_max[k] for k in seg_cnt)


def _make_super_batches(items, max_kv_bytes=69 * 1024 * 1024 * 1024, max_batch_size=5200):
    if not items:
        return []
    bytes_per_tok = 28 * 2 * 2 * 128 * 2  # 28,672 bytes
    max_toks = max_kv_bytes // bytes_per_tok
    if len(items) <= max_batch_size and _estimate_super_batch_kv_toks(items) <= max_toks:
        return [items]

    ordered = sorted(items, key=lambda x: (len(x[1]) + x[2], len(x[1])))
    batches = []
    cur = []
    cur_seg_cnt = {}
    cur_seg_max = {}
    cur_tot_toks = 0
    for it in ordered:
        L = len(it[1])
        mnt = it[2]
        k = (mnt, (L + 127) // 128)
        old_c = cur_seg_cnt.get(k, 0)
        old_m = cur_seg_max.get(k, 0)
        new_m = (L + mnt) if (L + mnt) > old_m else old_m
        delta = (old_c + 1) * new_m - old_c * old_m
        if cur and (len(cur) + 1 > max_batch_size or cur_tot_toks + delta > max_toks):
            batches.append(cur)
            cur = [it]
            cur_seg_cnt = {k: 1}
            cur_seg_max = {k: L + mnt}
            cur_tot_toks = L + mnt
        else:
            cur.append(it)
            cur_seg_cnt[k] = old_c + 1
            cur_seg_max[k] = new_m
            cur_tot_toks += delta
    if cur:
        batches.append(cur)
    return batches


def _write_all(fd, mv):
    off = 0
    tot = len(mv)
    while off < tot:
        off += os.write(fd, mv[off:])


def _read_exact(fd, nbytes):
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = os.read(fd, nbytes - got)
        if not chunk:
            raise EOFError("Tokenizer worker closed pipe unexpectedly")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return buf


def _recv_tok_batch(fd, idxs, max_news):
    status, n_seq, n_tok = struct.unpack("<III", _read_exact(fd, 12))
    if status != 0:
        msg = _read_exact(fd, n_tok).decode("utf-8", errors="replace")
        raise RuntimeError(f"Tokenizer worker failed: {msg}")
    lens = array.array("i")
    lens.frombytes(_read_exact(fd, n_seq * 4))
    flat = array.array("i")
    flat.frombytes(_read_exact(fd, n_tok * 4))
    items = []
    pos = 0
    for idx, L in zip(idxs, lens):
        items.append((idx, flat[pos : pos + L], max_news[idx]))
        pos += L
    return items


def generate_all(requests, model_path, device):
    n = len(requests)
    if n == 0:
        return []

    tok_file = str(Path(model_path) / "tokenizer.json")
    max_news = [int(r["max_new_tokens"]) for r in requests]
    prompts = [r["prompt"] for r in requests]

    two_stage = (n >= 1000)
    if two_stage:
        order_by_chars = sorted(range(n), key=lambda i: len(prompts[i]))
        split = n // 2
        first_idxs = order_by_chars[:split]
        rest_idxs = order_by_chars[split:]
    else:
        first_idxs = list(range(n))
        rest_idxs = []

    # Fork a clean single-threaded tokenizer helper BEFORE cuInit/dlopen/threads:
    # Separate virtual address space -> ZERO GIL, mmap_lock, malloc, or _dl_load_lock contention!
    r_fd, w_fd = os.pipe()
    go_r, go_w = os.pipe() if two_stage else (-1, -1)
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        if go_w >= 0:
            os.close(go_w)
        try:
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
            os.environ["RAYON_NUM_THREADS"] = "4"
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(tok_file)

            def _send(idxs):
                texts = [prompts[i] for i in idxs]
                encs = tok.encode_batch_fast(texts, add_special_tokens=True)
                lens = array.array("i")
                flat = array.array("i")
                for e in encs:
                    ids = e.ids
                    lens.append(len(ids))
                    flat.extend(ids)
                hdr = struct.pack("<III", 0, len(lens), len(flat))
                _write_all(w_fd, memoryview(hdr))
                _write_all(w_fd, memoryview(lens).cast("B"))
                _write_all(w_fd, memoryview(flat).cast("B"))

            _send(first_idxs)
            if two_stage:
                # Wait until parent finishes startup so child uses 0% CPU during CUDA+dlopen+weights!
                if os.read(go_r, 1):
                    _send(rest_idxs)
        except Exception as ex:
            msg = str(ex).encode("utf-8", errors="replace")
            try:
                _write_all(w_fd, memoryview(struct.pack("<III", 1, 0, len(msg))))
                _write_all(w_fd, memoryview(msg))
            except Exception:
                pass
            os._exit(1)
        finally:
            if go_r >= 0:
                os.close(go_r)
            os.close(w_fd)
        os._exit(0)

    # Parent process: zero-contention sequential CUDA init -> dlopen -> weight load
    os.close(w_fd)
    if go_r >= 0:
        os.close(go_r)

    engine = None
    try:
        engine = _Qwen2Engine(model_path, device)
        results = [None] * n

        first_items = _recv_tok_batch(r_fd, first_idxs, max_news)
        if two_stage:
            # Wake child to tokenize rest_idxs completely hidden behind SB0's GPU run!
            os.write(go_w, b"1")
            os.close(go_w)
            go_w = -1

        for sb in _make_super_batches(first_items):
            engine.run_super_batch(sb, results)

        if two_stage:
            rest_items = _recv_tok_batch(r_fd, rest_idxs, max_news)
            for sb in _make_super_batches(rest_items):
                engine.run_super_batch(sb, results)

        return results
    finally:
        if go_w >= 0:
            try:
                os.close(go_w)
            except OSError:
                pass
        try:
            os.close(r_fd)
        except OSError:
            pass
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        if engine is not None:
            engine.close()
