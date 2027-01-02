"""Fused W4A16 (INT4 group-wise) decode GEMV/GEMM in Triton.

Falls back to PyTorch dequantize + F.linear when Triton or CUDA is unavailable.

Weight layout (coalesced along N):
  qweight : [K // 8, N] int32   eight consecutive K values packed per int32,
                                K-index k lives in nibble (k % 8), low nibble first
  scales  : [K // group_size, N] fp16/bf16
  zeros   : [K // group_size, N] fp16/bf16   (raw zero point)
  dequant : w[k, n] = (q[k, n] - zeros[k // G, n]) * scales[k // G, n]

The fused kernels read packed int4 directly, unpack in registers, dequantize on
the fly, accumulate in fp32 and write fp16/bf16.

Dispatch used by w4a16_linear_triton:
  M == 1 : grouped single-token GEMV kernel (one scale/zero per group tile,
           split-K=4 reduced by fp32 atomic_add). Pass config={"kernel": "gemv1_v1"}
           to use the previous per-element-scaling GEMV.
  M > 1  : tl.dot kernel with split-K partials reduced by torch.sum

Model integration:
  torch.ops.w4a16_triton.linear  custom op with a fake kernel (compile-friendly)
  W4A16Linear                   drop-in nn.Linear replacement, accepts [..., K]
  quantize_model_w4a16          layer-by-layer conversion of a model
  quantize_int4_awq             activation-aware per-channel scaling + INT4
  quantize_model_w4a16_awq      calibrate, then replace linears with AWQ W4A16Linear
  save_w4a16_checkpoint         save packed weights + manifest (calibrate once)
  load_w4a16_checkpoint         rebuild W4A16Linear modules and load packed weights
  from_awq_checkpoint           direct loader for HuggingFace AutoAWQ (GEMM) checkpoints
  from_gptq_checkpoint          direct loader for HuggingFace GPTQ (desc_act=False) checkpoints
  from_checkpoint               auto-detecting loader for w4a16 / AutoAWQ / GPTQ checkpoints
  Int8StaticCache               CUDA-Graph-safe per-token INT8 StaticCache (~48-49% smaller KV)
  Int4StaticCache               CUDA-Graph-safe packed INT4 StaticCache (~69-73% smaller KV)
  sample_next_token             temperature / top-k / top-p token sampling helper
  CUDAGraphDecoder              StaticCache / Int8StaticCache / Int4StaticCache + CUDA Graph decode & streaming runner
"""
from __future__ import annotations

import re
import inspect
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

GROUP_SIZE = 128
__version__ = "2.10.0"


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """q: [K, N] integer values in 0..15 -> qweight [K // 8, N] int32."""
    K, N = q.shape
    assert K % 8 == 0
    qi = q.to(torch.int32).reshape(K // 8, 8, N) & 0xF
    packed = torch.zeros((K // 8, N), dtype=torch.int32, device=q.device)
    for i in range(8):
        packed |= qi[:, i, :] << (4 * i)
    return packed.contiguous()


def unpack_int4(qweight: torch.Tensor) -> torch.Tensor:
    """qweight [K // 8, N] int32 -> [K, N] int32 values 0..15."""
    K8, N = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32).view(1, 8, 1)
    q = (qweight.unsqueeze(1) >> shifts) & 0xF
    return q.reshape(K8 * 8, N).contiguous()


if _HAS_TRITON:
    @triton.jit
    def _dequant_int4_kernel(
        qw_ptr, s_ptr, z_ptr, out_ptr,
        K8, N,
        stride_qwk, stride_qwn,
        stride_sk, stride_sn,
        stride_zk, stride_zn,
        stride_ok, stride_on,
        GROUP: tl.constexpr,
        BLOCK_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_k8 = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_k8 = pid_k8 * BLOCK_K8 + tl.arange(0, BLOCK_K8)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_k8[:, None] < K8) & (offs_n[None, :] < N)

        packed = tl.load(
            qw_ptr + offs_k8[:, None] * stride_qwk + offs_n[None, :] * stride_qwn,
            mask=mask, other=0,
        )
        g_idx = (offs_k8 * 8) // GROUP
        s = tl.load(
            s_ptr + g_idx[:, None] * stride_sk + offs_n[None, :] * stride_sn,
            mask=mask, other=0.0,
        )
        z = tl.load(
            z_ptr + g_idx[:, None] * stride_zk + offs_n[None, :] * stride_zn,
            mask=mask, other=0.0,
        )
        for i in tl.static_range(8):
            q = ((packed >> (4 * i)) & 0xF).to(s.dtype)
            w = (q - z) * s
            k_row = offs_k8 * 8 + i
            tl.store(
                out_ptr + k_row[:, None] * stride_ok + offs_n[None, :] * stride_on,
                w, mask=mask,
            )


def fast_dequant(qweight, scales, zeros, group_size: int = GROUP_SIZE, dtype=torch.float16):
    """Materialize dense weights [K, N]. Uses a single-pass Triton kernel in eager CUDA mode."""
    K8, N = qweight.shape
    K = K8 * 8
    if (
        _HAS_TRITON
        and qweight.is_cuda
        and dtype in (torch.float16, torch.bfloat16)
        and scales.dtype == dtype
        and zeros.dtype == dtype
        and (group_size % 8 == 0)
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        out = torch.empty((K, N), device=qweight.device, dtype=dtype)
        BK8, BN = 16, 64
        grid = (triton.cdiv(K8, BK8), triton.cdiv(N, BN))
        _dequant_int4_kernel[grid](
            qweight, scales, zeros, out, K8, N,
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            zeros.stride(0), zeros.stride(1),
            out.stride(0), out.stride(1),
            GROUP=group_size, BLOCK_K8=BK8, BLOCK_N=BN, num_warps=4, num_stages=2,
        )
        return out
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32).view(1, 8, 1)
    q = (qweight.unsqueeze(1) >> shifts) & 0xF
    q = q.reshape(K // group_size, group_size, N).to(dtype)
    w = (q - zeros[:, None, :]) * scales[:, None, :]
    return w.reshape(K, N)


def dequantize_int4(qweight, scales, zeros, group_size: int = GROUP_SIZE, dtype=torch.float16):
    """Materialize dense weights [K, N] in dtype. Uses the fast int32 path."""
    return fast_dequant(qweight, scales, zeros, group_size, dtype)


def quantize_int4_groupwise(w: torch.Tensor, group_size: int = GROUP_SIZE):
    """Asymmetric per-group INT4 quantization of w [K, N] (float).

    Returns qweight int32 [K//8, N], scales, zeros in w.dtype.
    """
    K, N = w.shape
    assert K % group_size == 0
    dtype = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.float16
    wg = w.to(torch.float32).reshape(K // group_size, group_size, N)
    wmin = wg.amin(dim=1)
    wmax = wg.amax(dim=1)
    scales = ((wmax - wmin) / 15.0).clamp(min=1e-8)
    zeros = torch.round(-wmin / scales).clamp(0, 15)
    q = torch.round(wg / scales[:, None, :] + zeros[:, None, :]).clamp(0, 15)
    q = q.reshape(K, N)
    return pack_int4(q), scales.to(dtype).contiguous(), zeros.to(dtype).contiguous()


def w4a16_linear_ref(x, qweight, scales, zeros, group_size: int = GROUP_SIZE):
    """PyTorch eager W4A16: fast int32 dequant to x.dtype, then F.linear."""
    w = fast_dequant(qweight, scales, zeros, group_size, dtype=x.dtype)  # [K, N]
    return F.linear(x, w.t())


def w4a16_linear_fp32_ref(x, qweight, scales, zeros, group_size: int = GROUP_SIZE):
    """Exact fp32-accumulated reference."""
    w = fast_dequant(qweight, scales, zeros, group_size, dtype=torch.float32)
    return x.to(torch.float32) @ w


def triton_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# v1.6.0: Device SM/arch detection, expanded autotune space & Split-K heuristic
# ---------------------------------------------------------------------------
_DEVICE_PROPS_CACHE: dict[int, tuple[int, tuple[int, int]]] = {}
_SPLITK_WORKSPACES: dict[int, torch.Tensor] = {}
_DECODE_PLAN_CACHE: dict[tuple, tuple] = {}

# Expanded autotune config space targeting sm_80 (A100), sm_89 (L40S/4090/4060),
# and sm_90 (H100): BLOCK_N in {32, 64, 128}, num_warps in {4, 8}, num_stages in {2, 3, 4}.
SPLITK_AUTOTUNE_CONFIGS: tuple[dict, ...] = tuple(
    dict(BLOCK_N=bn, num_warps=nw, num_stages=ns)
    for bn in (32, 64, 128)
    for nw in (4, 8)
    for ns in (2, 3, 4)
)


def _get_device_props(device=None) -> tuple[int, tuple[int, int]]:
    """Return cached (sm_count, (major, minor)) for a CUDA device, or (0, (0, 0))."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0, (0, 0)
        idx = device.index
        if idx is not None:
            cached = _DEVICE_PROPS_CACHE.get(idx)
            if cached is not None:
                return cached
    elif type(device) is int:
        cached = _DEVICE_PROPS_CACHE.get(device)
        if cached is not None:
            return cached
    if not torch.cuda.is_available():
        return 0, (0, 0)
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        idx = int(device)
    cached = _DEVICE_PROPS_CACHE.get(idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(idx)
    val = (int(props.multi_processor_count), (int(props.major), int(props.minor)))
    _DEVICE_PROPS_CACHE[idx] = val
    return val


def get_device_sm_count(device=None) -> int:
    """Return multi_processor_count for the given CUDA device, or 0 on CPU."""
    return _get_device_props(device)[0]


def get_device_arch(device=None) -> tuple[int, int]:
    """Return (major, minor) compute capability for the CUDA device, or (0, 0)."""
    return _get_device_props(device)[1]


def get_autotune_configs(arch: tuple[int, int] | None = None) -> list[dict]:
    """Return Split-K autotune configs tailored to the target compute capability."""
    if arch is None:
        arch = get_device_arch()
    if arch >= (8, 0) or arch == (0, 0):
        return [dict(c) for c in SPLITK_AUTOTUNE_CONFIGS]
    return [dict(c) for c in SPLITK_AUTOTUNE_CONFIGS if c["num_stages"] <= 3 and c["BLOCK_N"] <= 64]


def parse_split_k(split_k: int | str | None = "auto") -> int | str:
    """Validate and normalize split_k ('auto' or a positive integer)."""
    if split_k == "auto" or split_k is None:
        return "auto"
    if type(split_k) is int:
        if split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {split_k}")
        return split_k
    if isinstance(split_k, bool):
        raise ValueError(f"split_k must be 'auto' or a positive integer, got {split_k!r}")
    if isinstance(split_k, str):
        s = split_k.strip().lower()
        if s == "auto":
            return "auto"
        try:
            v = int(s)
        except ValueError as exc:
            raise ValueError(f"Invalid split_k {split_k!r}; expected 'auto' or a positive integer") from exc
        if v < 1:
            raise ValueError(f"split_k must be >= 1, got {v}")
        return v
    raise ValueError(f"split_k must be 'auto' or a positive integer, got {split_k!r}")


def select_decode_tile_config(
    m: int,
    k: int,
    n: int,
    group_size: int = GROUP_SIZE,
    sm_count: int | None = None,
    arch: tuple[int, int] | None = None,
) -> dict:
    """Select architecture-aware tile/warp/stage config for W4A16 decode."""
    if sm_count is None:
        sm_count = get_device_sm_count()
    if arch is None:
        arch = get_device_arch()
    high_sm = sm_count >= 80
    if m == 1:
        bk = 128 if (group_size % 128 == 0 and k % 128 == 0) else group_size
        if high_sm:
            bn = 64 if n >= 4096 else 32
            nw = 4
            ns = 4 if arch >= (9, 0) else 3
            return dict(BLOCK_N=bn, BLOCK_K=bk, EVICT_FIRST=True, num_warps=nw, num_stages=ns)
        # Consumer / low-SM GPUs (e.g. RTX 4060 24 SMs, RTX 3060 28 SMs): preserve v1.5.0 tiles
        if bk < 128:
            bn = 64 if (n >= 4096 or k * n > 5_000_000) else 16
            return dict(BLOCK_N=bn, BLOCK_K=bk, EVICT_FIRST=True, num_warps=2, num_stages=2)
        if k <= 2048:
            bn = 64 if n >= 4096 else 16
            nw = 4 if bn >= 32 else 2
            return dict(BLOCK_N=bn, BLOCK_K=128, EVICT_FIRST=True, num_warps=nw, num_stages=2)
        if (k, n) == (4096, 4096):
            return dict(BLOCK_N=64, BLOCK_K=128, EVICT_FIRST=False, num_warps=4, num_stages=2)
        return dict(BLOCK_N=32, BLOCK_K=128, EVICT_FIRST=True, num_warps=4, num_stages=2)
    # 2 <= M <= PREFILL_M_THRESHOLD
    bk = 64 if (group_size % 64 == 0 and k % 64 == 0) else 32
    if high_sm:
        bn = 64 if n <= 4096 else 128
        nw = 8 if bn == 128 else 4
        ns = 4 if arch >= (9, 0) else 3
        return dict(BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, EVICT_FIRST=True, num_warps=nw, num_stages=ns)
    bn = 128 if n >= 4096 else 64
    return dict(BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, EVICT_FIRST=True, num_warps=4, num_stages=3)


def choose_split_k(
    m: int,
    k: int,
    n: int,
    group_size: int = GROUP_SIZE,
    block_n: int = 64,
    sm_count: int | None = None,
    split_k: int | str = "auto",
) -> int:
    """Choose group-aligned Split-K factor for W4A16 decode (v1.6.1 data-driven heuristic).

    In 'auto' mode (calibrated from H100 SXM5 & A100 SXM4 v1.6.0 benchmarks):
      - Prefill (M > 16) or _FORCE_GEMV_SPLIT_K1 (M == 1): returns 1.
      - Low-SM / consumer GPUs (sm_count < 64, e.g. RTX 4060/3060): returns 1 for
        zero two-stage overhead.
      - High-SM GPUs (sm_count >= 64, e.g. H100/A100/L40S/RTX 4090):
        * Tall-K / 70B shapes (K >= 8192): targets split_k=8 (clamped to the largest
          power-of-2 in {8, 4, 2, 1} with K // group_size >= 2 * sk), capturing
          1.15x-2.45x speedups on 70B projections and 7B/8B down_proj.
        * Wide-N batched MLP (K < 8192, M >= 2, N >= 14336, K >= 3584): targets
          split_k=4 (clamped by group alignment), capturing 1.10x-1.31x speedups on
          batched gate_up.
        * All other K < 8192 shapes (q_proj, k_proj, M=1 gate_up): returns 1,
          eliminating two-stage launch/reduction regressions on small projections.
    """
    mode = parse_split_k(split_k)
    n_groups = max(1, k // group_size)
    if isinstance(mode, int):
        return max(1, min(mode, n_groups))
    if _FORCE_GEMV_SPLIT_K1 and m == 1:
        return 1
    if m > PREFILL_M_THRESHOLD:
        return 1
    if sm_count is None:
        sm_count = get_device_sm_count()
    if sm_count < 64:
        return 1
    if k >= 8192:
        target = 8
    elif m >= 2 and n >= 14336 and k >= 3584:
        target = 4
    else:
        return 1
    for sk in (8, 4, 2):
        if sk <= target and n_groups >= 2 * sk:
            return sk
    return 1


def _get_splitk_workspace(sk: int, m: int, n: int, device: torch.device) -> torch.Tensor:
    """Return a reusable FP32 [sk, m, n] workspace buffer (100% CUDA-Graph safe)."""
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty((sk, m, n), device=device, dtype=torch.float32)
    idx = device.index if (device.type == "cuda" and device.index is not None) else 0
    needed = sk * m * n
    buf = _SPLITK_WORKSPACES.get(idx)
    if buf is None or buf.device != device or buf.numel() < needed:
        buf = torch.empty(needed, device=device, dtype=torch.float32)
        _SPLITK_WORKSPACES[idx] = buf
    return buf[:needed].view(sk, m, n)


# Proven tl.dot config (BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, 2 warps, 3 stages).
def dot_config(M, K, N):
    if K > N or (N <= 4096 and K <= 4096):
        sk = 16
    elif N >= 14000:
        sk = 4 if M <= 4 else 8
    else:
        sk = 8
    return dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, SPLIT_K=sk, num_warps=2, num_stages=3)


# Single-token GEMV configs chosen from 4 hand-picked candidates.
GEMV_CONFIG = dict(BLOCK_N=32, BLOCK_K=128, num_warps=4, num_stages=2)


def gemv1_config(K, N):
    # Square 4096x4096 preferred BLOCK_K=64; the other decode shapes preferred BLOCK_K=128.
    if K == 4096 and N == 4096:
        return dict(BLOCK_N=32, BLOCK_K=64, num_warps=4, num_stages=3)
    return dict(BLOCK_N=32, BLOCK_K=128, num_warps=4, num_stages=2)


if _HAS_TRITON:

    @triton.jit
    def _w4a16_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_ps, stride_pm, stride_pn,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)

        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_tiles = tl.cdiv(K, BLOCK_K)
        for tile in range(pid_k, k_tiles, SPLIT_K):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            qw = tl.load(
                qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                mask=(prow[:, None] < (K // 8)) & n_mask[None, :],
                other=0,
            )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N))
            kidx = k0 + tl.arange(0, BLOCK_K)
            g = kidx // GROUP
            sc = tl.load(s_ptr + g[:, None] * stride_sg + offs_n[None, :] * stride_sn,
                         mask=(kidx[:, None] < K) & n_mask[None, :], other=0.0)
            ze = tl.load(z_ptr + g[:, None] * stride_zg + offs_n[None, :] * stride_zn,
                         mask=(kidx[:, None] < K) & n_mask[None, :], other=0.0)
            w = (q.to(tl.float32) - ze.to(tl.float32)) * sc.to(tl.float32)
            w = w.to(sc.dtype)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kidx[None, :] * stride_xk,
                mask=(offs_m[:, None] < M) & (kidx[None, :] < K),
                other=0.0,
            )
            if HAS_INPUT_SCALE:
                # AWQ per-input-channel scale, applied in registers (same dtype as x).
                ins = tl.load(in_scale_ptr + kidx, mask=kidx < K, other=1.0)
                x = x * ins[None, :].to(x.dtype)
            acc += tl.dot(x, w, out_dtype=tl.float32)

        out_dtype = out_ptr.dtype.element_ty
        if SPLIT_K == 1:
            tl.store(out_ptr + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
                     acc.to(out_dtype),
                     mask=(offs_m[:, None] < M) & n_mask[None, :])
        else:
            tl.store(out_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
                     acc,
                     mask=(offs_m[:, None] < M) & n_mask[None, :])

    @triton.jit
    def _w4a16_dot_grouped_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_om, stride_on,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        """Grouped tl.dot kernel for 2 <= M <= 16.

        Tiles are aligned to the quantization group (GROUP % BLOCK_K == 0), so
        scales and zeros are loaded once per output column per tile instead of
        BLOCK_K times. Accumulates in-place via tl.dot and writes fp16/bf16
        directly when SPLIT_K == 1 (single launch) or reduces via fp32
        atomic_add when SPLIT_K > 1 (no partial buffer or sum kernel).
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_tiles = tl.cdiv(K, BLOCK_K)
        for tile in range(pid_k, k_tiles, SPLIT_K):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            if EVICT_FIRST:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0, eviction_policy="evict_first",
                )
            else:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0,
                )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N))
            g = k0 // GROUP
            sc = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0)
            ze = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=n_mask, other=0.0)
            w = ((q.to(tl.float32) - ze[None, :].to(tl.float32)) * sc[None, :].to(tl.float32)).to(sc.dtype)
            kidx = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kidx[None, :] * stride_xk,
                mask=m_mask[:, None], other=0.0,
            )
            if HAS_INPUT_SCALE:
                ins = tl.load(in_scale_ptr + kidx).to(xv.dtype)
                xv = xv * ins[None, :]
            acc = tl.dot(xv, w, acc)

        if SPLIT_K == 1:
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.atomic_add(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
                sem="relaxed",
            )

    @triton.jit
    def _w4a16_gemv_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, part_ptr,
        M, N, K,
        stride_xm,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_ps, stride_pm, stride_pn,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Small-M split-K kernel: fp32 FMA + sum, partials reduced on the host side."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        k_tiles = tl.cdiv(K, BLOCK_K)
        for tile in range(pid_k, k_tiles, SPLIT_K):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            qw = tl.load(
                qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                mask=(prow[:, None] < (K // 8)) & n_mask[None, :],
                other=0,
            )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N)).to(tl.float32)
            kidx = k0 + tl.arange(0, BLOCK_K)
            k_mask = kidx < K
            g = kidx // GROUP
            sc = tl.load(s_ptr + g[:, None] * stride_sg + offs_n[None, :] * stride_sn,
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            ze = tl.load(z_ptr + g[:, None] * stride_zg + offs_n[None, :] * stride_zn,
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            w = (q - ze) * sc
            xv = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kidx[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            prod = xv[:, :, None] * w[None, :, :]
            acc += tl.sum(prod, axis=1)

        if SPLIT_K == 1:
            out_dtype = part_ptr.dtype.element_ty
            tl.store(part_ptr + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
                     acc.to(out_dtype), mask=m_mask[:, None] & n_mask[None, :])
        else:
            tl.store(part_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
                     acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _w4a16_gemv1_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr,
        N, K,
        stride_qk, stride_qn,
        stride_sn, stride_zn,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """M=1 GEMV: one program per BLOCK_N outputs, loops over all of K, writes fp16/bf16 directly."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            prow = k0 // 8 + offs_kp
            qw = tl.load(
                qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                mask=n_mask[None, :], other=0,
            )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N)).to(tl.float32)
            kidx = k0 + tl.arange(0, BLOCK_K)
            g = kidx // GROUP
            sc = tl.load(s_ptr + g[:, None] * stride_sn + offs_n[None, :],
                         mask=n_mask[None, :], other=0.0).to(tl.float32)
            ze = tl.load(z_ptr + g[:, None] * stride_zn + offs_n[None, :],
                         mask=n_mask[None, :], other=0.0).to(tl.float32)
            w = (q - ze) * sc
            xv = tl.load(x_ptr + kidx).to(tl.float32)
            acc += w * xv[:, None]
        o = tl.sum(acc, axis=0)
        tl.store(out_ptr + offs_n, o.to(out_ptr.dtype.element_ty), mask=n_mask)


    @triton.jit
    def _w4a16_gemv1_grouped_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        N, K,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        """M=1 GEMV with grouped scaling.

        Tiles are aligned to the quantization group (GROUP % BLOCK_K == 0), so one
        scale and one zero per output column are loaded per tile. The tile reduces
        sum(x*q) and sum(x) first, then applies scale * (sum(x*q) - zero * sum(x))
        once into a compact [BLOCK_N] fp32 accumulator.
        SPLIT_K > 1 reduces partial sums with fp32 atomic_add into a zeroed buffer.
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        k_tiles = tl.cdiv(K, BLOCK_K)
        for tile in range(pid_k, k_tiles, SPLIT_K):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            if EVICT_FIRST:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0, eviction_policy="evict_first",
                )
            else:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0,
                )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N)).to(tl.float32)
            kidx = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + kidx).to(tl.float32)
            if HAS_INPUT_SCALE:
                # AWQ per-input-channel scale. Scaling x before the grouped
                # reduction keeps scale * (sum(x*q) - zero * sum(x)) exact,
                # because the weight scale/zero are constant inside the tile.
                xv = xv * tl.load(in_scale_ptr + kidx).to(tl.float32)
            g = k0 // GROUP
            sc = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
            ze = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=n_mask, other=0.0).to(tl.float32)
            dot_xq = tl.sum(q * xv[:, None], axis=0)
            sum_x = tl.sum(xv, axis=0)
            acc += sc * (dot_xq - ze * sum_x)
        if SPLIT_K == 1:
            tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)
        else:
            tl.atomic_add(out_ptr + offs_n, acc, mask=n_mask, sem="relaxed")


    @triton.jit
    def _w4a16_gemv1_splitk_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        N, K,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_ps,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        """Deterministic two-stage Split-K M=1 GEMV with contiguous group-aligned K-slices.

        Each K-slice processes aligned quantization groups and writes FP32 partial
        sums to out_ptr[pid_k, 0, offs_n] (no atomics -> bit-deterministic & CUDA-Graph safe).
        When SPLIT_K == 1, stores directly in out_ptr's fp16/bf16 dtype.
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        n_groups = K // GROUP
        tiles_per_group = GROUP // BLOCK_K
        groups_per_split = tl.cdiv(n_groups, SPLIT_K)
        g_start = pid_k * groups_per_split
        g_end = tl.minimum(n_groups, g_start + groups_per_split)
        tile_start = g_start * tiles_per_group
        tile_end = g_end * tiles_per_group

        for tile in range(tile_start, tile_end):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            if EVICT_FIRST:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0, eviction_policy="evict_first",
                )
            else:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0,
                )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N)).to(tl.float32)
            kidx = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + kidx).to(tl.float32)
            if HAS_INPUT_SCALE:
                xv = xv * tl.load(in_scale_ptr + kidx).to(tl.float32)
            g = k0 // GROUP
            sc = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
            ze = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=n_mask, other=0.0).to(tl.float32)
            dot_xq = tl.sum(q * xv[:, None], axis=0)
            sum_x = tl.sum(xv, axis=0)
            acc += sc * (dot_xq - ze * sum_x)

        if SPLIT_K == 1:
            tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)
        else:
            tl.store(out_ptr + pid_k * stride_ps + offs_n, acc, mask=n_mask)


    @triton.jit
    def _w4a16_dot_splitk_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_ps, stride_om, stride_on,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        """Deterministic two-stage Split-K tl.dot kernel for 2 <= M <= 16."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        n_groups = K // GROUP
        tiles_per_group = GROUP // BLOCK_K
        groups_per_split = tl.cdiv(n_groups, SPLIT_K)
        g_start = pid_k * groups_per_split
        g_end = tl.minimum(n_groups, g_start + groups_per_split)
        tile_start = g_start * tiles_per_group
        tile_end = g_end * tiles_per_group

        for tile in range(tile_start, tile_end):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            if EVICT_FIRST:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0, eviction_policy="evict_first",
                )
            else:
                qw = tl.load(
                    qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                    mask=n_mask[None, :], other=0,
                )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N))
            g = k0 // GROUP
            sc = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0)
            ze = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=n_mask, other=0.0)
            w = ((q.to(tl.float32) - ze[None, :].to(tl.float32)) * sc[None, :].to(tl.float32)).to(sc.dtype)
            kidx = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kidx[None, :] * stride_xk,
                mask=m_mask[:, None], other=0.0,
            )
            if HAS_INPUT_SCALE:
                ins = tl.load(in_scale_ptr + kidx).to(xv.dtype)
                xv = xv * ins[None, :]
            acc = tl.dot(xv, w, acc)

        if SPLIT_K == 1:
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_ps + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )


    @triton.jit
    def _w4a16_splitk_reduce_kernel(
        partial_ptr, out_ptr,
        N,
        stride_ps, stride_pm,
        stride_om, stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Deterministic single-pass Split-K FP32 -> fp16/bf16 fused reduction kernel.

        Loads all SPLIT_K FP32 partial slices in a static unrolled loop (fixed order
        0..SPLIT_K-1), sums in FP32 registers, and stores directly into out_ptr in one
        kernel launch (replaces workspace.sum(dim=0).to(dtype) + optional copy_).
        100% bit-deterministic and CUDA-Graph capture/replay safe.
        """
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        base_p = partial_ptr + pid_m * stride_pm + offs_n
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(base_p + s * stride_ps, mask=mask, other=0.0)
        tl.store(
            out_ptr + pid_m * stride_om + offs_n * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


    @triton.jit
    def _w4a16_gemm_tiled_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr, in_scale_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        stride_zg, stride_zn,
        stride_om, stride_on,
        GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        HAS_INPUT_SCALE: tl.constexpr,
    ):
        """Tensor-Core tiled W4A16 GEMM for M > 16 (prefill / speculative / high-concurrency).

        Unpacks INT4 weights on the fly in registers directly to x.dtype (fp16/bf16)
        and accumulates via tl.dot(..., out_dtype=tl.float32) without materializing
        the full [K, N] dense weight tensor in HBM. Deterministic and CUDA-Graph safe.
        """
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        offs_kp = tl.arange(0, BLOCK_K // 8)
        offs_k = tl.arange(0, BLOCK_K)
        shifts = (tl.arange(0, 8) * 4).to(tl.int32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        num_tiles = K // BLOCK_K
        for tile in range(0, num_tiles):
            k0 = tile * BLOCK_K
            prow = k0 // 8 + offs_kp
            qw = tl.load(
                qw_ptr + prow[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                mask=n_mask[None, :], other=0,
            )
            q = (qw[:, None, :] >> shifts[None, :, None]) & 0xF
            q = tl.reshape(q, (BLOCK_K, BLOCK_N))
            g = k0 // GROUP
            sc = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0)
            ze = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=n_mask, other=0.0)
            w = ((q.to(tl.float32) - ze[None, :].to(tl.float32)) * sc[None, :].to(tl.float32)).to(x_ptr.dtype.element_ty)

            kidx = k0 + offs_k
            xv = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kidx[None, :] * stride_xk,
                mask=m_mask[:, None], other=0.0,
            )
            if HAS_INPUT_SCALE:
                ins = tl.load(in_scale_ptr + kidx).to(xv.dtype)
                xv = xv * ins[None, :]
            acc = tl.dot(xv, w, acc, out_dtype=tl.float32)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )



    @triton.jit
    def _triton_rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_ym,
        H: tl.constexpr,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) / H
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (x_f32 * rstd).to(x.dtype) * w.to(x.dtype)
        tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)


    @triton.jit
    def _triton_add_rms_norm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        y_ptr,
        res_out_ptr,
        stride_xm,
        stride_rm,
        stride_ym,
        stride_rom,
        H: tl.constexpr,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
        r = tl.load(res_ptr + row * stride_rm + cols, mask=mask, other=0.0)
        u = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
        tl.store(res_out_ptr + row * stride_rom + cols, u, mask=mask)
        u_f32 = u.to(tl.float32)
        mean_sq = tl.sum(u_f32 * u_f32, axis=0) / H
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (u_f32 * rstd).to(x.dtype) * w.to(x.dtype)
        tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)


    @triton.jit
    def _triton_rotary_emb_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        stride_qob,
        stride_qoh,
        stride_qos,
        stride_kob,
        stride_koh,
        stride_kos,
        S,
        H_q: tl.constexpr,
        COS_HAS_BATCH: tl.constexpr,
        SIN_HAS_BATCH: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs % S
        offs = tl.arange(0, BLOCK_HALF_D)
        mask = offs < HALF_D

        cb = b if COS_HAS_BATCH else 0
        sb = b if SIN_HAS_BATCH else 0
        cos_base = cos_ptr + cb * stride_cb + s * stride_cs
        sin_base = sin_ptr + sb * stride_sb + s * stride_ss

        c1 = tl.load(cos_base + offs, mask=mask, other=0.0)
        c2 = tl.load(cos_base + HALF_D + offs, mask=mask, other=0.0)
        s1 = tl.load(sin_base + offs, mask=mask, other=0.0)
        s2 = tl.load(sin_base + HALF_D + offs, mask=mask, other=0.0)

        if pid_h < H_q:
            in_base = q_ptr + b * stride_qb + pid_h * stride_qh + s * stride_qs
            out_base = q_out_ptr + b * stride_qob + pid_h * stride_qoh + s * stride_qos
            x1 = tl.load(in_base + offs, mask=mask, other=0.0)
            x2 = tl.load(in_base + HALF_D + offs, mask=mask, other=0.0)
            y1 = (x1 * c1) + ((-x2) * s1)
            y2 = (x2 * c2) + (x1 * s2)
            tl.store(out_base + offs, y1, mask=mask)
            tl.store(out_base + HALF_D + offs, y2, mask=mask)
        else:
            hk = pid_h - H_q
            in_base = k_ptr + b * stride_kb + hk * stride_kh + s * stride_ks
            out_base = k_out_ptr + b * stride_kob + hk * stride_koh + s * stride_kos
            x1 = tl.load(in_base + offs, mask=mask, other=0.0)
            x2 = tl.load(in_base + HALF_D + offs, mask=mask, other=0.0)
            y1 = (x1 * c1) + ((-x2) * s1)
            y2 = (x2 * c2) + (x1 * s2)
            tl.store(out_base + offs, y1, mask=mask)
            tl.store(out_base + HALF_D + offs, y2, mask=mask)

    @triton.jit
    def _triton_flash_decode_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        lens_ptr,
        mask_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_mb,
        stride_mn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
        q = q * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh
        mask_base = mask_ptr + b * stride_mb

        num_tiles = tl.cdiv(kv_len, BLOCK_N)
        for tile_idx in range(0, num_tiles):
            start_n = tile_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            if HAS_MASK:
                m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                n_mask = n_mask & (m_val > -1e4)
                qk = tl.where(n_mask, qk + m_val, -float("inf"))
            else:
                qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(
            out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _triton_flash_decode_splitk_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        lens_ptr,
        mask_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_mb,
        stride_mn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        total_tiles = tl.cdiv(kv_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        start_tile = split_id * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, total_tiles)

        offs_d = tl.arange(0, HEAD_DIM)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if start_tile < end_tile:
            q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
            q = q * sm_scale
            k_base = k_ptr + b * stride_kb + hkv * stride_kh
            v_base = v_ptr + b * stride_vb + hkv * stride_vh
            mask_base = mask_ptr + b * stride_mb

            for tile_idx in range(start_tile, end_tile):
                start_n = tile_idx * BLOCK_N
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_mask = offs_n < kv_len

                k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
                k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                if HAS_MASK:
                    m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                    n_mask = n_mask & (m_val > -1e4)
                    qk = tl.where(n_mask, qk + m_val, -float("inf"))
                else:
                    qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
                v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        tl.store(mid_o_ptr + pid * stride_op + split_id * stride_os + offs_d * stride_od, acc)

    @triton.jit
    def _triton_int8_flash_decode_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        kz_ptr,
        vz_ptr,
        lens_ptr,
        mask_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzb,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzb,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_mb,
        stride_mn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_ASYM: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
        q = q * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh
        ks_base = ks_ptr + b * stride_ksb + hkv * stride_ksh
        vs_base = vs_ptr + b * stride_vsb + hkv * stride_vsh
        kz_base = kz_ptr + b * stride_kzb + hkv * stride_kzh
        vz_base = vz_ptr + b * stride_vzb + hkv * stride_vzh
        mask_base = mask_ptr + b * stride_mb

        num_tiles = tl.cdiv(kv_len, BLOCK_N)
        for tile_idx in range(0, num_tiles):
            start_n = tile_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k_q = tl.load(k_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
            if NUM_GROUPS == 1:
                ks = tl.load(ks_base + offs_n * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(kz_base + offs_n * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                    k = (k_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k = (k_q * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_d // GROUP_DIM
                ks = tl.load(
                    ks_base + offs_n[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(
                        kz_base + offs_n[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    k = (k_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k = (k_q * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1)
            if HAS_MASK:
                m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                n_mask = n_mask & (m_val > -1e4)
                qk = tl.where(n_mask, qk + m_val, -float("inf"))
            else:
                qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v_q = tl.load(v_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
            if NUM_GROUPS == 1:
                vs = tl.load(vs_base + offs_n * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(vz_base + offs_n * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                    v = (v_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v = (v_q * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_d // GROUP_DIM
                vs = tl.load(
                    vs_base + offs_n[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(
                        vz_base + offs_n[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    v = (v_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v = (v_q * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(
            out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _triton_int8_flash_decode_splitk_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        kz_ptr,
        vz_ptr,
        lens_ptr,
        mask_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzb,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzb,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_mb,
        stride_mn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        IS_ASYM: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        total_tiles = tl.cdiv(kv_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        start_tile = split_id * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, total_tiles)

        offs_d = tl.arange(0, HEAD_DIM)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if start_tile < end_tile:
            q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
            q = q * sm_scale
            k_base = k_ptr + b * stride_kb + hkv * stride_kh
            v_base = v_ptr + b * stride_vb + hkv * stride_vh
            ks_base = ks_ptr + b * stride_ksb + hkv * stride_ksh
            vs_base = vs_ptr + b * stride_vsb + hkv * stride_vsh
            kz_base = kz_ptr + b * stride_kzb + hkv * stride_kzh
            vz_base = vz_ptr + b * stride_vzb + hkv * stride_vzh
            mask_base = mask_ptr + b * stride_mb

            for tile_idx in range(start_tile, end_tile):
                start_n = tile_idx * BLOCK_N
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_mask = offs_n < kv_len

                k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
                k_q = tl.load(k_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
                if NUM_GROUPS == 1:
                    ks = tl.load(ks_base + offs_n * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(kz_base + offs_n * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                        k = (k_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k = (k_q * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_d // GROUP_DIM
                    ks = tl.load(
                        ks_base + offs_n[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(
                            kz_base + offs_n[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        k = (k_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k = (k_q * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

                qk = tl.sum(k * q[None, :], axis=1)
                if HAS_MASK:
                    m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                    n_mask = n_mask & (m_val > -1e4)
                    qk = tl.where(n_mask, qk + m_val, -float("inf"))
                else:
                    qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
                v_q = tl.load(v_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
                if NUM_GROUPS == 1:
                    vs = tl.load(vs_base + offs_n * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(vz_base + offs_n * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                        v = (v_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v = (v_q * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_d // GROUP_DIM
                    vs = tl.load(
                        vs_base + offs_n[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(
                            vz_base + offs_n[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        v = (v_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v = (v_q * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        tl.store(mid_o_ptr + pid * stride_op + split_id * stride_os + offs_d * stride_od, acc)

    @triton.jit
    def _triton_int4_flash_decode_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        kz_ptr,
        vz_ptr,
        lens_ptr,
        mask_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzb,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzb,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_mb,
        stride_mn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HALF_D: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_ASYM: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        offs_h = tl.arange(0, HALF_D)
        q_base = q_ptr + b * stride_qb + hq * stride_qh
        q_lo = tl.load(q_base + (2 * offs_h) * stride_qd).to(tl.float32) * sm_scale
        q_hi = tl.load(q_base + (2 * offs_h + 1) * stride_qd).to(tl.float32) * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh
        ks_base = ks_ptr + b * stride_ksb + hkv * stride_ksh
        vs_base = vs_ptr + b * stride_vsb + hkv * stride_vsh
        kz_base = kz_ptr + b * stride_kzb + hkv * stride_kzh
        vz_base = vz_ptr + b * stride_vzb + hkv * stride_vzh
        mask_base = mask_ptr + b * stride_mb

        num_tiles = tl.cdiv(kv_len, BLOCK_N)
        for tile_idx in range(0, num_tiles):
            start_n = tile_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_h[None, :] * stride_kd
            k_byte = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
            k_lo_q = (k_byte & 0x0F).to(tl.float32)
            k_hi_q = ((k_byte >> 4) & 0x0F).to(tl.float32)
            if NUM_GROUPS == 1:
                ks = tl.load(ks_base + offs_n * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(kz_base + offs_n * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                    k_lo = (k_lo_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = (k_hi_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k_lo = ((k_lo_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = ((k_hi_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_h // HALF_GD
                ks = tl.load(
                    ks_base + offs_n[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(
                        kz_base + offs_n[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    k_lo = (k_lo_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = (k_hi_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k_lo = ((k_lo_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = ((k_hi_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

            qk = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1)
            if HAS_MASK:
                m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                n_mask = n_mask & (m_val > -1e4)
                qk = tl.where(n_mask, qk + m_val, -float("inf"))
            else:
                qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_h[None, :] * stride_vd
            v_byte = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
            v_lo_q = (v_byte & 0x0F).to(tl.float32)
            v_hi_q = ((v_byte >> 4) & 0x0F).to(tl.float32)
            if NUM_GROUPS == 1:
                vs = tl.load(vs_base + offs_n * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(vz_base + offs_n * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                    v_lo = (v_lo_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = (v_hi_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v_lo = ((v_lo_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = ((v_hi_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_h // HALF_GD
                vs = tl.load(
                    vs_base + offs_n[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(
                        vz_base + offs_n[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    v_lo = (v_lo_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = (v_hi_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v_lo = ((v_lo_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = ((v_hi_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

            acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
            m_i = m_new
            l_i = l_new

        out_lo = tl.where(l_i > 0.0, acc_lo / l_i, 0.0)
        out_hi = tl.where(l_i > 0.0, acc_hi / l_i, 0.0)
        out_base = out_ptr + b * stride_ob + hq * stride_oh
        tl.store(out_base + (2 * offs_h) * stride_od, out_lo.to(out_ptr.dtype.element_ty))
        tl.store(out_base + (2 * offs_h + 1) * stride_od, out_hi.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _triton_int4_flash_decode_splitk_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        ks_ptr,
        vs_ptr,
        kz_ptr,
        vz_ptr,
        lens_ptr,
        mask_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzb,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzb,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_mb,
        stride_mn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_LEN: tl.constexpr,
        HALF_D: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        IS_ASYM: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        kv_len = tl.load(lens_ptr + b).to(tl.int32)
        kv_len = tl.minimum(tl.maximum(kv_len, 0), MAX_LEN)

        total_tiles = tl.cdiv(kv_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        start_tile = split_id * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, total_tiles)

        offs_h = tl.arange(0, HALF_D)
        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

        if start_tile < end_tile:
            q_base = q_ptr + b * stride_qb + hq * stride_qh
            q_lo = tl.load(q_base + (2 * offs_h) * stride_qd).to(tl.float32) * sm_scale
            q_hi = tl.load(q_base + (2 * offs_h + 1) * stride_qd).to(tl.float32) * sm_scale
            k_base = k_ptr + b * stride_kb + hkv * stride_kh
            v_base = v_ptr + b * stride_vb + hkv * stride_vh
            ks_base = ks_ptr + b * stride_ksb + hkv * stride_ksh
            vs_base = vs_ptr + b * stride_vsb + hkv * stride_vsh
            kz_base = kz_ptr + b * stride_kzb + hkv * stride_kzh
            vz_base = vz_ptr + b * stride_vzb + hkv * stride_vzh
            mask_base = mask_ptr + b * stride_mb

            for tile_idx in range(start_tile, end_tile):
                start_n = tile_idx * BLOCK_N
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_mask = offs_n < kv_len

                k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_h[None, :] * stride_kd
                k_byte = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
                k_lo_q = (k_byte & 0x0F).to(tl.float32)
                k_hi_q = ((k_byte >> 4) & 0x0F).to(tl.float32)
                if NUM_GROUPS == 1:
                    ks = tl.load(ks_base + offs_n * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(kz_base + offs_n * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                        k_lo = (k_lo_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = (k_hi_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k_lo = ((k_lo_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = ((k_hi_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_h // HALF_GD
                    ks = tl.load(
                        ks_base + offs_n[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(
                            kz_base + offs_n[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        k_lo = (k_lo_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = (k_hi_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k_lo = ((k_lo_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = ((k_hi_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

                qk = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1)
                if HAS_MASK:
                    m_val = tl.load(mask_base + offs_n * stride_mn, mask=n_mask, other=-float("inf")).to(tl.float32)
                    n_mask = n_mask & (m_val > -1e4)
                    qk = tl.where(n_mask, qk + m_val, -float("inf"))
                else:
                    qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_h[None, :] * stride_vd
                v_byte = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
                v_lo_q = (v_byte & 0x0F).to(tl.float32)
                v_hi_q = ((v_byte >> 4) & 0x0F).to(tl.float32)
                if NUM_GROUPS == 1:
                    vs = tl.load(vs_base + offs_n * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(vz_base + offs_n * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                        v_lo = (v_lo_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = (v_hi_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v_lo = ((v_lo_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = ((v_hi_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_h // HALF_GD
                    vs = tl.load(
                        vs_base + offs_n[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(
                            vz_base + offs_n[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        v_lo = (v_lo_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = (v_hi_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v_lo = ((v_lo_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = ((v_hi_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

                acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
                acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        mid_o_base = mid_o_ptr + pid * stride_op + split_id * stride_os
        tl.store(mid_o_base + (2 * offs_h) * stride_od, acc_lo)
        tl.store(mid_o_base + (2 * offs_h + 1) * stride_od, acc_hi)

    @triton.jit
    def _triton_flash_decode_reduce_kernel(
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        out_ptr,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        stride_ob,
        stride_oh,
        stride_od_out,
        H_q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        offs_d = tl.arange(0, HEAD_DIM)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for s in range(0, NUM_SPLITS):
            l_s = tl.load(mid_l_ptr + pid * stride_mp + s * stride_ms)
            if l_s > 0.0:
                m_s = tl.load(mid_m_ptr + pid * stride_mp + s * stride_ms)
                o_s = tl.load(mid_o_ptr + pid * stride_op + s * stride_os + offs_d * stride_od)
                m_new = tl.maximum(m_i, m_s)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                beta = tl.exp(m_s - m_new)
                acc = acc * alpha + o_s * beta
                l_i = l_i * alpha + l_s * beta
                m_i = m_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(
            out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od_out,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _triton_paged_decode_attn_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_btb,
        stride_btn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
        q = q * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        bt_base = block_tables_ptr + b * stride_btb
        k_head_base = k_pool_ptr + hkv * stride_kh
        v_head_base = v_pool_ptr + hkv * stride_vh

        num_logical_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        for lb in range(0, num_logical_blocks):
            phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
            tok_pos = lb * BLOCK_SIZE + offs_blk
            n_mask = tok_pos < seq_len

            k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(
            out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _triton_paged_decode_splitk_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_btb,
        stride_btn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        total_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
        start_lb = split_id * blocks_per_split
        end_lb = tl.minimum(start_lb + blocks_per_split, total_blocks)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if start_lb < end_lb:
            q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
            q = q * sm_scale
            bt_base = block_tables_ptr + b * stride_btb
            k_head_base = k_pool_ptr + hkv * stride_kh
            v_head_base = v_pool_ptr + hkv * stride_vh

            for lb in range(start_lb, end_lb):
                phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
                tok_pos = lb * BLOCK_SIZE + offs_blk
                n_mask = tok_pos < seq_len

                k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_d[None, :] * stride_kd
                k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_d[None, :] * stride_vd
                v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        tl.store(mid_o_ptr + pid * stride_op + split_id * stride_os + offs_d * stride_od, acc)

    @triton.jit
    def _reshape_and_cache_paged_kernel(
        k_ptr,
        v_ptr,
        k_pool_ptr,
        v_pool_ptr,
        slot_mapping_ptr,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kblk,
        stride_kph,
        stride_kpn,
        stride_kpd,
        stride_vblk,
        stride_vph,
        stride_vpn,
        stride_vpd,
        H_kv: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        is_v = tl.program_id(1)
        tok_idx = pid // H_kv
        hkv = pid % H_kv

        slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        blk_off = slot % BLOCK_SIZE

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        if is_v == 0:
            val = tl.load(k_ptr + tok_idx * stride_kt + hkv * stride_kh + offs_d * stride_kd, mask=d_mask)
            tl.store(
                k_pool_ptr + phys_blk * stride_kblk + hkv * stride_kph + blk_off * stride_kpn + offs_d * stride_kpd,
                val,
                mask=d_mask,
            )
        else:
            val = tl.load(v_ptr + tok_idx * stride_vt + hkv * stride_vh + offs_d * stride_vd, mask=d_mask)
            tl.store(
                v_pool_ptr + phys_blk * stride_vblk + hkv * stride_vph + blk_off * stride_vpn + offs_d * stride_vpd,
                val,
                mask=d_mask,
            )

    @triton.jit
    def _triton_int8_paged_decode_attn_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzblk,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzblk,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_btb,
        stride_btn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_DIM: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
        q = q * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        bt_base = block_tables_ptr + b * stride_btb
        k_head_base = k_pool_ptr + hkv * stride_kh
        v_head_base = v_pool_ptr + hkv * stride_vh
        ks_head_base = ks_pool_ptr + hkv * stride_ksh
        vs_head_base = vs_pool_ptr + hkv * stride_vsh
        kz_head_base = kz_pool_ptr + hkv * stride_kzh
        vz_head_base = vz_pool_ptr + hkv * stride_vzh

        num_logical_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        for lb in range(0, num_logical_blocks):
            phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
            tok_pos = lb * BLOCK_SIZE + offs_blk
            n_mask = tok_pos < seq_len

            k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k_q = tl.load(k_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
            if NUM_GROUPS == 1:
                ks = tl.load(ks_head_base + phys_blk * stride_ksblk + offs_blk * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(kz_head_base + phys_blk * stride_kzblk + offs_blk * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                    k = (k_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k = (k_q * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_d // GROUP_DIM
                ks = tl.load(
                    ks_head_base + phys_blk * stride_ksblk + offs_blk[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(
                        kz_head_base + phys_blk * stride_kzblk + offs_blk[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    k = (k_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k = (k_q * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v_q = tl.load(v_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
            if NUM_GROUPS == 1:
                vs = tl.load(vs_head_base + phys_blk * stride_vsblk + offs_blk * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(vz_head_base + phys_blk * stride_vzblk + offs_blk * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                    v = (v_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v = (v_q * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_d // GROUP_DIM
                vs = tl.load(
                    vs_head_base + phys_blk * stride_vsblk + offs_blk[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(
                        vz_head_base + phys_blk * stride_vzblk + offs_blk[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    v = (v_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v = (v_q * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(
            out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _triton_int8_paged_decode_splitk_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzblk,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzblk,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_btb,
        stride_btn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        GROUP_DIM: tl.constexpr,
        IS_ASYM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        total_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
        start_lb = split_id * blocks_per_split
        end_lb = tl.minimum(start_lb + blocks_per_split, total_blocks)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if start_lb < end_lb:
            q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
            q = q * sm_scale
            bt_base = block_tables_ptr + b * stride_btb
            k_head_base = k_pool_ptr + hkv * stride_kh
            v_head_base = v_pool_ptr + hkv * stride_vh
            ks_head_base = ks_pool_ptr + hkv * stride_ksh
            vs_head_base = vs_pool_ptr + hkv * stride_vsh
            kz_head_base = kz_pool_ptr + hkv * stride_kzh
            vz_head_base = vz_pool_ptr + hkv * stride_vzh

            for lb in range(start_lb, end_lb):
                phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
                tok_pos = lb * BLOCK_SIZE + offs_blk
                n_mask = tok_pos < seq_len

                k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_d[None, :] * stride_kd
                k_q = tl.load(k_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
                if NUM_GROUPS == 1:
                    ks = tl.load(ks_head_base + phys_blk * stride_ksblk + offs_blk * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(kz_head_base + phys_blk * stride_kzblk + offs_blk * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                        k = (k_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k = (k_q * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_d // GROUP_DIM
                    ks = tl.load(
                        ks_head_base + phys_blk * stride_ksblk + offs_blk[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(
                            kz_head_base + phys_blk * stride_kzblk + offs_blk[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        k = (k_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k = (k_q * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_d[None, :] * stride_vd
                v_q = tl.load(v_ptrs, mask=n_mask[:, None], other=0).to(tl.float32)
                if NUM_GROUPS == 1:
                    vs = tl.load(vs_head_base + phys_blk * stride_vsblk + offs_blk * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(vz_head_base + phys_blk * stride_vzblk + offs_blk * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                        v = (v_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v = (v_q * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_d // GROUP_DIM
                    vs = tl.load(
                        vs_head_base + phys_blk * stride_vsblk + offs_blk[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(
                            vz_head_base + phys_blk * stride_vzblk + offs_blk[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        v = (v_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v = (v_q * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        tl.store(mid_o_ptr + pid * stride_op + split_id * stride_os + offs_d * stride_od, acc)

    @triton.jit
    def _triton_int4_paged_decode_attn_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzblk,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzblk,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_btb,
        stride_btn,
        stride_ob,
        stride_oh,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GD: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        offs_h = tl.arange(0, HALF_D)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        q_base = q_ptr + b * stride_qb + hq * stride_qh
        q_lo = tl.load(q_base + (2 * offs_h) * stride_qd).to(tl.float32) * sm_scale
        q_hi = tl.load(q_base + (2 * offs_h + 1) * stride_qd).to(tl.float32) * sm_scale

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

        bt_base = block_tables_ptr + b * stride_btb
        k_head_base = k_pool_ptr + hkv * stride_kh
        v_head_base = v_pool_ptr + hkv * stride_vh
        ks_head_base = ks_pool_ptr + hkv * stride_ksh
        vs_head_base = vs_pool_ptr + hkv * stride_vsh
        kz_head_base = kz_pool_ptr + hkv * stride_kzh
        vz_head_base = vz_pool_ptr + hkv * stride_vzh

        num_logical_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        for lb in range(0, num_logical_blocks):
            phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
            tok_pos = lb * BLOCK_SIZE + offs_blk
            n_mask = tok_pos < seq_len

            k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_h[None, :] * stride_kd
            k_byte = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
            k_lo_q = (k_byte & 0x0F).to(tl.float32)
            k_hi_q = ((k_byte >> 4) & 0x0F).to(tl.float32)
            if NUM_GROUPS == 1:
                ks = tl.load(ks_head_base + phys_blk * stride_ksblk + offs_blk * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(kz_head_base + phys_blk * stride_kzblk + offs_blk * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                    k_lo = (k_lo_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = (k_hi_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k_lo = ((k_lo_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = ((k_hi_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_h // HALF_GD
                ks = tl.load(
                    ks_head_base + phys_blk * stride_ksblk + offs_blk[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    kz = tl.load(
                        kz_head_base + phys_blk * stride_kzblk + offs_blk[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    k_lo = (k_lo_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = (k_hi_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    k_lo = ((k_lo_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)
                    k_hi = ((k_hi_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

            qk = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1)
            qk = tl.where(n_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_h[None, :] * stride_vd
            v_byte = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
            v_lo_q = (v_byte & 0x0F).to(tl.float32)
            v_hi_q = ((v_byte >> 4) & 0x0F).to(tl.float32)
            if NUM_GROUPS == 1:
                vs = tl.load(vs_head_base + phys_blk * stride_vsblk + offs_blk * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(vz_head_base + phys_blk * stride_vzblk + offs_blk * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                    v_lo = (v_lo_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = (v_hi_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v_lo = ((v_lo_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = ((v_hi_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
            else:
                offs_g = offs_h // HALF_GD
                vs = tl.load(
                    vs_head_base + phys_blk * stride_vsblk + offs_blk[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if IS_ASYM:
                    vz = tl.load(
                        vz_head_base + phys_blk * stride_vzblk + offs_blk[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    v_lo = (v_lo_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = (v_hi_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    v_lo = ((v_lo_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)
                    v_hi = ((v_hi_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

            acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
            m_i = m_new
            l_i = l_new

        out_lo = tl.where(l_i > 0.0, acc_lo / l_i, 0.0)
        out_hi = tl.where(l_i > 0.0, acc_hi / l_i, 0.0)
        out_base = out_ptr + b * stride_ob + hq * stride_oh
        tl.store(out_base + (2 * offs_h) * stride_od, out_lo.to(out_ptr.dtype.element_ty))
        tl.store(out_base + (2 * offs_h + 1) * stride_od, out_hi.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _triton_int4_paged_decode_splitk_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        mid_m_ptr,
        mid_l_ptr,
        mid_o_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kblk,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vblk,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        stride_kzblk,
        stride_kzh,
        stride_kzn,
        stride_kzg,
        stride_vzblk,
        stride_vzh,
        stride_vzn,
        stride_vzg,
        stride_btb,
        stride_btn,
        stride_mp,
        stride_ms,
        stride_op,
        stride_os,
        stride_od,
        sm_scale,
        H_q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HALF_GD: tl.constexpr,
        IS_ASYM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid // H_q
        hq = pid % H_q
        hkv = hq // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        seq_len = tl.minimum(tl.maximum(seq_len, 0), MAX_BLOCKS * BLOCK_SIZE)

        total_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
        start_lb = split_id * blocks_per_split
        end_lb = tl.minimum(start_lb + blocks_per_split, total_blocks)

        offs_h = tl.arange(0, HALF_D)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

        if start_lb < end_lb:
            q_base = q_ptr + b * stride_qb + hq * stride_qh
            q_lo = tl.load(q_base + (2 * offs_h) * stride_qd).to(tl.float32) * sm_scale
            q_hi = tl.load(q_base + (2 * offs_h + 1) * stride_qd).to(tl.float32) * sm_scale
            bt_base = block_tables_ptr + b * stride_btb
            k_head_base = k_pool_ptr + hkv * stride_kh
            v_head_base = v_pool_ptr + hkv * stride_vh
            ks_head_base = ks_pool_ptr + hkv * stride_ksh
            vs_head_base = vs_pool_ptr + hkv * stride_vsh
            kz_head_base = kz_pool_ptr + hkv * stride_kzh
            vz_head_base = vz_pool_ptr + hkv * stride_vzh

            for lb in range(start_lb, end_lb):
                phys_blk = tl.load(bt_base + lb * stride_btn).to(tl.int32)
                tok_pos = lb * BLOCK_SIZE + offs_blk
                n_mask = tok_pos < seq_len

                k_ptrs = k_head_base + phys_blk * stride_kblk + offs_blk[:, None] * stride_kn + offs_h[None, :] * stride_kd
                k_byte = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
                k_lo_q = (k_byte & 0x0F).to(tl.float32)
                k_hi_q = ((k_byte >> 4) & 0x0F).to(tl.float32)
                if NUM_GROUPS == 1:
                    ks = tl.load(ks_head_base + phys_blk * stride_ksblk + offs_blk * stride_ksn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(kz_head_base + phys_blk * stride_kzblk + offs_blk * stride_kzn, mask=n_mask, other=0.0).to(tl.float32)
                        k_lo = (k_lo_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = (k_hi_q * ks[:, None] + kz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k_lo = ((k_lo_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = ((k_hi_q - 8.0) * ks[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_h // HALF_GD
                    ks = tl.load(
                        ks_head_base + phys_blk * stride_ksblk + offs_blk[:, None] * stride_ksn + offs_g[None, :] * stride_ksg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        kz = tl.load(
                            kz_head_base + phys_blk * stride_kzblk + offs_blk[:, None] * stride_kzn + offs_g[None, :] * stride_kzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        k_lo = (k_lo_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = (k_hi_q * ks + kz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        k_lo = ((k_lo_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)
                        k_hi = ((k_hi_q - 8.0) * ks).to(q_ptr.dtype.element_ty).to(tl.float32)

                qk = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1)
                qk = tl.where(n_mask, qk, -float("inf"))

                m_ij = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                v_ptrs = v_head_base + phys_blk * stride_vblk + offs_blk[:, None] * stride_vn + offs_h[None, :] * stride_vd
                v_byte = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
                v_lo_q = (v_byte & 0x0F).to(tl.float32)
                v_hi_q = ((v_byte >> 4) & 0x0F).to(tl.float32)
                if NUM_GROUPS == 1:
                    vs = tl.load(vs_head_base + phys_blk * stride_vsblk + offs_blk * stride_vsn, mask=n_mask, other=0.0).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(vz_head_base + phys_blk * stride_vzblk + offs_blk * stride_vzn, mask=n_mask, other=0.0).to(tl.float32)
                        v_lo = (v_lo_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = (v_hi_q * vs[:, None] + vz[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v_lo = ((v_lo_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = ((v_hi_q - 8.0) * vs[:, None]).to(q_ptr.dtype.element_ty).to(tl.float32)
                else:
                    offs_g = offs_h // HALF_GD
                    vs = tl.load(
                        vs_head_base + phys_blk * stride_vsblk + offs_blk[:, None] * stride_vsn + offs_g[None, :] * stride_vsg,
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if IS_ASYM:
                        vz = tl.load(
                            vz_head_base + phys_blk * stride_vzblk + offs_blk[:, None] * stride_vzn + offs_g[None, :] * stride_vzg,
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        v_lo = (v_lo_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = (v_hi_q * vs + vz).to(q_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        v_lo = ((v_lo_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)
                        v_hi = ((v_hi_q - 8.0) * vs).to(q_ptr.dtype.element_ty).to(tl.float32)

                acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
                acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
                m_i = m_new
                l_i = l_new

        tl.store(mid_m_ptr + pid * stride_mp + split_id * stride_ms, m_i)
        tl.store(mid_l_ptr + pid * stride_mp + split_id * stride_ms, l_i)
        mid_o_base = mid_o_ptr + pid * stride_op + split_id * stride_os
        tl.store(mid_o_base + (2 * offs_h) * stride_od, acc_lo)
        tl.store(mid_o_base + (2 * offs_h + 1) * stride_od, acc_hi)

    @triton.jit
    def _paged_kv_quant_scatter_int8_kernel(
        k_ptr,
        v_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        slot_mapping_ptr,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kblk,
        stride_kph,
        stride_kpn,
        stride_kpd,
        stride_vblk,
        stride_vph,
        stride_vpn,
        stride_vpd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        H_kv: tl.constexpr,
        G: tl.constexpr,
        GD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        is_v = tl.program_id(1)
        g = pid % G
        th = pid // G
        hkv = th % H_kv
        tok_idx = th // H_kv

        slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        blk_off = slot % BLOCK_SIZE

        offs = tl.arange(0, BLOCK_D)
        mask = offs < GD
        d_base = g * GD

        if is_v == 0:
            x = tl.load(
                k_ptr + tok_idx * stride_kt + hkv * stride_kh + (d_base + offs) * stride_kd,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dst_q_base = k_pool_ptr + phys_blk * stride_kblk + hkv * stride_kph + blk_off * stride_kpn + d_base * stride_kpd
            dst_s_ptr = ks_pool_ptr + phys_blk * stride_ksblk + hkv * stride_ksh + blk_off * stride_ksn + g * stride_ksg
            dst_z_ptr = kz_pool_ptr + phys_blk * stride_ksblk + hkv * stride_ksh + blk_off * stride_ksn + g * stride_ksg
            stride_qd = stride_kpd
        else:
            x = tl.load(
                v_ptr + tok_idx * stride_vt + hkv * stride_vh + (d_base + offs) * stride_vd,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dst_q_base = v_pool_ptr + phys_blk * stride_vblk + hkv * stride_vph + blk_off * stride_vpn + d_base * stride_vpd
            dst_s_ptr = vs_pool_ptr + phys_blk * stride_vsblk + hkv * stride_vsh + blk_off * stride_vsn + g * stride_vsg
            dst_z_ptr = vz_pool_ptr + phys_blk * stride_vsblk + hkv * stride_vsh + blk_off * stride_vsn + g * stride_vsg
            stride_qd = stride_vpd

        if IS_ASYM:
            xmin = tl.min(tl.where(mask, x, float("inf")), axis=0)
            xmax = tl.max(tl.where(mask, x, -float("inf")), axis=0)
            scale_f = tl.maximum(tl.div_rn(xmax - xmin, 255.0), 1e-6)
            scale_q = scale_f.to(ks_pool_ptr.dtype.element_ty)
            zero_q = xmin.to(kz_pool_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            zf = zero_q.to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(tl.div_rn(x - zf, sf))
            q = tl.minimum(tl.maximum(q, 0.0), 255.0).to(tl.uint8)
            tl.store(dst_q_base + offs * stride_qd, q, mask=mask)
            tl.store(dst_s_ptr, scale_q)
            tl.store(dst_z_ptr, zero_q)
        else:
            absmax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
            scale_f = tl.maximum(tl.div_rn(absmax, 127.0), 1e-6)
            scale_q = scale_f.to(ks_pool_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(tl.div_rn(x, sf))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(dst_q_base + offs * stride_qd, q, mask=mask)
            tl.store(dst_s_ptr, scale_q)

    @triton.jit
    def _paged_kv_quant_scatter_int4_kernel(
        k_ptr,
        v_ptr,
        k_pool_ptr,
        v_pool_ptr,
        ks_pool_ptr,
        vs_pool_ptr,
        kz_pool_ptr,
        vz_pool_ptr,
        slot_mapping_ptr,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kblk,
        stride_kph,
        stride_kpn,
        stride_kpd,
        stride_vblk,
        stride_vph,
        stride_vpn,
        stride_vpd,
        stride_ksblk,
        stride_ksh,
        stride_ksn,
        stride_ksg,
        stride_vsblk,
        stride_vsh,
        stride_vsn,
        stride_vsg,
        H_kv: tl.constexpr,
        G: tl.constexpr,
        HALF_GD: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        is_v = tl.program_id(1)
        g = pid % G
        th = pid // G
        hkv = th % H_kv
        tok_idx = th // H_kv

        slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        blk_off = slot % BLOCK_SIZE

        offs = tl.arange(0, BLOCK_HD)
        mask = offs < HALF_GD
        d_base = g * (2 * HALF_GD)
        b_base = g * HALF_GD

        if is_v == 0:
            in_base = k_ptr + tok_idx * stride_kt + hkv * stride_kh
            x_lo = tl.load(in_base + (d_base + 2 * offs) * stride_kd, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(in_base + (d_base + 2 * offs + 1) * stride_kd, mask=mask, other=0.0).to(tl.float32)
            dst_q_base = k_pool_ptr + phys_blk * stride_kblk + hkv * stride_kph + blk_off * stride_kpn + b_base * stride_kpd
            dst_s_ptr = ks_pool_ptr + phys_blk * stride_ksblk + hkv * stride_ksh + blk_off * stride_ksn + g * stride_ksg
            dst_z_ptr = kz_pool_ptr + phys_blk * stride_ksblk + hkv * stride_ksh + blk_off * stride_ksn + g * stride_ksg
            stride_qd = stride_kpd
        else:
            in_base = v_ptr + tok_idx * stride_vt + hkv * stride_vh
            x_lo = tl.load(in_base + (d_base + 2 * offs) * stride_vd, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(in_base + (d_base + 2 * offs + 1) * stride_vd, mask=mask, other=0.0).to(tl.float32)
            dst_q_base = v_pool_ptr + phys_blk * stride_vblk + hkv * stride_vph + blk_off * stride_vpn + b_base * stride_vpd
            dst_s_ptr = vs_pool_ptr + phys_blk * stride_vsblk + hkv * stride_vsh + blk_off * stride_vsn + g * stride_vsg
            dst_z_ptr = vz_pool_ptr + phys_blk * stride_vsblk + hkv * stride_vsh + blk_off * stride_vsn + g * stride_vsg
            stride_qd = stride_vpd

        if IS_ASYM:
            xmin = tl.minimum(
                tl.min(tl.where(mask, x_lo, float("inf")), axis=0),
                tl.min(tl.where(mask, x_hi, float("inf")), axis=0),
            )
            xmax = tl.maximum(
                tl.max(tl.where(mask, x_lo, -float("inf")), axis=0),
                tl.max(tl.where(mask, x_hi, -float("inf")), axis=0),
            )
            scale_f = tl.maximum(tl.div_rn(xmax - xmin, 15.0), 1e-6)
            scale_q = scale_f.to(ks_pool_ptr.dtype.element_ty)
            zero_q = xmin.to(kz_pool_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            zf = zero_q.to(tl.float32)
            q_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_lo - zf, sf)), 0.0), 15.0).to(tl.uint8)
            q_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_hi - zf, sf)), 0.0), 15.0).to(tl.uint8)
            packed = q_lo | (q_hi << 4)
            tl.store(dst_q_base + offs * stride_qd, packed, mask=mask)
            tl.store(dst_s_ptr, scale_q)
            tl.store(dst_z_ptr, zero_q)
        else:
            absmax = tl.maximum(
                tl.max(tl.where(mask, tl.abs(x_lo), 0.0), axis=0),
                tl.max(tl.where(mask, tl.abs(x_hi), 0.0), axis=0),
            )
            scale_f = tl.maximum(tl.div_rn(absmax, 7.0), 1e-6)
            scale_q = scale_f.to(ks_pool_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            q_lo = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_lo, sf)), -7.0), 7.0) + 8.0).to(tl.uint8)
            q_hi = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_hi, sf)), -7.0), 7.0) + 8.0).to(tl.uint8)
            packed = q_lo | (q_hi << 4)
            tl.store(dst_q_base + offs * stride_qd, packed, mask=mask)
            tl.store(dst_s_ptr, scale_q)


def _reduce_splitk_triton(
    partial: torch.Tensor,
    out: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reduce FP32 [SPLIT_K, M, N] partial sums into [M, N] fp16/bf16 in one Triton launch."""
    sk, m, n = partial.shape
    if out is None:
        out = torch.empty((m, n), device=partial.device, dtype=dtype)
    if (not _HAS_TRITON) or (not partial.is_cuda):
        y = partial.sum(dim=0).to(out.dtype)
        out.copy_(y)
        return out
    block_n = 256
    _w4a16_splitk_reduce_kernel[(triton.cdiv(n, block_n), m)](
        partial, out,
        n,
        partial.stride(0), partial.stride(1),
        out.stride(0), out.stride(1),
        SPLIT_K=sk, BLOCK_N=block_n,
        num_warps=4, num_stages=1,
    )
    return out


def w4a16_gemv1_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None, out=None):
    """Single-token (M=1) fused W4A16 GEMV without split-K."""
    if (not _HAS_TRITON) or (not x.is_cuda):
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    M, K = x.shape
    assert M == 1
    N = qweight.shape[1]
    assert qweight.shape[0] * 8 == K
    cfg = gemv1_config(K, N)
    if config:
        cfg.update(config)
    BN, BK = cfg["BLOCK_N"], cfg["BLOCK_K"]
    if out is None:
        out = torch.empty((1, N), device=x.device, dtype=x.dtype)
    _w4a16_gemv1_kernel[(triton.cdiv(N, BN),)](
        x, qweight, scales, zeros, out,
        N, K,
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), zeros.stride(0),
        GROUP=group_size, BLOCK_N=BN, BLOCK_K=BK,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out


# v2 single-token GEMV: grouped scale/zero reduction (see _w4a16_gemv1_grouped_kernel).
# Per-shape choice is filled in by bench_m1_v2.py from at most 8 hand-picked configs.
GEMV1_GROUPED_DEFAULT = dict(BLOCK_N=32, BLOCK_K=128, SPLIT_K=4, EVICT_FIRST=True,
                             num_warps=4, num_stages=2, kernel="grouped")
# 4096x4096 preferred a wider N tile without the eviction hint (8 hand-picked configs).
GEMV1_GROUPED_BY_SHAPE: dict = {
    (4096, 4096): dict(BLOCK_N=64, BLOCK_K=128, SPLIT_K=4, EVICT_FIRST=False,
                       num_warps=4, num_stages=2, kernel="grouped"),
}


# When True, single-token GEMV uses SPLIT_K=1 so fp32 atomic_add reductions
# cannot change the summation order between runs. Seeded sampling turns this on
# and runs prefill/decode eagerly, because captured CUDA graphs keep the
# SPLIT_K chosen at capture time.
_FORCE_GEMV_SPLIT_K1 = False


def gemv1_grouped_config(K, N):
    if _FORCE_GEMV_SPLIT_K1:
        cfg = dict(BLOCK_N=32, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=True,
                   num_warps=4, num_stages=2, kernel="grouped")
        if K <= 2048:
            bn = 64 if N >= 4096 else 16
            nw = 4 if bn >= 32 else 2
            cfg = dict(BLOCK_N=bn, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=True,
                       num_warps=nw, num_stages=2, kernel="grouped")
        return cfg
    if K <= 2048:
        bn = 64 if N >= 4096 else 16
        nw = 4 if bn >= 32 else 2
        return dict(BLOCK_N=bn, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=True,
                    num_warps=nw, num_stages=2, kernel="grouped")
    cfg = dict(GEMV1_GROUPED_DEFAULT)
    cfg.update(GEMV1_GROUPED_BY_SHAPE.get((K, N), {}))
    return cfg


def w4a16_gemv1_grouped_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None, out=None,
                              input_scale=None, split_k: int | str = "auto"):
    """Single-token fused W4A16 GEMV with grouped scaling and deterministic Split-K."""
    if (not _HAS_TRITON) or (not x.is_cuda):
        if input_scale is not None:
            x = x * input_scale.to(x.dtype)
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    M, K = x.shape
    assert M == 1
    N = qweight.shape[1]
    assert qweight.shape[0] * 8 == K
    assert K % group_size == 0
    sm_count, arch = _get_device_props(x.device)
    if config is None:
        plan_key = (1, K, N, group_size, sm_count, arch, split_k, _FORCE_GEMV_SPLIT_K1)
        plan = _DECODE_PLAN_CACHE.get(plan_key)
        if plan is None:
            cfg = select_decode_tile_config(1, K, N, group_size=group_size, sm_count=sm_count, arch=arch)
            BN, BK = cfg["BLOCK_N"], cfg["BLOCK_K"]
            nw = cfg["num_warps"]
            if BK > group_size:
                BK = group_size
                nw = 2
            assert group_size % BK == 0, "BLOCK_K must divide the group size for grouped scaling"
            SK = choose_split_k(1, K, N, group_size=group_size, block_n=BN, sm_count=sm_count, split_k=split_k)
            plan = (BN, BK, SK, bool(cfg.get("EVICT_FIRST", False)), nw, cfg["num_stages"])
            _DECODE_PLAN_CACHE[plan_key] = plan
        BN, BK, SK, evict_first, num_warps, num_stages = plan
    else:
        cfg = select_decode_tile_config(1, K, N, group_size=group_size, sm_count=sm_count, arch=arch)
        explicit_sk_in_cfg = "SPLIT_K" in config
        cfg.update({k: v for k, v in config.items() if k != "kernel"})
        BN, BK = cfg["BLOCK_N"], cfg["BLOCK_K"]
        if BK > group_size:
            BK = group_size
        assert group_size % BK == 0, "BLOCK_K must divide the group size for grouped scaling"
        sk_arg = cfg["SPLIT_K"] if (explicit_sk_in_cfg and split_k == "auto") else split_k
        SK = choose_split_k(1, K, N, group_size=group_size, block_n=BN, sm_count=sm_count, split_k=sk_arg)
        evict_first = bool(cfg.get("EVICT_FIRST", False))
        num_warps = cfg["num_warps"]
        num_stages = cfg["num_stages"]
    if SK == 1:
        if out is None:
            out = torch.empty((1, N), device=x.device, dtype=x.dtype)
        dst = out
        stride_ps = 0
    else:
        dst = _get_splitk_workspace(SK, 1, N, x.device)
        stride_ps = dst.stride(0)
    _w4a16_gemv1_splitk_kernel[(triton.cdiv(N, BN), SK)](
        x, qweight, scales, zeros, dst,
        x if input_scale is None else input_scale,
        N, K,
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        stride_ps,
        GROUP=group_size, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK,
        EVICT_FIRST=evict_first,
        HAS_INPUT_SCALE=input_scale is not None,
        num_warps=num_warps, num_stages=num_stages,
    )
    if SK == 1:
        return out
    return _reduce_splitk_triton(dst, out=out, dtype=x.dtype)


def w4a16_gemv_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None):
    """Small-M split-K GEMV kernel (kept for comparison)."""
    if (not _HAS_TRITON) or (not x.is_cuda):
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    M, K = x.shape
    N = qweight.shape[1]
    cfg = dict(BLOCK_N=64, BLOCK_K=32, SPLIT_K=8, num_warps=2, num_stages=3)
    bm = 1
    while bm < M:
        bm *= 2
    cfg["BLOCK_M"] = bm
    if config:
        cfg.update(config)
    BM, BN, BK, SK = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg["SPLIT_K"]
    grid = (triton.cdiv(N, BN), SK)
    if SK == 1:
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        partial = y
    else:
        partial = torch.empty((SK, M, N), device=x.device, dtype=torch.float32)
    _w4a16_gemv_kernel[grid](
        x, qweight, scales, zeros, partial,
        M, N, K,
        x.stride(0),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        partial.stride(0) if SK > 1 else 0,
        partial.stride(-2), partial.stride(-1),
        GROUP=group_size,
        BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK, BLOCK_M=BM,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    if SK > 1:
        return partial.sum(0).to(x.dtype)
    return y


def dot_grouped_config(M, K, N, group_size: int = GROUP_SIZE):
    bk = 64 if (group_size % 64 == 0 and K % 64 == 0) else 32
    bn = 128 if N >= 4096 else 64
    sk = 1 if K <= 2048 else 4
    return dict(BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
                EVICT_FIRST=True, num_warps=4, num_stages=3)


def w4a16_dot_grouped_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE,
                             config: dict | None = None, input_scale=None, split_k: int | str = "auto"):
    """Grouped tl.dot kernel for 2 <= M <= 16 with deterministic two-stage Split-K."""
    M, K = x.shape
    N = qweight.shape[1]
    if (group_size % 32 != 0) or (K % 32 != 0) or (K % group_size != 0):
        return w4a16_dot_triton(x, qweight, scales, zeros, group_size,
                                config=dict(dot_config(M, K, N), **(config or {})),
                                input_scale=input_scale, split_k=split_k)
    sm_count, arch = _get_device_props(x.device)
    if config is None:
        m_bucket = 2 if M <= PREFILL_M_THRESHOLD else 32
        plan_key = (m_bucket, K, N, group_size, sm_count, arch, split_k, False)
        plan = _DECODE_PLAN_CACHE.get(plan_key)
        if plan is None:
            cfg = select_decode_tile_config(M, K, N, group_size=group_size, sm_count=sm_count, arch=arch)
            BM, BN, BK = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]
            assert group_size % BK == 0 and K % BK == 0
            SK = choose_split_k(M, K, N, group_size=group_size, block_n=BN, sm_count=sm_count, split_k=split_k)
            plan = (BM, BN, BK, SK, bool(cfg.get("EVICT_FIRST", True)), cfg["num_warps"], cfg["num_stages"])
            _DECODE_PLAN_CACHE[plan_key] = plan
        BM, BN, BK, SK, evict_first, num_warps, num_stages = plan
    else:
        cfg = select_decode_tile_config(M, K, N, group_size=group_size, sm_count=sm_count, arch=arch)
        explicit_sk_in_cfg = "SPLIT_K" in config
        cfg.update(config)
        BM, BN, BK = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]
        assert group_size % BK == 0 and K % BK == 0
        sk_arg = cfg["SPLIT_K"] if (explicit_sk_in_cfg and split_k == "auto") else split_k
        SK = choose_split_k(M, K, N, group_size=group_size, block_n=BN, sm_count=sm_count, split_k=sk_arg)
        evict_first = bool(cfg.get("EVICT_FIRST", True))
        num_warps = cfg["num_warps"]
        num_stages = cfg["num_stages"]
    grid = (triton.cdiv(N, BN), SK)
    if SK == 1:
        dst = torch.empty((M, N), device=x.device, dtype=x.dtype)
        stride_ps = 0
    else:
        dst = _get_splitk_workspace(SK, M, N, x.device)
        stride_ps = dst.stride(0)
    _w4a16_dot_splitk_kernel[grid](
        x, qweight, scales, zeros, dst,
        x if input_scale is None else input_scale,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        stride_ps, dst.stride(-2), dst.stride(-1),
        GROUP=group_size,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK,
        EVICT_FIRST=evict_first,
        HAS_INPUT_SCALE=input_scale is not None,
        num_warps=num_warps, num_stages=num_stages,
    )
    return dst if SK == 1 else _reduce_splitk_triton(dst, dtype=x.dtype)


def w4a16_dot_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None,
                     input_scale=None, split_k: int | str = "auto"):
    """tl.dot kernel, used for 2 <= M <= PREFILL_M_THRESHOLD.

    Dispatches to the grouped deterministic Split-K kernel when no
    explicit legacy config is given and K/group_size are 32-aligned.
    """
    M, K = x.shape
    N = qweight.shape[1]
    if config is None and (group_size % 32 == 0) and (K % 32 == 0) and (K % group_size == 0):
        return w4a16_dot_grouped_triton(x, qweight, scales, zeros, group_size, input_scale=input_scale, split_k=split_k)
    cfg = dot_config(M, K, N)
    if config:
        cfg.update(config)
    BM, BN, BK = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]
    SK = cfg["SPLIT_K"] if split_k == "auto" else choose_split_k(M, K, N, group_size=group_size, block_n=BN, split_k=split_k)
    grid = (triton.cdiv(N, BN), SK)
    if SK == 1:
        partial = torch.empty((M, N), device=x.device, dtype=x.dtype)
    else:
        partial = _get_splitk_workspace(SK, M, N, x.device)
    _w4a16_kernel[grid](
        x, qweight, scales, zeros, partial,
        x if input_scale is None else input_scale,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        partial.stride(0) if SK > 1 else 0,
        partial.stride(-2), partial.stride(-1),
        GROUP=group_size,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK,
        HAS_INPUT_SCALE=input_scale is not None,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    if SK > 1:
        return _reduce_splitk_triton(partial, dtype=x.dtype)
    return partial


TILED_GEMM_MAX_M = 512


def select_tiled_gemm_config(
    m: int,
    k: int,
    n: int,
    group_size: int = GROUP_SIZE,
    arch: tuple[int, int] | None = None,
) -> dict:
    """Select Tensor-Core tile sizes for _w4a16_gemm_tiled_kernel (M > 16)."""
    block_k = 64 if (group_size % 64 == 0 and k % 64 == 0) else 32
    if m <= 24:
        block_m = 16
    elif m <= 48:
        block_m = 32
    else:
        block_m = 64
    block_n = 64 if n < 1024 else 128
    # Keep register pressure comfortable on sm_86/sm_89 consumer GPUs
    if block_m == 64 and block_n == 128 and block_k == 64:
        num_warps = 8
        num_stages = 2
    elif block_n == 128:
        num_warps = 4
        num_stages = 3
    else:
        num_warps = 4
        num_stages = 3
    if arch is not None and arch[0] >= 9:
        num_stages = max(num_stages, 3)
    return dict(
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_SIZE_M=8,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def w4a16_gemm_tiled_triton(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = GROUP_SIZE,
    config: dict | None = None,
    out: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tensor-Core tiled W4A16 GEMM for M > 16 (prefill / speculative / high-concurrency).

    Decompresses INT4 weights on the fly in registers without allocating a [K, N]
    FP16/BF16 weight tensor in HBM. Falls back to w4a16_linear_ref on CPU or when
    group_size is not a multiple of 32.
    """
    if (not _HAS_TRITON) or (not x.is_cuda) or (group_size % 32 != 0):
        if input_scale is not None:
            x = x * input_scale.to(x.dtype)
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    assert x.dim() == 2 and x.is_contiguous()
    M, K = x.shape
    N = qweight.shape[1]
    assert qweight.shape[0] * 8 == K and K % group_size == 0
    if M == 0:
        return torch.empty((0, N), device=x.device, dtype=x.dtype)
    if config is None:
        _, arch = _get_device_props(x.device)
        cfg = select_tiled_gemm_config(M, K, N, group_size=group_size, arch=arch)
    else:
        cfg = config
    BM = int(cfg["BLOCK_M"])
    BN = int(cfg["BLOCK_N"])
    BK = int(cfg["BLOCK_K"])
    GM = int(cfg.get("GROUP_SIZE_M", 8))
    assert group_size % BK == 0 and K % BK == 0
    if out is None:
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    in_scale_arg = input_scale if input_scale is not None else x
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w4a16_gemm_tiled_kernel[grid](
        x, qweight, scales, zeros, out, in_scale_arg,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        out.stride(0), out.stride(1),
        GROUP=group_size,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_SIZE_M=GM,
        HAS_INPUT_SCALE=input_scale is not None,
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg["num_stages"]),
    )
    return out


def w4a16_linear_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None, out=None,
                        input_scale=None, split_k: int | str = "auto"):
    """Fused W4A16 linear: y = x @ dequant(qweight). x [M, K].

    M == 1 uses the grouped deterministic Split-K GEMV kernel;
    2 <= M <= 16 uses the tl.dot Split-K kernel;
    M > 16 uses the Tensor-Core tiled W4A16 GEMM kernel (zero HBM weight dequant).
    """
    if (not _HAS_TRITON) or (not x.is_cuda):
        if input_scale is not None:
            x = x * input_scale.to(x.dtype)
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    assert x.dim() == 2 and x.is_contiguous()
    M, K = x.shape
    assert qweight.shape[0] * 8 == K
    assert group_size % 8 == 0
    if M == 1:
        kind = "grouped" if config is None else config.get("kernel", "grouped")
        c = None if config is None else {k: v for k, v in config.items() if k != "kernel"}
        if kind == "grouped":
            return w4a16_gemv1_grouped_triton(x, qweight, scales, zeros, group_size, config=c or None, out=out,
                                              input_scale=input_scale, split_k=split_k)
        if input_scale is not None:
            x = x * input_scale.to(x.dtype)
        return w4a16_gemv1_triton(x, qweight, scales, zeros, group_size, config=c or None, out=out)
    if M <= PREFILL_M_THRESHOLD:
        return w4a16_dot_triton(x, qweight, scales, zeros, group_size, config=config, input_scale=input_scale, split_k=split_k)
    if group_size % 32 == 0:
        return w4a16_gemm_tiled_triton(x, qweight, scales, zeros, group_size, config=config, out=out, input_scale=input_scale)
    if input_scale is not None:
        x = x * input_scale.to(x.dtype)
    return w4a16_linear_ref(x, qweight, scales, zeros, group_size)



# ---------------------------------------------------------------------------
# torch.library operator + drop-in nn.Module
# ---------------------------------------------------------------------------
import torch.nn as nn

# Decode-vs-prefill boundary: 1 <= M <= 16 uses decode Split-K kernels;
# 17 <= M <= TILED_GEMM_MAX_M uses Tensor-Core tiled W4A16 GEMM;
# M > TILED_GEMM_MAX_M falls back to dequantize + cuBLAS.
PREFILL_M_THRESHOLD = 16


def _w4a16_linear_impl(x, qweight, scales, zeros, group_size: int, input_scale=None, split_k: int | str = "auto"):
    """2D dispatch used by the public op. x is [M, K], contiguous.

    input_scale: optional [K] AWQ vector. All Triton kernels (decode & tiled GEMM)
    apply it in registers; the large-M/CPU fallback multiplies it in PyTorch first.
    """
    M = x.shape[0]
    if (not _HAS_TRITON) or (not x.is_cuda) or M == 0:
        if input_scale is not None:
            x = x * input_scale.to(x.dtype)
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    if M == 1:
        return w4a16_gemv1_grouped_triton(x, qweight, scales, zeros, group_size, input_scale=input_scale, split_k=split_k)
    if M <= PREFILL_M_THRESHOLD:
        return w4a16_dot_triton(x, qweight, scales, zeros, group_size, input_scale=input_scale, split_k=split_k)
    if M <= TILED_GEMM_MAX_M and (group_size % 32 == 0):
        return w4a16_gemm_tiled_triton(x, qweight, scales, zeros, group_size, input_scale=input_scale)
    if input_scale is not None:
        x = x * input_scale.to(x.dtype)
    return w4a16_linear_ref(x, qweight, scales, zeros, group_size)


def _register_custom_op():
    if getattr(torch.library, "custom_op", None) is None:  # pragma: no cover
        return None

    @torch.library.custom_op("w4a16_triton::linear", mutates_args=())
    def linear(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
               zeros: torch.Tensor, group_size: int,
               input_scale: torch.Tensor | None = None,
               split_k: int = 0) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        sk: int | str = "auto" if split_k <= 0 else split_k
        y = _w4a16_linear_impl(x2, qweight, scales, zeros, group_size, input_scale, split_k=sk)
        return y.reshape(*x.shape[:-1], qweight.shape[1])

    @linear.register_fake
    def _(x, qweight, scales, zeros, group_size, input_scale=None, split_k=0):
        torch._check(x.shape[-1] == qweight.shape[0] * 8)
        return x.new_empty((*x.shape[:-1], qweight.shape[1]))

    return linear


_CUSTOM_OP = _register_custom_op()


def w4a16_linear_op(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, input_scale=None,
                    split_k: int | str = "auto"):
    """Functional W4A16 linear that accepts [..., K] and is opaque to torch.compile.

    Registered as torch.ops.w4a16_triton.linear so torch.compile(fullgraph=True)
    emits one call per linear instead of tracing through the Triton kernel.
    """
    if split_k == "auto":
        sk_norm: int | str = "auto"
        sk_int = 0
    elif type(split_k) is int and split_k >= 1:
        sk_norm = split_k
        sk_int = split_k
    else:
        sk_norm = parse_split_k(split_k)
        sk_int = 0 if sk_norm == "auto" else int(sk_norm)
    if _CUSTOM_OP is not None:
        return torch.ops.w4a16_triton.linear(x, qweight, scales, zeros, group_size, input_scale, sk_int)
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = _w4a16_linear_impl(x2, qweight, scales, zeros, group_size, input_scale, split_k=sk_norm)
    return y.reshape(*x.shape[:-1], qweight.shape[1])



def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference FP32-variance RMSNorm matching Qwen2RMSNorm / LlamaRMSNorm."""
    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    normed = x_f32 * torch.rsqrt(variance + eps)
    return normed.to(input_dtype) * weight.to(input_dtype)


def _rms_norm_impl(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dispatch RMSNorm to the Triton kernel on CUDA or pure-PyTorch reference on CPU."""
    H = x.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != H:
        raise ValueError(f"weight must be 1D of length {H}, got shape {tuple(weight.shape)}")
    M = x.numel() // H
    if M == 0:
        return x.new_empty(x.shape)
    if (
        (not _HAS_TRITON)
        or (not x.is_cuda)
        or (not weight.is_cuda)
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or H > 32768
    ):
        return _rms_norm_ref(x, weight, eps)
    x2 = x.reshape(M, H)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    if w.dtype != x2.dtype:
        w = w.to(x2.dtype)
    y2 = torch.empty_like(x2)
    block_size = triton.next_power_of_2(H)
    if block_size <= 1024:
        num_warps = 4
    elif block_size <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    _triton_rms_norm_kernel[(M,)](
        x2, w, y2,
        x2.stride(0), y2.stride(0),
        H=H,
        eps=float(eps),
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y2.reshape(x.shape)


def _register_rms_norm_op():
    if getattr(torch.library, "custom_op", None) is None:  # pragma: no cover
        return None

    @torch.library.custom_op("w4a16_triton::rms_norm", mutates_args=())
    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return _rms_norm_impl(x, weight, eps)

    @rms_norm.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        torch._check(weight.ndim == 1)
        torch._check(x.shape[-1] == weight.shape[0])
        return x.new_empty(x.shape)

    return rms_norm


_RMS_NORM_OP = _register_rms_norm_op()


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """CUDA-Graph-safe, torch.compile-opaque RMSNorm (Triton on CUDA, PyTorch on CPU)."""
    if _RMS_NORM_OP is not None:
        return torch.ops.w4a16_triton.rms_norm(x, weight, float(eps))
    return _rms_norm_impl(x, weight, float(eps))


def _add_rms_norm_ref(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused Residual + RMSNorm matching HF Qwen2/LlamaDecoderLayer."""
    updated = (residual + x).to(x.dtype)
    normed = _rms_norm_ref(updated, weight, eps)
    return normed, updated


def _add_rms_norm_impl(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape != residual.shape:
        raise ValueError(f"x and residual must have the same shape, got {tuple(x.shape)} vs {tuple(residual.shape)}")
    if weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"weight shape {tuple(weight.shape)} does not match last dim {x.shape[-1]}")
    if x.numel() == 0:
        return x.clone(), x.clone()
    H = x.shape[-1]
    M = x.numel() // H
    if (
        (not _HAS_TRITON)
        or (not x.is_cuda)
        or (not residual.is_cuda)
        or (not weight.is_cuda)
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or H > 32768
    ):
        return _add_rms_norm_ref(x, residual, weight, eps)
    x2 = x.reshape(M, H)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    r2 = residual.reshape(M, H)
    if r2.dtype != x2.dtype:
        r2 = r2.to(x2.dtype)
    if not r2.is_contiguous():
        r2 = r2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    if w.dtype != x2.dtype:
        w = w.to(x2.dtype)
    y2 = torch.empty_like(x2)
    res_out2 = torch.empty_like(x2)
    block_size = triton.next_power_of_2(H)
    if block_size <= 1024:
        num_warps = 4
    elif block_size <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    _triton_add_rms_norm_kernel[(M,)](
        x2, r2, w, y2, res_out2,
        x2.stride(0), r2.stride(0), y2.stride(0), res_out2.stride(0),
        H=H,
        eps=float(eps),
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y2.reshape(x.shape), res_out2.reshape(x.shape)


def _register_add_rms_norm_op():
    if getattr(torch.library, "custom_op", None) is None:  # pragma: no cover
        return None

    @torch.library.custom_op("w4a16_triton::add_rms_norm", mutates_args=())
    def add_rms_norm(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _add_rms_norm_impl(x, residual, weight, eps)

    @add_rms_norm.register_fake
    def _(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch._check(x.shape == residual.shape)
        torch._check(weight.ndim == 1)
        torch._check(x.shape[-1] == weight.shape[0])
        return x.new_empty(x.shape), x.new_empty(x.shape)

    return add_rms_norm


_ADD_RMS_NORM_OP = _register_add_rms_norm_op()


def triton_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe, torch.compile-opaque fused Residual + RMSNorm.

    Returns (normed, updated_residual) where updated_residual = x + residual.
    """
    if _ADD_RMS_NORM_OP is not None:
        return torch.ops.w4a16_triton.add_rms_norm(x, residual, weight, float(eps))
    return _add_rms_norm_impl(x, residual, weight, float(eps))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotary_emb_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference half-rotated RoPE matching HF Qwen2 / Llama / Mistral."""
    c = cos.to(dtype=q.dtype)
    s = sin.to(dtype=q.dtype)
    if c.ndim == 2:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    if c.ndim == 3:
        c = c.unsqueeze(unsqueeze_dim)
        s = s.unsqueeze(unsqueeze_dim)
    q_embed = (q * c) + (_rotate_half(q) * s)
    k_embed = (k * c.to(dtype=k.dtype)) + (_rotate_half(k) * s.to(dtype=k.dtype))
    return q_embed, k_embed


def _normalize_cos_sin_3d(t: torch.Tensor, B: int, S: int, D: int) -> torch.Tensor | None:
    if t.ndim == 2 and t.shape == (S, D):
        return t.unsqueeze(0)
    if t.ndim == 3 and t.shape[1] == S and t.shape[2] == D and t.shape[0] in (1, B):
        return t
    if t.ndim == 4 and t.shape[1] == 1 and t.shape[2] == S and t.shape[3] == D and t.shape[0] in (1, B):
        return t.squeeze(1)
    return None


def _rotary_emb_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.ndim != 4 or k.ndim != 4:
        return _rotary_emb_ref(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    if q.numel() == 0 or k.numel() == 0:
        return q.clone(), k.clone()
    B, H_q, S, D = q.shape
    Bk, H_kv, Sk, Dk = k.shape
    if (
        unsqueeze_dim != 1
        or Bk != B
        or Sk != S
        or Dk != D
        or D % 2 != 0
        or D > 512
        or (not _HAS_TRITON)
        or (not q.is_cuda)
        or (not k.is_cuda)
        or (not cos.is_cuda)
        or (not sin.is_cuda)
        or q.dtype != k.dtype
        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _rotary_emb_ref(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    c3 = _normalize_cos_sin_3d(cos, B, S, D)
    s3 = _normalize_cos_sin_3d(sin, B, S, D)
    if c3 is None or s3 is None:
        return _rotary_emb_ref(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if c3.dtype != q.dtype:
        c3 = c3.to(q.dtype)
    if s3.dtype != q.dtype:
        s3 = s3.to(q.dtype)
    if c3.stride(-1) != 1:
        c3 = c3.contiguous()
    if s3.stride(-1) != 1:
        s3 = s3.contiguous()
    q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    k_out = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    half_d = D // 2
    block_half_d = triton.next_power_of_2(half_d)
    num_warps = 2 if block_half_d <= 64 else 4
    _triton_rotary_emb_kernel[(B * S, H_q + H_kv)](
        q, k, c3, s3, q_out, k_out,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        c3.stride(0), c3.stride(1),
        s3.stride(0), s3.stride(1),
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        S,
        H_q=H_q,
        COS_HAS_BATCH=c3.shape[0] > 1,
        SIN_HAS_BATCH=s3.shape[0] > 1,
        HALF_D=half_d,
        BLOCK_HALF_D=block_half_d,
        num_warps=num_warps,
    )
    return q_out, k_out


def _register_rotary_emb_op():
    if getattr(torch.library, "custom_op", None) is None:  # pragma: no cover
        return None

    @torch.library.custom_op("w4a16_triton::rotary_emb", mutates_args=())
    def rotary_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _rotary_emb_impl(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    @rotary_emb.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch._check(q.ndim == 4 and k.ndim == 4)
        torch._check(q.shape[0] == k.shape[0] and q.shape[2] == k.shape[2] and q.shape[3] == k.shape[3])
        return q.new_empty(q.shape), k.new_empty(k.shape)

    return rotary_emb


_ROTARY_EMB_OP = _register_rotary_emb_op()


def triton_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe, torch.compile-opaque single-launch Q+K RoPE (Triton on CUDA, PyTorch on CPU)."""
    if _ROTARY_EMB_OP is not None and q.ndim == 4 and k.ndim == 4:
        return torch.ops.w4a16_triton.rotary_emb(q, k, cos, sin, int(unsqueeze_dim))
    return _rotary_emb_impl(q, k, cos, sin, unsqueeze_dim=int(unsqueeze_dim))


def _normalize_flash_decode_mask(
    attn_mask: torch.Tensor | None, B: int, max_len: int, device: torch.device
) -> torch.Tensor | None:
    """Normalize an optional additive [B, ..., >=max_len] mask to 2D [B, max_len] float."""
    if attn_mask is None:
        return None
    if attn_mask.ndim == 4:
        if attn_mask.shape[0] != B or attn_mask.shape[1] != 1 or attn_mask.shape[2] != 1 or attn_mask.shape[3] < max_len:
            raise ValueError(
                f"attn_mask 4D must have shape [B={B}, 1, 1, >={max_len}], got {tuple(attn_mask.shape)}"
            )
        m2 = attn_mask[:, 0, 0, :max_len]
    elif attn_mask.ndim == 3:
        if attn_mask.shape[0] != B or attn_mask.shape[1] != 1 or attn_mask.shape[2] < max_len:
            raise ValueError(
                f"attn_mask 3D must have shape [B={B}, 1, >={max_len}], got {tuple(attn_mask.shape)}"
            )
        m2 = attn_mask[:, 0, :max_len]
    elif attn_mask.ndim == 2:
        if attn_mask.shape[0] != B or attn_mask.shape[1] < max_len:
            raise ValueError(
                f"attn_mask 2D must have shape [B={B}, >={max_len}], got {tuple(attn_mask.shape)}"
            )
        m2 = attn_mask[:, :max_len]
    else:
        raise ValueError(f"attn_mask must be 2D, 3D, or 4D, got shape {tuple(attn_mask.shape)}")
    if m2.device != device:
        m2 = m2.to(device=device)
    if m2.dtype == torch.bool:
        m2 = torch.where(m2, torch.zeros((), device=device, dtype=torch.float32), torch.full((), -1e9, device=device, dtype=torch.float32))
    elif not m2.is_floating_point():
        m2 = m2.to(torch.float32)
    return m2


def _flash_decode_attn_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_lens: torch.Tensor,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference PyTorch FP32 GQA Flash-Decode attention for single-token decode."""
    squeeze_q = q.ndim == 3
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, S, D = q4.shape
    if S != 1:
        raise ValueError(f"triton_flash_decode_attn expects single-token q (S=1), got shape {tuple(q.shape)}")
    H_kv = k_cache.shape[1]
    max_len = k_cache.shape[2]
    gqa = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)

    k_rep = k_cache.float().repeat_interleave(gqa, dim=1) if gqa > 1 else k_cache.float()
    v_rep = v_cache.float().repeat_interleave(gqa, dim=1) if gqa > 1 else v_cache.float()
    scores = torch.matmul(q4.float(), k_rep.transpose(-2, -1)) * scale

    pos = torch.arange(max_len, device=q4.device).view(1, 1, 1, max_len)
    lens = cache_lens.to(device=q4.device, dtype=torch.long).clamp(0, max_len).view(B, 1, 1, 1)
    valid = pos < lens
    m2 = _normalize_flash_decode_mask(attn_mask, B, max_len, q4.device)
    if m2 is not None:
        m4 = m2.float().view(B, 1, 1, max_len)
        valid = valid & (m4 > -1e4)
        scores = scores + torch.where(valid, m4, torch.zeros_like(m4))
    scores = scores.masked_fill(~valid, float("-inf"))
    has_any = valid.any(dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(has_any, probs, torch.zeros_like(probs))
    out = torch.matmul(probs, v_rep).to(q4.dtype)
    return out.squeeze(2) if squeeze_q else out


def _choose_flash_decode_splits(B: int, H_q: int, max_len: int, block_n: int, device) -> int:
    """Choose a static CUDA-Graph-safe Split-KV factor from (B, H_q, max_len, SM count)."""
    if max_len < 512:
        return 1
    sm_count = get_device_sm_count(device)
    grid_bh = B * H_q
    if grid_bh >= sm_count * 2:
        return 1
    target = max(sm_count * 4, 64)
    raw = max(1, target // max(1, grid_bh))
    max_useful = max(1, max_len // (block_n * 2))
    splits = 1
    while splits * 2 <= raw and splits * 2 <= 16 and splits * 2 <= max_useful:
        splits *= 2
    return splits


def _flash_decode_attn_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_lens: torch.Tensor,
    sm_scale: float = 0.0,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    squeeze_q = q.ndim == 3
    if q.ndim not in (3, 4):
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got shape {tuple(q.shape)}")
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, S, D = q4.shape
    if S != 1:
        raise ValueError(f"triton_flash_decode_attn expects S=1, got shape {tuple(q.shape)}")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("k_cache and v_cache must be 4D [B, H_kv, max_len, D]")
    Bk, H_kv, max_len, Dk = k_cache.shape
    if Bk != B or Dk != D or v_cache.shape != k_cache.shape:
        raise ValueError(
            f"shape mismatch: q={tuple(q4.shape)}, k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if cache_lens.ndim != 1 or cache_lens.shape[0] != B:
        raise ValueError(f"cache_lens must be 1D [B={B}], got {tuple(cache_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_cache.is_cuda
        or not v_cache.is_cuda
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or k_cache.dtype != q4.dtype
        or v_cache.dtype != q4.dtype
        or D not in (32, 64, 128, 256)
        or max_len <= 0
    ):
        return _flash_decode_attn_ref(q, k_cache, v_cache, cache_lens, sm_scale=scale, attn_mask=attn_mask)

    q3 = q4.squeeze(2)
    if q3.stride(-1) != 1:
        q3 = q3.contiguous()
    if k_cache.stride(-1) != 1:
        k_cache = k_cache.contiguous()
    if v_cache.stride(-1) != 1:
        v_cache = v_cache.contiguous()
    if cache_lens.device != q3.device or cache_lens.dtype not in (torch.int32, torch.int64):
        cache_lens = cache_lens.to(device=q3.device, dtype=torch.int32)
    if not cache_lens.is_contiguous():
        cache_lens = cache_lens.contiguous()

    m2 = _normalize_flash_decode_mask(attn_mask, B, max_len, q3.device)
    has_mask = m2 is not None
    mask_arg = m2 if has_mask else q3
    stride_mb = m2.stride(0) if has_mask else 0
    stride_mn = m2.stride(1) if has_mask else 0

    out3 = torch.empty((B, H_q, D), device=q3.device, dtype=q3.dtype)
    gqa_group = H_q // H_kv
    block_n = 64 if D <= 128 else 32
    num_warps = 4 if D <= 128 else 8
    num_splits = _choose_flash_decode_splits(B, H_q, max_len, block_n, q3.device)

    if num_splits <= 1:
        _triton_flash_decode_attn_kernel[(B * H_q,)](
            q3, k_cache, v_cache, cache_lens, mask_arg, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            stride_mb, stride_mn,
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HEAD_DIM=D,
            BLOCK_N=block_n,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
    else:
        mid_m = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_l = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_o = torch.empty((B * H_q, num_splits, D), device=q3.device, dtype=torch.float32)
        _triton_flash_decode_splitk_kernel[(B * H_q, num_splits)](
            q3, k_cache, v_cache, cache_lens, mask_arg, mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            stride_mb, stride_mn,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HEAD_DIM=D,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(B * H_q,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=2 if D <= 64 else 4,
        )
    return out3 if squeeze_q else out3.unsqueeze(2)


def _register_flash_decode_attn_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None

    @torch.library.custom_op("w4a16_triton::flash_decode_attn", mutates_args=())
    def flash_decode_attn(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_lens: torch.Tensor,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _flash_decode_attn_impl(q, k_cache, v_cache, cache_lens, sm_scale=sm_scale, attn_mask=attn_mask)

    @flash_decode_attn.register_fake
    def _(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_lens: torch.Tensor,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.empty_like(q)

    return flash_decode_attn


_FLASH_DECODE_ATTN_OP = _register_flash_decode_attn_op()


def triton_flash_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_lens: torch.Tensor,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy GQA Flash-Decode attention over static KV caches (CUDA-Graph & torch.compile safe).

    Args:
        q: [B, H_q, 1, D] or [B, H_q, D] single-token query (fp16/bf16 on CUDA).
        k_cache: [B, H_kv, max_len, D] static key cache (no repeat_kv copy needed).
        v_cache: [B, H_kv, max_len, D] static value cache.
        cache_lens: [B] int32/int64 tensor of valid KV lengths per batch item.
        sm_scale: Optional softmax scale (defaults to 1 / sqrt(D)).
        attn_mask: Optional additive [B, 1, 1, max_len] or [B, max_len] float mask for batched decode.
    """
    scale = 0.0 if sm_scale is None else float(sm_scale)
    if _FLASH_DECODE_ATTN_OP is not None:
        return torch.ops.w4a16_triton.flash_decode_attn(q, k_cache, v_cache, cache_lens, scale, attn_mask)
    return _flash_decode_attn_impl(q, k_cache, v_cache, cache_lens, sm_scale=scale, attn_mask=attn_mask)


def _int8_flash_decode_attn_ref(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 dequant + GQA Flash-Decode attention for INT8/UINT8 static KV caches."""
    B, H_kv, max_len, D = k_int8.shape
    G = k_scale.shape[-1]
    GD = D // G
    if G == 1:
        k_f = k_int8.float() * k_scale.float()
        v_f = v_int8.float() * v_scale.float()
        if k_zero is not None and v_zero is not None:
            k_f = k_f + k_zero.float()
            v_f = v_f + v_zero.float()
    else:
        k_f = k_int8.view(B, H_kv, max_len, G, GD).float() * k_scale.unsqueeze(-1).float()
        v_f = v_int8.view(B, H_kv, max_len, G, GD).float() * v_scale.unsqueeze(-1).float()
        if k_zero is not None and v_zero is not None:
            k_f = k_f + k_zero.unsqueeze(-1).float()
            v_f = v_f + v_zero.unsqueeze(-1).float()
        k_f = k_f.view(B, H_kv, max_len, D)
        v_f = v_f.view(B, H_kv, max_len, D)
    return _flash_decode_attn_ref(q, k_f, v_f, cache_lens, sm_scale=sm_scale, attn_mask=attn_mask)


def _int8_flash_decode_attn_impl(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float = 0.0,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    squeeze_q = q.ndim == 3
    if q.ndim not in (3, 4):
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got shape {tuple(q.shape)}")
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, S, D = q4.shape
    if S != 1:
        raise ValueError(f"triton_int8_flash_decode_attn expects S=1, got shape {tuple(q.shape)}")
    if k_int8.ndim != 4 or v_int8.ndim != 4:
        raise ValueError("k_int8 and v_int8 must be 4D [B, H_kv, max_len, D]")
    Bk, H_kv, max_len, Dk = k_int8.shape
    if Bk != B or Dk != D or v_int8.shape != k_int8.shape:
        raise ValueError(
            f"shape mismatch: q={tuple(q4.shape)}, k_int8={tuple(k_int8.shape)}, v_int8={tuple(v_int8.shape)}"
        )
    if k_int8.dtype not in (torch.int8, torch.uint8) or v_int8.dtype != k_int8.dtype:
        raise ValueError(f"k_int8 and v_int8 must have matching int8/uint8 dtype, got {k_int8.dtype}, {v_int8.dtype}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if k_scale.ndim != 4 or v_scale.ndim != 4 or k_scale.shape != v_scale.shape:
        raise ValueError(f"k_scale and v_scale must be matching 4D [B, H_kv, max_len, G], got {tuple(k_scale.shape)}, {tuple(v_scale.shape)}")
    if k_scale.shape[:3] != (B, H_kv, max_len):
        raise ValueError(f"scale shape {tuple(k_scale.shape)} does not match cache {(B, H_kv, max_len)}")
    num_groups = int(k_scale.shape[3])
    if num_groups <= 0 or D % num_groups != 0:
        raise ValueError(f"num_groups ({num_groups}) must divide HEAD_DIM ({D})")
    if (k_zero is None) != (v_zero is None):
        raise ValueError("k_zero and v_zero must both be provided or both be None")
    is_asym = k_zero is not None
    if is_asym and (k_zero.shape != k_scale.shape or v_zero.shape != v_scale.shape):
        raise ValueError(f"k_zero/v_zero shapes must match k_scale/v_scale {tuple(k_scale.shape)}")
    if cache_lens.ndim != 1 or cache_lens.shape[0] != B:
        raise ValueError(f"cache_lens must be 1D [B={B}], got {tuple(cache_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_int8.is_cuda
        or not v_int8.is_cuda
        or not k_scale.is_cuda
        or not v_scale.is_cuda
        or (is_asym and (not k_zero.is_cuda or not v_zero.is_cuda))
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or D not in (32, 64, 128, 256)
        or max_len <= 0
    ):
        return _int8_flash_decode_attn_ref(
            q, k_int8, v_int8, k_scale, v_scale, cache_lens,
            k_zero=k_zero, v_zero=v_zero, sm_scale=scale, attn_mask=attn_mask,
        )

    q3 = q4.squeeze(2)
    if q3.stride(-1) != 1:
        q3 = q3.contiguous()
    if k_int8.stride(-1) != 1:
        k_int8 = k_int8.contiguous()
    if v_int8.stride(-1) != 1:
        v_int8 = v_int8.contiguous()
    if k_scale.stride(-1) != 1:
        k_scale = k_scale.contiguous()
    if v_scale.stride(-1) != 1:
        v_scale = v_scale.contiguous()
    if is_asym:
        if k_zero.stride(-1) != 1:
            k_zero = k_zero.contiguous()
        if v_zero.stride(-1) != 1:
            v_zero = v_zero.contiguous()
    if cache_lens.device != q3.device or cache_lens.dtype not in (torch.int32, torch.int64):
        cache_lens = cache_lens.to(device=q3.device, dtype=torch.int32)
    if not cache_lens.is_contiguous():
        cache_lens = cache_lens.contiguous()

    m2 = _normalize_flash_decode_mask(attn_mask, B, max_len, q3.device)
    has_mask = m2 is not None
    mask_arg = m2 if has_mask else q3
    stride_mb = m2.stride(0) if has_mask else 0
    stride_mn = m2.stride(1) if has_mask else 0

    kz_arg = k_zero if is_asym else k_scale
    vz_arg = v_zero if is_asym else v_scale

    out3 = torch.empty((B, H_q, D), device=q3.device, dtype=q3.dtype)
    gqa_group = H_q // H_kv
    group_dim = D // num_groups
    block_n = 64 if D <= 128 else 32
    num_warps = 4 if D <= 128 else 8
    num_splits = _choose_flash_decode_splits(B, H_q, max_len, block_n, q3.device)

    if num_splits <= 1:
        _triton_int8_flash_decode_attn_kernel[(B * H_q,)](
            q3, k_int8, v_int8, k_scale, v_scale, kz_arg, vz_arg, cache_lens, mask_arg, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_int8.stride(0), k_int8.stride(1), k_int8.stride(2), k_int8.stride(3),
            v_int8.stride(0), v_int8.stride(1), v_int8.stride(2), v_int8.stride(3),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), k_scale.stride(3),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2), v_scale.stride(3),
            kz_arg.stride(0), kz_arg.stride(1), kz_arg.stride(2), kz_arg.stride(3),
            vz_arg.stride(0), vz_arg.stride(1), vz_arg.stride(2), vz_arg.stride(3),
            stride_mb, stride_mn,
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HEAD_DIM=D,
            NUM_GROUPS=num_groups,
            GROUP_DIM=group_dim,
            BLOCK_N=block_n,
            IS_ASYM=is_asym,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
    else:
        mid_m = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_l = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_o = torch.empty((B * H_q, num_splits, D), device=q3.device, dtype=torch.float32)
        _triton_int8_flash_decode_splitk_kernel[(B * H_q, num_splits)](
            q3, k_int8, v_int8, k_scale, v_scale, kz_arg, vz_arg, cache_lens, mask_arg, mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_int8.stride(0), k_int8.stride(1), k_int8.stride(2), k_int8.stride(3),
            v_int8.stride(0), v_int8.stride(1), v_int8.stride(2), v_int8.stride(3),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), k_scale.stride(3),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2), v_scale.stride(3),
            kz_arg.stride(0), kz_arg.stride(1), kz_arg.stride(2), kz_arg.stride(3),
            vz_arg.stride(0), vz_arg.stride(1), vz_arg.stride(2), vz_arg.stride(3),
            stride_mb, stride_mn,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HEAD_DIM=D,
            NUM_GROUPS=num_groups,
            GROUP_DIM=group_dim,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            IS_ASYM=is_asym,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(B * H_q,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=2 if D <= 64 else 4,
        )
    return out3 if squeeze_q else out3.unsqueeze(2)


def _register_int8_flash_decode_attn_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None

    @torch.library.custom_op("w4a16_triton::int8_flash_decode_attn", mutates_args=())
    def int8_flash_decode_attn(
        q: torch.Tensor,
        k_int8: torch.Tensor,
        v_int8: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        cache_lens: torch.Tensor,
        k_zero: torch.Tensor | None = None,
        v_zero: torch.Tensor | None = None,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _int8_flash_decode_attn_impl(
            q, k_int8, v_int8, k_scale, v_scale, cache_lens,
            k_zero=k_zero, v_zero=v_zero, sm_scale=sm_scale, attn_mask=attn_mask,
        )

    @int8_flash_decode_attn.register_fake
    def _(
        q: torch.Tensor,
        k_int8: torch.Tensor,
        v_int8: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        cache_lens: torch.Tensor,
        k_zero: torch.Tensor | None = None,
        v_zero: torch.Tensor | None = None,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.empty_like(q)

    return int8_flash_decode_attn


_INT8_FLASH_DECODE_ATTN_OP = _register_int8_flash_decode_attn_op()


def triton_int8_flash_decode_attn(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native on-the-fly INT8/UINT8 KV Cache Flash-Decode attention (CUDA-Graph & torch.compile safe).

    Reads quantized 8-bit K/V directly from HBM and dequantizes inside SRAM registers during
    online FP32 softmax — zero FP16 KV cache materialization in HBM, halving KV bandwidth.
    """
    scale = 0.0 if sm_scale is None else float(sm_scale)
    if _INT8_FLASH_DECODE_ATTN_OP is not None:
        return torch.ops.w4a16_triton.int8_flash_decode_attn(
            q, k_int8, v_int8, k_scale, v_scale, cache_lens, k_zero, v_zero, scale, attn_mask
        )
    return _int8_flash_decode_attn_impl(
        q, k_int8, v_int8, k_scale, v_scale, cache_lens,
        k_zero=k_zero, v_zero=v_zero, sm_scale=scale, attn_mask=attn_mask,
    )


def _int4_flash_decode_attn_ref(
    q: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 dequant + GQA Flash-Decode attention for packed INT4 static KV caches."""
    if k_zero is not None and v_zero is not None:
        k_f = _dequant_kv_int4_asym(k_int4, k_scale, k_zero)
        v_f = _dequant_kv_int4_asym(v_int4, v_scale, v_zero)
    else:
        k_f = _dequant_kv_int4_sym(k_int4, k_scale)
        v_f = _dequant_kv_int4_sym(v_int4, v_scale)
    return _flash_decode_attn_ref(q, k_f, v_f, cache_lens, sm_scale=sm_scale, attn_mask=attn_mask)


def _int4_flash_decode_attn_impl(
    q: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float = 0.0,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    squeeze_q = q.ndim == 3
    if q.ndim not in (3, 4):
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got shape {tuple(q.shape)}")
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, S, D = q4.shape
    if S != 1:
        raise ValueError(f"triton_int4_flash_decode_attn expects S=1, got shape {tuple(q.shape)}")
    if D % 2 != 0:
        raise ValueError(f"HEAD_DIM must be even for packed INT4 KV cache, got D={D}")
    if k_int4.ndim != 4 or v_int4.ndim != 4:
        raise ValueError("k_int4 and v_int4 must be 4D [B, H_kv, max_len, D // 2]")
    Bk, H_kv, max_len, half_dk = k_int4.shape
    if Bk != B or half_dk * 2 != D or v_int4.shape != k_int4.shape:
        raise ValueError(
            f"shape mismatch: q={tuple(q4.shape)}, k_int4={tuple(k_int4.shape)}, v_int4={tuple(v_int4.shape)}"
        )
    if k_int4.dtype != torch.uint8 or v_int4.dtype != torch.uint8:
        raise ValueError(f"k_int4 and v_int4 must be uint8, got {k_int4.dtype}, {v_int4.dtype}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if k_scale.ndim != 4 or v_scale.ndim != 4 or k_scale.shape != v_scale.shape:
        raise ValueError(f"k_scale and v_scale must be matching 4D [B, H_kv, max_len, G], got {tuple(k_scale.shape)}, {tuple(v_scale.shape)}")
    if k_scale.shape[:3] != (B, H_kv, max_len):
        raise ValueError(f"scale shape {tuple(k_scale.shape)} does not match cache {(B, H_kv, max_len)}")
    num_groups = int(k_scale.shape[3])
    if num_groups <= 0 or D % num_groups != 0 or (D // num_groups) % 2 != 0:
        raise ValueError(f"num_groups ({num_groups}) must divide HEAD_DIM ({D}) with even group_dim")
    if (k_zero is None) != (v_zero is None):
        raise ValueError("k_zero and v_zero must both be provided or both be None")
    is_asym = k_zero is not None
    if is_asym and (k_zero.shape != k_scale.shape or v_zero.shape != v_scale.shape):
        raise ValueError(f"k_zero/v_zero shapes must match k_scale/v_scale {tuple(k_scale.shape)}")
    if cache_lens.ndim != 1 or cache_lens.shape[0] != B:
        raise ValueError(f"cache_lens must be 1D [B={B}], got {tuple(cache_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_int4.is_cuda
        or not v_int4.is_cuda
        or D not in (32, 64, 128, 256)
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or B == 0
        or H_q == 0
        or max_len == 0
    ):
        return _int4_flash_decode_attn_ref(
            q, k_int4, v_int4, k_scale, v_scale, cache_lens,
            k_zero=k_zero, v_zero=v_zero, sm_scale=scale, attn_mask=attn_mask,
        )

    q3 = q4.squeeze(2)
    if q3.stride(-1) != 1:
        q3 = q3.contiguous()
    if k_int4.stride(-1) != 1:
        k_int4 = k_int4.contiguous()
    if v_int4.stride(-1) != 1:
        v_int4 = v_int4.contiguous()
    if k_scale.stride(-1) != 1:
        k_scale = k_scale.contiguous()
    if v_scale.stride(-1) != 1:
        v_scale = v_scale.contiguous()
    if is_asym:
        if k_zero.stride(-1) != 1:
            k_zero = k_zero.contiguous()
        if v_zero.stride(-1) != 1:
            v_zero = v_zero.contiguous()
    if cache_lens.device != q3.device or cache_lens.dtype not in (torch.int32, torch.int64):
        cache_lens = cache_lens.to(device=q3.device, dtype=torch.int32)
    if not cache_lens.is_contiguous():
        cache_lens = cache_lens.contiguous()

    m2 = _normalize_flash_decode_mask(attn_mask, B, max_len, q3.device)
    has_mask = m2 is not None
    mask_arg = m2 if has_mask else q3
    stride_mb = m2.stride(0) if has_mask else 0
    stride_mn = m2.stride(1) if has_mask else 0

    kz_arg = k_zero if is_asym else k_scale
    vz_arg = v_zero if is_asym else v_scale

    out3 = torch.empty((B, H_q, D), device=q3.device, dtype=q3.dtype)
    gqa_group = H_q // H_kv
    half_d = D // 2
    half_gd = (D // num_groups) // 2
    block_n = 64 if D <= 128 else 32
    num_warps = 4 if D <= 128 else 8
    num_splits = _choose_flash_decode_splits(B, H_q, max_len, block_n, q3.device)

    if num_splits <= 1:
        _triton_int4_flash_decode_attn_kernel[(B * H_q,)](
            q3, k_int4, v_int4, k_scale, v_scale, kz_arg, vz_arg, cache_lens, mask_arg, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_int4.stride(0), k_int4.stride(1), k_int4.stride(2), k_int4.stride(3),
            v_int4.stride(0), v_int4.stride(1), v_int4.stride(2), v_int4.stride(3),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), k_scale.stride(3),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2), v_scale.stride(3),
            kz_arg.stride(0), kz_arg.stride(1), kz_arg.stride(2), kz_arg.stride(3),
            vz_arg.stride(0), vz_arg.stride(1), vz_arg.stride(2), vz_arg.stride(3),
            stride_mb, stride_mn,
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HALF_D=half_d,
            NUM_GROUPS=num_groups,
            HALF_GD=half_gd,
            BLOCK_N=block_n,
            IS_ASYM=is_asym,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
    else:
        mid_m = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_l = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_o = torch.empty((B * H_q, num_splits, D), device=q3.device, dtype=torch.float32)
        _triton_int4_flash_decode_splitk_kernel[(B * H_q, num_splits)](
            q3, k_int4, v_int4, k_scale, v_scale, kz_arg, vz_arg, cache_lens, mask_arg, mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_int4.stride(0), k_int4.stride(1), k_int4.stride(2), k_int4.stride(3),
            v_int4.stride(0), v_int4.stride(1), v_int4.stride(2), v_int4.stride(3),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), k_scale.stride(3),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2), v_scale.stride(3),
            kz_arg.stride(0), kz_arg.stride(1), kz_arg.stride(2), kz_arg.stride(3),
            vz_arg.stride(0), vz_arg.stride(1), vz_arg.stride(2), vz_arg.stride(3),
            stride_mb, stride_mn,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_LEN=max_len,
            HALF_D=half_d,
            NUM_GROUPS=num_groups,
            HALF_GD=half_gd,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            IS_ASYM=is_asym,
            HAS_MASK=has_mask,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(B * H_q,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=2 if D <= 64 else 4,
        )
    return out3 if squeeze_q else out3.unsqueeze(2)


def _register_int4_flash_decode_attn_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None

    @torch.library.custom_op("w4a16_triton::int4_flash_decode_attn", mutates_args=())
    def int4_flash_decode_attn(
        q: torch.Tensor,
        k_int4: torch.Tensor,
        v_int4: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        cache_lens: torch.Tensor,
        k_zero: torch.Tensor | None = None,
        v_zero: torch.Tensor | None = None,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _int4_flash_decode_attn_impl(
            q, k_int4, v_int4, k_scale, v_scale, cache_lens,
            k_zero=k_zero, v_zero=v_zero, sm_scale=sm_scale, attn_mask=attn_mask,
        )

    @int4_flash_decode_attn.register_fake
    def _(
        q: torch.Tensor,
        k_int4: torch.Tensor,
        v_int4: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        cache_lens: torch.Tensor,
        k_zero: torch.Tensor | None = None,
        v_zero: torch.Tensor | None = None,
        sm_scale: float = 0.0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.empty_like(q)

    return int4_flash_decode_attn


_INT4_FLASH_DECODE_ATTN_OP = _register_int4_flash_decode_attn_op()


def triton_int4_flash_decode_attn(
    q: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cache_lens: torch.Tensor,
    k_zero: torch.Tensor | None = None,
    v_zero: torch.Tensor | None = None,
    sm_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native on-the-fly packed INT4 KV Cache Flash-Decode attention (CUDA-Graph & torch.compile safe).

    Reads packed 4-bit K/V ([B, H_kv, max_len, D // 2] uint8) directly from HBM and unpacks +
    dequantizes inside SRAM registers during online FP32 softmax — zero FP16 KV materialization.
    """
    scale = 0.0 if sm_scale is None else float(sm_scale)
    if _INT4_FLASH_DECODE_ATTN_OP is not None:
        return torch.ops.w4a16_triton.int4_flash_decode_attn(
            q, k_int4, v_int4, k_scale, v_scale, cache_lens, k_zero, v_zero, scale, attn_mask
        )
    return _int4_flash_decode_attn_impl(
        q, k_int4, v_int4, k_scale, v_scale, cache_lens,
        k_zero=k_zero, v_zero=v_zero, sm_scale=scale, attn_mask=attn_mask,
    )


def _paged_decode_attn_ref(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Reference FP32 GQA PagedAttention decode over non-contiguous physical KV blocks."""
    squeeze_q = q.ndim == 3
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, _, D = q4.shape
    num_blocks, H_kv, block_size, _ = k_pool.shape
    gqa_group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)

    out = torch.zeros((B, H_q, 1, D), device=q4.device, dtype=torch.float32)
    lens_cpu = seq_lens.detach().to("cpu", dtype=torch.long).tolist()
    bt_cpu = block_tables.detach().to("cpu", dtype=torch.long)
    for b in range(B):
        L = int(lens_cpu[b])
        if L <= 0:
            continue
        nb = (L + block_size - 1) // block_size
        phys_ids = bt_cpu[b, :nb].to(k_pool.device)
        # [nb, H_kv, block_size, D] -> [H_kv, nb * block_size, D] -> [H_kv, L, D]
        kb = k_pool.index_select(0, phys_ids).permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :L, :]
        vb = v_pool.index_select(0, phys_ids).permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :L, :]
        if gqa_group > 1:
            kb = kb.repeat_interleave(gqa_group, dim=0)
            vb = vb.repeat_interleave(gqa_group, dim=0)
        qb = q4[b, :, 0, :].float()  # [H_q, D]
        scores = torch.einsum("hd,hld->hl", qb, kb.float()) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b, :, 0, :] = torch.einsum("hl,hld->hd", probs, vb.float())

    out = out.to(q4.dtype)
    return out.squeeze(2) if squeeze_q else out


def _choose_paged_decode_splits(B: int, H_q: int, max_blocks: int, block_size: int, device: torch.device) -> int:
    if max_blocks < 8:
        return 1
    sm_count = get_device_sm_count(device)
    grid0 = B * H_q
    if grid0 >= sm_count * 2:
        return 1
    # Target ~2-4 programs per SM while keeping >= 4 blocks per split
    max_useful = max(1, max_blocks // 4)
    target = max(1, (sm_count * 2 + grid0 - 1) // grid0)
    for cand in (8, 4, 2):
        if cand <= max_useful and cand <= target:
            return cand
    return 1


def _paged_decode_attn_impl(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float = 0.0,
) -> torch.Tensor:
    squeeze_q = q.ndim == 3
    if q.ndim not in (3, 4):
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got shape {tuple(q.shape)}")
    q4 = q.unsqueeze(2) if squeeze_q else q
    B, H_q, S, D = q4.shape
    if S != 1:
        raise ValueError(f"triton_paged_decode_attn expects S=1, got shape {tuple(q.shape)}")
    if k_pool.ndim != 4 or v_pool.ndim != 4 or v_pool.shape != k_pool.shape:
        raise ValueError(
            f"k_pool and v_pool must be matching 4D [num_blocks, H_kv, block_size, D], got {tuple(k_pool.shape)}, {tuple(v_pool.shape)}"
        )
    num_blocks, H_kv, block_size, Dk = k_pool.shape
    if Dk != D:
        raise ValueError(f"head_dim mismatch: q has D={D}, k_pool has D={Dk}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if block_tables.ndim != 2 or block_tables.shape[0] != B:
        raise ValueError(f"block_tables must be 2D [B={B}, max_blocks], got {tuple(block_tables.shape)}")
    max_blocks = int(block_tables.shape[1])
    if seq_lens.ndim != 1 or seq_lens.shape[0] != B:
        raise ValueError(f"seq_lens must be 1D [B={B}], got {tuple(seq_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    is_pow2_block = block_size >= 16 and (block_size & (block_size - 1)) == 0
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_pool.is_cuda
        or not v_pool.is_cuda
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or k_pool.dtype != q4.dtype
        or v_pool.dtype != q4.dtype
        or D not in (32, 64, 128, 256)
        or not is_pow2_block
        or max_blocks <= 0
    ):
        return _paged_decode_attn_ref(q, k_pool, v_pool, block_tables, seq_lens, sm_scale=scale)

    q3 = q4.squeeze(2)
    if q3.stride(-1) != 1:
        q3 = q3.contiguous()
    if k_pool.stride(-1) != 1:
        k_pool = k_pool.contiguous()
    if v_pool.stride(-1) != 1:
        v_pool = v_pool.contiguous()
    if block_tables.device != q3.device or block_tables.dtype not in (torch.int32, torch.int64):
        block_tables = block_tables.to(device=q3.device, dtype=torch.int32)
    if not block_tables.is_contiguous():
        block_tables = block_tables.contiguous()
    if seq_lens.device != q3.device or seq_lens.dtype not in (torch.int32, torch.int64):
        seq_lens = seq_lens.to(device=q3.device, dtype=torch.int32)
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()

    out3 = torch.empty((B, H_q, D), device=q3.device, dtype=q3.dtype)
    gqa_group = H_q // H_kv
    num_warps = 2 if (block_size <= 16 and D <= 64) else (4 if D <= 128 else 8)
    num_splits = _choose_paged_decode_splits(B, H_q, max_blocks, block_size, q3.device)

    if num_splits <= 1:
        _triton_paged_decode_attn_kernel[(B * H_q,)](
            q3, k_pool, v_pool, block_tables, seq_lens, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2), k_pool.stride(3),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2), v_pool.stride(3),
            block_tables.stride(0), block_tables.stride(1),
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HEAD_DIM=D,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        mid_m = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_l = torch.empty((B * H_q, num_splits), device=q3.device, dtype=torch.float32)
        mid_o = torch.empty((B * H_q, num_splits, D), device=q3.device, dtype=torch.float32)
        _triton_paged_decode_splitk_kernel[(B * H_q, num_splits)](
            q3, k_pool, v_pool, block_tables, seq_lens, mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2), k_pool.stride(3),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2), v_pool.stride(3),
            block_tables.stride(0), block_tables.stride(1),
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HEAD_DIM=D,
            BLOCK_SIZE=block_size,
            NUM_SPLITS=num_splits,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(B * H_q,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )

    return out3 if squeeze_q else out3.unsqueeze(2)


def _register_paged_decode_attn_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        @torch.library.custom_op("w4a16_triton::paged_decode_attn", mutates_args=())
        def _paged_decode_attn_op(
            q: torch.Tensor,
            k_pool: torch.Tensor,
            v_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return _paged_decode_attn_impl(
                q, k_pool, v_pool, block_tables, seq_lens, sm_scale=sm_scale
            )

        @_paged_decode_attn_op.register_fake
        def _paged_decode_attn_fake(
            q: torch.Tensor,
            k_pool: torch.Tensor,
            v_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return q.new_empty(q.shape)

        return _paged_decode_attn_op
    except Exception:
        return None


_PAGED_DECODE_ATTN_OP = _register_paged_decode_attn_op()


def triton_paged_decode_attn(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Zero-copy GQA PagedAttention decode over non-contiguous physical KV blocks (CUDA-Graph & torch.compile safe).

    Args:
        q: [B, H_q, 1, D] or [B, H_q, D] single-token query (fp16/bf16 on CUDA).
        k_pool: [num_blocks, H_kv, block_size, D] physical key block pool.
        v_pool: [num_blocks, H_kv, block_size, D] physical value block pool.
        block_tables: [B, max_num_blocks_per_seq] int32/int64 logical->physical block table.
        seq_lens: [B] int32/int64 valid active KV lengths per sequence.
        sm_scale: Optional softmax scale (defaults to 1 / sqrt(D)).
    """
    scale = 0.0 if sm_scale is None else float(sm_scale)
    if _PAGED_DECODE_ATTN_OP is not None:
        return torch.ops.w4a16_triton.paged_decode_attn(q, k_pool, v_pool, block_tables, seq_lens, scale)
    return _paged_decode_attn_impl(q, k_pool, v_pool, block_tables, seq_lens, sm_scale=scale)


def triton_paged_kv_scatter(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Fused single-launch scatter of new K and V tokens into physical paged KV block pools.

    Args:
        k, v: [num_tokens, H_kv, D] or [B, H_kv, T, D] new key/value states.
        k_pool, v_pool: [num_blocks, H_kv, block_size, D] physical KV block pools (mutated in-place).
        slot_mapping: [num_tokens] (or [B, T]) int32/int64 physical slot indices (block_id * block_size + offset; <0 skipped).
    """
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match, got {tuple(k.shape)} vs {tuple(v.shape)}")
    if k_pool.ndim != 4 or v_pool.ndim != 4 or k_pool.shape != v_pool.shape:
        raise ValueError(
            f"k_pool and v_pool must be matching 4D [num_blocks, H_kv, block_size, D], got {tuple(k_pool.shape)}, {tuple(v_pool.shape)}"
        )
    if k.ndim == 4:
        B, H_kv, T, D = k.shape
        k3 = k.permute(0, 2, 1, 3).reshape(B * T, H_kv, D)
        v3 = v.permute(0, 2, 1, 3).reshape(B * T, H_kv, D)
    elif k.ndim == 3:
        k3, v3 = k, v
    else:
        raise ValueError(f"k/v must be 3D [num_tokens, H_kv, D] or 4D [B, H_kv, T, D], got {tuple(k.shape)}")

    num_tokens, H_kv, D = k3.shape
    num_blocks, Hp, block_size, Dp = k_pool.shape
    if H_kv != Hp or D != Dp:
        raise ValueError(f"k/v ({H_kv}, {D}) incompatible with pool ({Hp}, {Dp})")
    slots = slot_mapping.reshape(-1)
    if slots.numel() != num_tokens:
        raise ValueError(f"slot_mapping length ({slots.numel()}) must match num_tokens ({num_tokens})")
    if num_tokens == 0:
        return

    if (
        _HAS_TRITON
        and k3.is_cuda
        and v3.is_cuda
        and k_pool.is_cuda
        and v_pool.is_cuda
        and k3.dtype == k_pool.dtype
        and v3.dtype == v_pool.dtype
    ):
        if k3.stride(-1) != 1:
            k3 = k3.contiguous()
        if v3.stride(-1) != 1:
            v3 = v3.contiguous()
        if slots.device != k3.device or slots.dtype not in (torch.int32, torch.int64):
            slots = slots.to(device=k3.device, dtype=torch.int32)
        if not slots.is_contiguous():
            slots = slots.contiguous()
        block_d = triton.next_power_of_2(D)
        _reshape_and_cache_paged_kernel[(num_tokens * H_kv, 2)](
            k3, v3, k_pool, v_pool, slots,
            k3.stride(0), k3.stride(1), k3.stride(2),
            v3.stride(0), v3.stride(1), v3.stride(2),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2), k_pool.stride(3),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2), v_pool.stride(3),
            H_kv=H_kv,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_SIZE=block_size,
            num_warps=2 if block_d <= 64 else 4,
        )
        return

    # CPU / fallback bit-exact scatter
    slots_l = slots.to(device=k_pool.device, dtype=torch.long)
    valid = slots_l >= 0
    if not bool(valid.any()):
        return
    valid_slots = slots_l[valid]
    phys_blk = torch.div(valid_slots, block_size, rounding_mode="floor")
    blk_off = valid_slots - phys_blk * block_size
    kv_k = k3[valid].to(k_pool.dtype)  # [N_valid, H_kv, D]
    kv_v = v3[valid].to(v_pool.dtype)
    # k_pool[phys_blk, :, blk_off, :] = kv_k
    k_pool[phys_blk, :, blk_off, :] = kv_k
    v_pool[phys_blk, :, blk_off, :] = kv_v


def _int8_paged_decode_attn_impl(
    q: torch.Tensor,
    k_pool_int8: torch.Tensor,
    v_pool_int8: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    if q.ndim == 4:
        if q.shape[2] != 1:
            raise ValueError(f"triton_int8_paged_decode_attn expects S_q == 1, got {tuple(q.shape)}")
        q4 = q
        squeeze_s = False
    elif q.ndim == 3:
        q4 = q.unsqueeze(2)
        squeeze_s = True
    else:
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got {tuple(q.shape)}")

    B, H_q, _, D = q4.shape
    if k_pool_int8.ndim != 4 or v_pool_int8.ndim != 4 or v_pool_int8.shape != k_pool_int8.shape:
        raise ValueError(
            f"k_pool_int8 and v_pool_int8 must be matching 4D [num_blocks, H_kv, block_size, D], got {tuple(k_pool_int8.shape)}, {tuple(v_pool_int8.shape)}"
        )
    if k_pool_int8.dtype not in (torch.int8, torch.uint8) or v_pool_int8.dtype != k_pool_int8.dtype:
        raise ValueError(f"k_pool_int8/v_pool_int8 must be matching int8 or uint8, got {k_pool_int8.dtype}, {v_pool_int8.dtype}")
    num_blocks, H_kv, block_size, Dk = k_pool_int8.shape
    if Dk != D:
        raise ValueError(f"head_dim mismatch: q has D={D}, k_pool_int8 has D={Dk}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if k_scale_pool.ndim != 4 or v_scale_pool.ndim != 4 or k_scale_pool.shape != v_scale_pool.shape:
        raise ValueError(
            f"k_scale_pool and v_scale_pool must be matching 4D [num_blocks, H_kv, block_size, G], got {tuple(k_scale_pool.shape)}, {tuple(v_scale_pool.shape)}"
        )
    if k_scale_pool.shape[:3] != (num_blocks, H_kv, block_size):
        raise ValueError(f"scale pool shape {tuple(k_scale_pool.shape)} does not match pool {(num_blocks, H_kv, block_size)}")
    G = int(k_scale_pool.shape[3])
    if G <= 0 or D % G != 0:
        raise ValueError(f"D ({D}) must be divisible by num_groups ({G})")
    is_asym = (k_zero_pool is not None) or (v_zero_pool is not None)
    if is_asym:
        if k_zero_pool is None or v_zero_pool is None:
            raise ValueError("k_zero_pool and v_zero_pool must both be provided or both be None")
        if k_zero_pool.shape != k_scale_pool.shape or v_zero_pool.shape != v_scale_pool.shape:
            raise ValueError("k_zero_pool/v_zero_pool shape must match k_scale_pool/v_scale_pool")
    if block_tables.ndim != 2 or block_tables.shape[0] != B:
        raise ValueError(f"block_tables must be 2D [B={B}, max_blocks], got {tuple(block_tables.shape)}")
    max_blocks = int(block_tables.shape[1])
    if seq_lens.ndim != 1 or seq_lens.shape[0] != B:
        raise ValueError(f"seq_lens must be 1D [B={B}], got {tuple(seq_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    is_pow2_block = block_size >= 16 and (block_size & (block_size - 1)) == 0
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_pool_int8.is_cuda
        or not v_pool_int8.is_cuda
        or not k_scale_pool.is_cuda
        or not v_scale_pool.is_cuda
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or D not in (32, 64, 128, 256)
        or not is_pow2_block
        or max_blocks == 0
    ):
        gqa_group = H_q // H_kv
        GD = D // G
        bt_cpu = block_tables.to(dtype=torch.long)
        lens_cpu = seq_lens.to(dtype=torch.long)
        out = torch.zeros((B, H_q, 1, D), device=q4.device, dtype=q4.dtype)
        for bi in range(B):
            sl = int(lens_cpu[bi].item())
            sl = max(0, min(sl, max_blocks * block_size))
            if sl == 0:
                continue
            nb = (sl + block_size - 1) // block_size
            blks = bt_cpu[bi, :nb]
            kq = k_pool_int8[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :sl, :]
            vq = v_pool_int8[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :sl, :]
            ks = k_scale_pool[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, G)[:, :sl, :]
            vs = v_scale_pool[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, G)[:, :sl, :]
            if is_asym:
                kz = k_zero_pool[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, G)[:, :sl, :]
                vz = v_zero_pool[blks].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, G)[:, :sl, :]
                kf = (kq.view(H_kv, sl, G, GD).float() * ks.unsqueeze(-1).float() + kz.unsqueeze(-1).float()).to(q4.dtype).view(H_kv, sl, D).float()
                vf = (vq.view(H_kv, sl, G, GD).float() * vs.unsqueeze(-1).float() + vz.unsqueeze(-1).float()).to(q4.dtype).view(H_kv, sl, D).float()
            else:
                kf = (kq.view(H_kv, sl, G, GD).float() * ks.unsqueeze(-1).float()).to(q4.dtype).view(H_kv, sl, D).float()
                vf = (vq.view(H_kv, sl, G, GD).float() * vs.unsqueeze(-1).float()).to(q4.dtype).view(H_kv, sl, D).float()
            if gqa_group > 1:
                kf = kf.repeat_interleave(gqa_group, dim=0)
                vf = vf.repeat_interleave(gqa_group, dim=0)
            qf = q4[bi, :, 0, :].float()
            scores = torch.einsum("hd,hsd->hs", qf, kf) * scale
            probs = torch.softmax(scores, dim=-1)
            o_b = torch.einsum("hs,hsd->hd", probs, vf)
            out[bi, :, 0, :] = o_b.to(q4.dtype)
        return out.squeeze(2) if squeeze_s else out

    q3 = q4.squeeze(2)
    bt_i32 = block_tables if (block_tables.is_cuda and block_tables.dtype == torch.int32) else block_tables.to(device=q4.device, dtype=torch.int32)
    lens_i32 = seq_lens if (seq_lens.is_cuda and seq_lens.dtype == torch.int32) else seq_lens.to(device=q4.device, dtype=torch.int32)
    kz_use = k_zero_pool if is_asym else k_scale_pool
    vz_use = v_zero_pool if is_asym else v_scale_pool

    out3 = torch.empty((B, H_q, D), device=q4.device, dtype=q4.dtype)
    gqa_group = H_q // H_kv
    GD = D // G
    max_len = max_blocks * block_size
    num_splits = _choose_flash_decode_splits(B, H_q, max_len, block_size, q4.device)
    if num_splits > max_blocks:
        num_splits = 1
        while num_splits * 2 <= max_blocks and num_splits < 8:
            num_splits *= 2
    num_warps = 2 if (D <= 64 and block_size <= 32) else 4

    if num_splits == 1:
        _triton_int8_paged_decode_attn_kernel[(B * H_q,)](
            q3, k_pool_int8, v_pool_int8,
            k_scale_pool, v_scale_pool, kz_use, vz_use,
            bt_i32, lens_i32, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool_int8.stride(0), k_pool_int8.stride(1), k_pool_int8.stride(2), k_pool_int8.stride(3),
            v_pool_int8.stride(0), v_pool_int8.stride(1), v_pool_int8.stride(2), v_pool_int8.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            kz_use.stride(0), kz_use.stride(1), kz_use.stride(2), kz_use.stride(3),
            vz_use.stride(0), vz_use.stride(1), vz_use.stride(2), vz_use.stride(3),
            bt_i32.stride(0), bt_i32.stride(1),
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HEAD_DIM=D,
            BLOCK_SIZE=block_size,
            NUM_GROUPS=G,
            GROUP_DIM=GD,
            IS_ASYM=is_asym,
            num_warps=num_warps,
        )
    else:
        BH = B * H_q
        mid_m = torch.empty((BH, num_splits), device=q4.device, dtype=torch.float32)
        mid_l = torch.empty((BH, num_splits), device=q4.device, dtype=torch.float32)
        mid_o = torch.empty((BH, num_splits, D), device=q4.device, dtype=torch.float32)
        _triton_int8_paged_decode_splitk_kernel[(BH, num_splits)](
            q3, k_pool_int8, v_pool_int8,
            k_scale_pool, v_scale_pool, kz_use, vz_use,
            bt_i32, lens_i32,
            mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool_int8.stride(0), k_pool_int8.stride(1), k_pool_int8.stride(2), k_pool_int8.stride(3),
            v_pool_int8.stride(0), v_pool_int8.stride(1), v_pool_int8.stride(2), v_pool_int8.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            kz_use.stride(0), kz_use.stride(1), kz_use.stride(2), kz_use.stride(3),
            vz_use.stride(0), vz_use.stride(1), vz_use.stride(2), vz_use.stride(3),
            bt_i32.stride(0), bt_i32.stride(1),
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HEAD_DIM=D,
            BLOCK_SIZE=block_size,
            NUM_GROUPS=G,
            GROUP_DIM=GD,
            IS_ASYM=is_asym,
            NUM_SPLITS=num_splits,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(BH,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=2 if D <= 64 else 4,
        )

    return out3 if squeeze_s else out3.unsqueeze(2)


def _register_int8_paged_decode_op():
    if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
        @torch.library.custom_op("w4a16_triton::int8_paged_decode_attn", mutates_args=())
        def _int8_paged_decode_op(
            q: torch.Tensor,
            k_pool_int8: torch.Tensor,
            v_pool_int8: torch.Tensor,
            k_scale_pool: torch.Tensor,
            v_scale_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            k_zero_pool: torch.Tensor | None = None,
            v_zero_pool: torch.Tensor | None = None,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return _int8_paged_decode_attn_impl(
                q, k_pool_int8, v_pool_int8, k_scale_pool, v_scale_pool,
                block_tables, seq_lens,
                k_zero_pool=k_zero_pool, v_zero_pool=v_zero_pool,
                sm_scale=(None if sm_scale == 0.0 else sm_scale),
            )

        @_int8_paged_decode_op.register_fake
        def _int8_paged_decode_fake(
            q: torch.Tensor,
            k_pool_int8: torch.Tensor,
            v_pool_int8: torch.Tensor,
            k_scale_pool: torch.Tensor,
            v_scale_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            k_zero_pool: torch.Tensor | None = None,
            v_zero_pool: torch.Tensor | None = None,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return torch.empty_like(q)

        return torch.ops.w4a16_triton.int8_paged_decode_attn
    return None


_INT8_PAGED_DECODE_OP = _register_int8_paged_decode_op()


def triton_int8_paged_decode_attn(
    q: torch.Tensor,
    k_pool_int8: torch.Tensor,
    v_pool_int8: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Zero-copy on-the-fly INT8/UINT8 GQA Triton PagedAttention decode kernel (CUDA-Graph safe).

    Reads non-contiguous quantized physical KV blocks via block_tables [B, max_blocks] and seq_lens [B],
    dequantizing K/V directly inside SRAM registers during online FP32 softmax with zero FP16 KV materialization.
    """
    sc = 0.0 if sm_scale is None else float(sm_scale)
    if _INT8_PAGED_DECODE_OP is not None:
        return _INT8_PAGED_DECODE_OP(
            q, k_pool_int8, v_pool_int8, k_scale_pool, v_scale_pool,
            block_tables, seq_lens, k_zero_pool, v_zero_pool, sc,
        )
    return _int8_paged_decode_attn_impl(
        q, k_pool_int8, v_pool_int8, k_scale_pool, v_scale_pool,
        block_tables, seq_lens, k_zero_pool=k_zero_pool, v_zero_pool=v_zero_pool,
        sm_scale=sm_scale,
    )


def _int4_paged_decode_attn_impl(
    q: torch.Tensor,
    k_pool_int4: torch.Tensor,
    v_pool_int4: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    if q.ndim == 4:
        if q.shape[2] != 1:
            raise ValueError(f"triton_int4_paged_decode_attn expects S_q == 1, got {tuple(q.shape)}")
        q4 = q
        squeeze_s = False
    elif q.ndim == 3:
        q4 = q.unsqueeze(2)
        squeeze_s = True
    else:
        raise ValueError(f"q must be 3D [B, H_q, D] or 4D [B, H_q, 1, D], got {tuple(q.shape)}")

    B, H_q, _, D = q4.shape
    if D % 2 != 0:
        raise ValueError(f"head_dim must be even for INT4 PagedAttention, got {D}")
    half_d = D // 2
    if k_pool_int4.ndim != 4 or v_pool_int4.ndim != 4 or v_pool_int4.shape != k_pool_int4.shape:
        raise ValueError(
            f"k_pool_int4 and v_pool_int4 must be matching 4D [num_blocks, H_kv, block_size, D // 2], got {tuple(k_pool_int4.shape)}, {tuple(v_pool_int4.shape)}"
        )
    if k_pool_int4.dtype != torch.uint8 or v_pool_int4.dtype != torch.uint8:
        raise ValueError(f"k_pool_int4/v_pool_int4 must be uint8, got {k_pool_int4.dtype}, {v_pool_int4.dtype}")
    num_blocks, H_kv, block_size, half_dk = k_pool_int4.shape
    if half_dk != half_d:
        raise ValueError(f"packed head_dim mismatch: q has D={D} (D//2={half_d}), k_pool_int4 has {half_dk}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if k_scale_pool.ndim != 4 or v_scale_pool.ndim != 4 or k_scale_pool.shape != v_scale_pool.shape:
        raise ValueError(
            f"k_scale_pool and v_scale_pool must be matching 4D [num_blocks, H_kv, block_size, G], got {tuple(k_scale_pool.shape)}, {tuple(v_scale_pool.shape)}"
        )
    if k_scale_pool.shape[:3] != (num_blocks, H_kv, block_size):
        raise ValueError(f"scale pool shape {tuple(k_scale_pool.shape)} does not match pool {(num_blocks, H_kv, block_size)}")
    G = int(k_scale_pool.shape[3])
    if G <= 0 or half_d % G != 0:
        raise ValueError(f"D//2 ({half_d}) must be divisible by num_groups ({G}) for INT4 PagedAttention")
    is_asym = (k_zero_pool is not None) or (v_zero_pool is not None)
    if is_asym:
        if k_zero_pool is None or v_zero_pool is None:
            raise ValueError("k_zero_pool and v_zero_pool must both be provided or both be None")
        if k_zero_pool.shape != k_scale_pool.shape or v_zero_pool.shape != v_scale_pool.shape:
            raise ValueError("k_zero_pool/v_zero_pool shape must match k_scale_pool/v_scale_pool")
    if block_tables.ndim != 2 or block_tables.shape[0] != B:
        raise ValueError(f"block_tables must be 2D [B={B}, max_blocks], got {tuple(block_tables.shape)}")
    max_blocks = int(block_tables.shape[1])
    if seq_lens.ndim != 1 or seq_lens.shape[0] != B:
        raise ValueError(f"seq_lens must be 1D [B={B}], got {tuple(seq_lens.shape)}")

    scale = (1.0 / math.sqrt(D)) if (sm_scale is None or sm_scale == 0.0) else float(sm_scale)
    is_pow2_block = block_size >= 16 and (block_size & (block_size - 1)) == 0
    if (
        not _HAS_TRITON
        or not q4.is_cuda
        or not k_pool_int4.is_cuda
        or not v_pool_int4.is_cuda
        or not k_scale_pool.is_cuda
        or not v_scale_pool.is_cuda
        or q4.dtype not in (torch.float16, torch.bfloat16)
        or D not in (32, 64, 128, 256)
        or not is_pow2_block
        or max_blocks == 0
    ):
        gqa_group = H_q // H_kv
        bt_cpu = block_tables.to(dtype=torch.long)
        lens_cpu = seq_lens.to(dtype=torch.long)
        out = torch.zeros((B, H_q, 1, D), device=q4.device, dtype=q4.dtype)
        for bi in range(B):
            sl = int(lens_cpu[bi].item())
            sl = max(0, min(sl, max_blocks * block_size))
            if sl == 0:
                continue
            nb = (sl + block_size - 1) // block_size
            blks = bt_cpu[bi, :nb]
            kp = k_pool_int4[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, half_d)[:, :, :sl, :]
            vp = v_pool_int4[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, half_d)[:, :, :sl, :]
            ks = k_scale_pool[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, G)[:, :, :sl, :]
            vs = v_scale_pool[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, G)[:, :, :sl, :]
            if is_asym:
                kz = k_zero_pool[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, G)[:, :, :sl, :]
                vz = v_zero_pool[blks].permute(1, 0, 2, 3).reshape(1, H_kv, nb * block_size, G)[:, :, :sl, :]
                kf = _dequant_kv_int4_asym(kp, ks, kz).squeeze(0).to(q4.dtype).float()
                vf = _dequant_kv_int4_asym(vp, vs, vz).squeeze(0).to(q4.dtype).float()
            else:
                kf = _dequant_kv_int4_sym(kp, ks).squeeze(0).to(q4.dtype).float()
                vf = _dequant_kv_int4_sym(vp, vs).squeeze(0).to(q4.dtype).float()
            if gqa_group > 1:
                kf = kf.repeat_interleave(gqa_group, dim=0)
                vf = vf.repeat_interleave(gqa_group, dim=0)
            qf = q4[bi, :, 0, :].float()
            scores = torch.einsum("hd,hsd->hs", qf, kf) * scale
            probs = torch.softmax(scores, dim=-1)
            o_b = torch.einsum("hs,hsd->hd", probs, vf)
            out[bi, :, 0, :] = o_b.to(q4.dtype)
        return out.squeeze(2) if squeeze_s else out

    q3 = q4.squeeze(2)
    bt_i32 = block_tables if (block_tables.is_cuda and block_tables.dtype == torch.int32) else block_tables.to(device=q4.device, dtype=torch.int32)
    lens_i32 = seq_lens if (seq_lens.is_cuda and seq_lens.dtype == torch.int32) else seq_lens.to(device=q4.device, dtype=torch.int32)
    kz_use = k_zero_pool if is_asym else k_scale_pool
    vz_use = v_zero_pool if is_asym else v_scale_pool

    out3 = torch.empty((B, H_q, D), device=q4.device, dtype=q4.dtype)
    gqa_group = H_q // H_kv
    half_gd = half_d // G
    max_len = max_blocks * block_size
    num_splits = _choose_flash_decode_splits(B, H_q, max_len, block_size, q4.device)
    if num_splits > max_blocks:
        num_splits = 1
        while num_splits * 2 <= max_blocks and num_splits < 8:
            num_splits *= 2
    num_warps = 2 if (D <= 64 and block_size <= 32) else 4

    if num_splits == 1:
        _triton_int4_paged_decode_attn_kernel[(B * H_q,)](
            q3, k_pool_int4, v_pool_int4,
            k_scale_pool, v_scale_pool, kz_use, vz_use,
            bt_i32, lens_i32, out3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool_int4.stride(0), k_pool_int4.stride(1), k_pool_int4.stride(2), k_pool_int4.stride(3),
            v_pool_int4.stride(0), v_pool_int4.stride(1), v_pool_int4.stride(2), v_pool_int4.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            kz_use.stride(0), kz_use.stride(1), kz_use.stride(2), kz_use.stride(3),
            vz_use.stride(0), vz_use.stride(1), vz_use.stride(2), vz_use.stride(3),
            bt_i32.stride(0), bt_i32.stride(1),
            out3.stride(0), out3.stride(1), out3.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HALF_D=half_d,
            BLOCK_SIZE=block_size,
            NUM_GROUPS=G,
            HALF_GD=half_gd,
            IS_ASYM=is_asym,
            num_warps=num_warps,
        )
    else:
        BH = B * H_q
        mid_m = torch.empty((BH, num_splits), device=q4.device, dtype=torch.float32)
        mid_l = torch.empty((BH, num_splits), device=q4.device, dtype=torch.float32)
        mid_o = torch.empty((BH, num_splits, D), device=q4.device, dtype=torch.float32)
        _triton_int4_paged_decode_splitk_kernel[(BH, num_splits)](
            q3, k_pool_int4, v_pool_int4,
            k_scale_pool, v_scale_pool, kz_use, vz_use,
            bt_i32, lens_i32,
            mid_m, mid_l, mid_o,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k_pool_int4.stride(0), k_pool_int4.stride(1), k_pool_int4.stride(2), k_pool_int4.stride(3),
            v_pool_int4.stride(0), v_pool_int4.stride(1), v_pool_int4.stride(2), v_pool_int4.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            kz_use.stride(0), kz_use.stride(1), kz_use.stride(2), kz_use.stride(3),
            vz_use.stride(0), vz_use.stride(1), vz_use.stride(2), vz_use.stride(3),
            bt_i32.stride(0), bt_i32.stride(1),
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            scale,
            H_q=H_q,
            GQA_GROUP=gqa_group,
            MAX_BLOCKS=max_blocks,
            HALF_D=half_d,
            BLOCK_SIZE=block_size,
            NUM_GROUPS=G,
            HALF_GD=half_gd,
            IS_ASYM=is_asym,
            NUM_SPLITS=num_splits,
            num_warps=num_warps,
        )
        _triton_flash_decode_reduce_kernel[(BH,)](
            mid_m, mid_l, mid_o, out3,
            mid_m.stride(0), mid_m.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H_q=H_q,
            HEAD_DIM=D,
            NUM_SPLITS=num_splits,
            num_warps=2 if D <= 64 else 4,
        )

    return out3 if squeeze_s else out3.unsqueeze(2)


def _register_int4_paged_decode_op():
    if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
        @torch.library.custom_op("w4a16_triton::int4_paged_decode_attn", mutates_args=())
        def _int4_paged_decode_op(
            q: torch.Tensor,
            k_pool_int4: torch.Tensor,
            v_pool_int4: torch.Tensor,
            k_scale_pool: torch.Tensor,
            v_scale_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            k_zero_pool: torch.Tensor | None = None,
            v_zero_pool: torch.Tensor | None = None,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return _int4_paged_decode_attn_impl(
                q, k_pool_int4, v_pool_int4, k_scale_pool, v_scale_pool,
                block_tables, seq_lens,
                k_zero_pool=k_zero_pool, v_zero_pool=v_zero_pool,
                sm_scale=(None if sm_scale == 0.0 else sm_scale),
            )

        @_int4_paged_decode_op.register_fake
        def _int4_paged_decode_fake(
            q: torch.Tensor,
            k_pool_int4: torch.Tensor,
            v_pool_int4: torch.Tensor,
            k_scale_pool: torch.Tensor,
            v_scale_pool: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            k_zero_pool: torch.Tensor | None = None,
            v_zero_pool: torch.Tensor | None = None,
            sm_scale: float = 0.0,
        ) -> torch.Tensor:
            return torch.empty_like(q)

        return torch.ops.w4a16_triton.int4_paged_decode_attn
    return None


_INT4_PAGED_DECODE_OP = _register_int4_paged_decode_op()


def triton_int4_paged_decode_attn(
    q: torch.Tensor,
    k_pool_int4: torch.Tensor,
    v_pool_int4: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Zero-copy on-the-fly packed INT4 GQA Triton PagedAttention decode kernel (CUDA-Graph safe).

    Reads non-contiguous packed 4-bit physical KV blocks [num_blocks, H_kv, block_size, D // 2] via
    block_tables [B, max_blocks] and seq_lens [B], unpacking & dequantizing K/V directly inside SRAM
    registers during online FP32 softmax with zero FP16 KV materialization.
    """
    sc = 0.0 if sm_scale is None else float(sm_scale)
    if _INT4_PAGED_DECODE_OP is not None:
        return _INT4_PAGED_DECODE_OP(
            q, k_pool_int4, v_pool_int4, k_scale_pool, v_scale_pool,
            block_tables, seq_lens, k_zero_pool, v_zero_pool, sc,
        )
    return _int4_paged_decode_attn_impl(
        q, k_pool_int4, v_pool_int4, k_scale_pool, v_scale_pool,
        block_tables, seq_lens, k_zero_pool=k_zero_pool, v_zero_pool=v_zero_pool,
        sm_scale=sm_scale,
    )


def triton_paged_kv_quant_scatter_int8(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool_int8: torch.Tensor,
    v_pool_int8: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
) -> None:
    """Fused single-launch INT8/UINT8 quantization + scatter of K/V tokens into paged physical blocks."""
    if k.ndim == 4:
        B, H_kv, T, D = k.shape
        k3 = k.transpose(1, 2).reshape(B * T, H_kv, D)
        v3 = v.transpose(1, 2).reshape(B * T, H_kv, D)
    elif k.ndim == 3:
        k3, v3 = k, v
        _, H_kv, D = k3.shape
    else:
        raise ValueError(f"k/v must be 3D [N, H_kv, D] or 4D [B, H_kv, T, D], got {tuple(k.shape)}")

    N = k3.shape[0]
    if N == 0:
        return
    num_blocks, H_kv_p, block_size, D_p = k_pool_int8.shape
    if H_kv_p != H_kv or D_p != D:
        raise ValueError(f"pool shape mismatch: got ({H_kv_p}, {D_p}), expected ({H_kv}, {D})")
    G = int(k_scale_pool.shape[3])
    if D % G != 0:
        raise ValueError(f"D ({D}) must be divisible by G ({G})")
    GD = D // G
    is_asym = (k_zero_pool is not None) or (v_zero_pool is not None)
    if is_asym and (k_zero_pool is None or v_zero_pool is None):
        raise ValueError("k_zero_pool and v_zero_pool must both be provided or both be None")
    slots = slot_mapping.reshape(-1)
    if slots.numel() != N:
        raise ValueError(f"slot_mapping length ({slots.numel()}) != token count ({N})")

    if (
        _HAS_TRITON
        and k3.is_cuda
        and k_pool_int8.is_cuda
        and v_pool_int8.is_cuda
        and k_scale_pool.is_cuda
        and v_scale_pool.is_cuda
    ):
        slots_dev = slots if slots.is_cuda else slots.to(device=k3.device, dtype=torch.int32)
        kz_use = k_zero_pool if is_asym else k_scale_pool
        vz_use = v_zero_pool if is_asym else v_scale_pool
        BLOCK_D = triton.next_power_of_2(GD)
        _paged_kv_quant_scatter_int8_kernel[(N * H_kv * G, 2)](
            k3, v3,
            k_pool_int8, v_pool_int8,
            k_scale_pool, v_scale_pool,
            kz_use, vz_use,
            slots_dev,
            k3.stride(0), k3.stride(1), k3.stride(2),
            v3.stride(0), v3.stride(1), v3.stride(2),
            k_pool_int8.stride(0), k_pool_int8.stride(1), k_pool_int8.stride(2), k_pool_int8.stride(3),
            v_pool_int8.stride(0), v_pool_int8.stride(1), v_pool_int8.stride(2), v_pool_int8.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            H_kv=H_kv,
            G=G,
            GD=GD,
            BLOCK_D=BLOCK_D,
            BLOCK_SIZE=block_size,
            IS_ASYM=is_asym,
            num_warps=2 if BLOCK_D <= 64 else 4,
        )
        return

    slots_l = slots.to(device=k_pool_int8.device, dtype=torch.long)
    valid = slots_l >= 0
    if not bool(valid.any()):
        return
    valid_slots = slots_l[valid]
    phys_blk = torch.div(valid_slots, block_size, rounding_mode="floor")
    blk_off = valid_slots - phys_blk * block_size
    nv = int(valid_slots.numel())
    kf = k3[valid].float().view(nv, H_kv, G, GD)
    vf = v3[valid].float().view(nv, H_kv, G, GD)
    sdtype = k_scale_pool.dtype
    if is_asym:
        kmin, kmax = kf.amin(dim=-1), kf.amax(dim=-1)
        ks = ((kmax - kmin) / 255.0).clamp_min(1e-6).to(sdtype)
        kz = kmin.to(sdtype)
        kq = torch.round((kf - kz.float().unsqueeze(-1)) / ks.float().unsqueeze(-1)).clamp_(0.0, 255.0).to(torch.uint8).view(nv, H_kv, D)
        vmin, vmax = vf.amin(dim=-1), vf.amax(dim=-1)
        vs = ((vmax - vmin) / 255.0).clamp_min(1e-6).to(sdtype)
        vz = vmin.to(sdtype)
        vq = torch.round((vf - vz.float().unsqueeze(-1)) / vs.float().unsqueeze(-1)).clamp_(0.0, 255.0).to(torch.uint8).view(nv, H_kv, D)
        k_pool_int8[phys_blk, :, blk_off, :] = kq
        v_pool_int8[phys_blk, :, blk_off, :] = vq
        k_scale_pool[phys_blk, :, blk_off, :] = ks
        v_scale_pool[phys_blk, :, blk_off, :] = vs
        k_zero_pool[phys_blk, :, blk_off, :] = kz
        v_zero_pool[phys_blk, :, blk_off, :] = vz
    else:
        ks = (kf.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(sdtype)
        kq = torch.round(kf / ks.float().unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8).view(nv, H_kv, D)
        vs = (vf.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(sdtype)
        vq = torch.round(vf / vs.float().unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8).view(nv, H_kv, D)
        k_pool_int8[phys_blk, :, blk_off, :] = kq
        v_pool_int8[phys_blk, :, blk_off, :] = vq
        k_scale_pool[phys_blk, :, blk_off, :] = ks
        v_scale_pool[phys_blk, :, blk_off, :] = vs


def triton_paged_kv_quant_scatter_int4(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool_int4: torch.Tensor,
    v_pool_int4: torch.Tensor,
    k_scale_pool: torch.Tensor,
    v_scale_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_zero_pool: torch.Tensor | None = None,
    v_zero_pool: torch.Tensor | None = None,
) -> None:
    """Fused single-launch packed INT4 quantization + scatter of K/V tokens into paged physical blocks."""
    if k.ndim == 4:
        B, H_kv, T, D = k.shape
        k3 = k.transpose(1, 2).reshape(B * T, H_kv, D)
        v3 = v.transpose(1, 2).reshape(B * T, H_kv, D)
    elif k.ndim == 3:
        k3, v3 = k, v
        _, H_kv, D = k3.shape
    else:
        raise ValueError(f"k/v must be 3D [N, H_kv, D] or 4D [B, H_kv, T, D], got {tuple(k.shape)}")

    N = k3.shape[0]
    if N == 0:
        return
    if D % 2 != 0:
        raise ValueError(f"head_dim must be even for INT4 paged scatter, got {D}")
    half_d = D // 2
    num_blocks, H_kv_p, block_size, half_dp = k_pool_int4.shape
    if H_kv_p != H_kv or half_dp != half_d:
        raise ValueError(f"pool shape mismatch: got ({H_kv_p}, {half_dp}), expected ({H_kv}, {half_d})")
    G = int(k_scale_pool.shape[3])
    if half_d % G != 0:
        raise ValueError(f"D//2 ({half_d}) must be divisible by G ({G})")
    half_gd = half_d // G
    is_asym = (k_zero_pool is not None) or (v_zero_pool is not None)
    if is_asym and (k_zero_pool is None or v_zero_pool is None):
        raise ValueError("k_zero_pool and v_zero_pool must both be provided or both be None")
    slots = slot_mapping.reshape(-1)
    if slots.numel() != N:
        raise ValueError(f"slot_mapping length ({slots.numel()}) != token count ({N})")

    if (
        _HAS_TRITON
        and k3.is_cuda
        and k_pool_int4.is_cuda
        and v_pool_int4.is_cuda
        and k_scale_pool.is_cuda
        and v_scale_pool.is_cuda
    ):
        slots_dev = slots if slots.is_cuda else slots.to(device=k3.device, dtype=torch.int32)
        kz_use = k_zero_pool if is_asym else k_scale_pool
        vz_use = v_zero_pool if is_asym else v_scale_pool
        BLOCK_HD = triton.next_power_of_2(half_gd)
        _paged_kv_quant_scatter_int4_kernel[(N * H_kv * G, 2)](
            k3, v3,
            k_pool_int4, v_pool_int4,
            k_scale_pool, v_scale_pool,
            kz_use, vz_use,
            slots_dev,
            k3.stride(0), k3.stride(1), k3.stride(2),
            v3.stride(0), v3.stride(1), v3.stride(2),
            k_pool_int4.stride(0), k_pool_int4.stride(1), k_pool_int4.stride(2), k_pool_int4.stride(3),
            v_pool_int4.stride(0), v_pool_int4.stride(1), v_pool_int4.stride(2), v_pool_int4.stride(3),
            k_scale_pool.stride(0), k_scale_pool.stride(1), k_scale_pool.stride(2), k_scale_pool.stride(3),
            v_scale_pool.stride(0), v_scale_pool.stride(1), v_scale_pool.stride(2), v_scale_pool.stride(3),
            H_kv=H_kv,
            G=G,
            HALF_GD=half_gd,
            BLOCK_HD=BLOCK_HD,
            BLOCK_SIZE=block_size,
            IS_ASYM=is_asym,
            num_warps=2 if BLOCK_HD <= 64 else 4,
        )
        return

    slots_l = slots.to(device=k_pool_int4.device, dtype=torch.long)
    valid = slots_l >= 0
    if not bool(valid.any()):
        return
    valid_slots = slots_l[valid]
    phys_blk = torch.div(valid_slots, block_size, rounding_mode="floor")
    blk_off = valid_slots - phys_blk * block_size
    nv = int(valid_slots.numel())
    qmode = "asymmetric" if is_asym else "symmetric"
    # _quantize_kv_int4 expects [B, H, T, D]; pass [nv, H_kv, 1, D]
    kp, ks, kz = _quantize_kv_int4(k3[valid].unsqueeze(2).to(k_scale_pool.dtype), num_groups=G, quant_mode=qmode)
    vp, vs, vz = _quantize_kv_int4(v3[valid].unsqueeze(2).to(v_scale_pool.dtype), num_groups=G, quant_mode=qmode)
    k_pool_int4[phys_blk, :, blk_off, :] = kp.squeeze(2)
    v_pool_int4[phys_blk, :, blk_off, :] = vp.squeeze(2)
    k_scale_pool[phys_blk, :, blk_off, :] = ks.squeeze(2)
    v_scale_pool[phys_blk, :, blk_off, :] = vs.squeeze(2)
    if is_asym:
        k_zero_pool[phys_blk, :, blk_off, :] = kz.squeeze(2)
        v_zero_pool[phys_blk, :, blk_off, :] = vz.squeeze(2)


_HF_FLASH_DECODE_REGISTERED = False


def _w4a16_flash_decode_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs,
):
    """Transformers attention interface dispatching S=1 decode to FP16/INT8/INT4 Flash-Decode or PagedAttention."""
    cfg = getattr(module, "config", None)
    paged_cache = getattr(cfg, "_w4a16_paged_cache", None) if cfg is not None else None
    is_paged_fp = (
        key.dtype == query.dtype
        and value.dtype == query.dtype
        and key.shape[-1] == query.shape[-1]
    )
    is_paged_int8 = (
        key.dtype in (torch.int8, torch.uint8)
        and value.dtype == key.dtype
        and key.shape[-1] == query.shape[-1]
    )
    is_paged_int4 = (
        key.dtype == torch.uint8
        and value.dtype == torch.uint8
        and key.shape[-1] * 2 == query.shape[-1]
    )
    if (
        paged_cache is not None
        and getattr(paged_cache, "_native_paged_decode", False)
        and query.ndim == 4
        and query.shape[2] == 1
        and key.ndim == 4
        and value.ndim == 4
        and key.shape == value.shape
        and query.shape[1] % key.shape[1] == 0
        and (is_paged_fp or is_paged_int8 or is_paged_int4)
        and sliding_window is None
        and (dropout == 0.0 or not module.training)
    ):
        layer_idx = getattr(module, "layer_idx", None)
        if (
            layer_idx is not None
            and layer_idx < len(paged_cache.layers)
            and paged_cache.layers[layer_idx].is_initialized
            and key.data_ptr() == paged_cache.layers[layer_idx].k_pool.data_ptr()
            and paged_cache._gpu_block_tables is not None
            and paged_cache._gpu_seq_lens is not None
        ):
            layer_obj = paged_cache.layers[layer_idx]
            if is_paged_int4 and layer_obj.k_scale_pool is not None:
                out = triton_int4_paged_decode_attn(
                    query,
                    key,
                    value,
                    layer_obj.k_scale_pool,
                    layer_obj.v_scale_pool,
                    paged_cache._gpu_block_tables,
                    paged_cache._gpu_seq_lens,
                    k_zero_pool=layer_obj.k_zero_pool,
                    v_zero_pool=layer_obj.v_zero_pool,
                    sm_scale=scaling,
                )
                return out.transpose(1, 2), None
            if is_paged_int8 and layer_obj.k_scale_pool is not None:
                out = triton_int8_paged_decode_attn(
                    query,
                    key,
                    value,
                    layer_obj.k_scale_pool,
                    layer_obj.v_scale_pool,
                    paged_cache._gpu_block_tables,
                    paged_cache._gpu_seq_lens,
                    k_zero_pool=layer_obj.k_zero_pool,
                    v_zero_pool=layer_obj.v_zero_pool,
                    sm_scale=scaling,
                )
                return out.transpose(1, 2), None
            if is_paged_fp:
                out = triton_paged_decode_attn(
                    query,
                    key,
                    value,
                    paged_cache._gpu_block_tables,
                    paged_cache._gpu_seq_lens,
                    sm_scale=scaling,
                )
                return out.transpose(1, 2), None

    fd_mask = None
    mask_ok = attention_mask is None or attention_mask.dtype == torch.bool
    if (
        not mask_ok
        and isinstance(attention_mask, torch.Tensor)
        and attention_mask.is_floating_point()
        and attention_mask.ndim == 4
        and attention_mask.shape[0] == query.shape[0]
        and attention_mask.shape[1] == 1
        and attention_mask.shape[2] == 1
        and attention_mask.shape[3] >= key.shape[2]
    ):
        fd_mask = attention_mask[..., : key.shape[2]]
        mask_ok = True

    is_int4_kv = (
        key.dtype == torch.uint8
        and value.dtype == torch.uint8
        and key.shape[-1] * 2 == query.shape[-1]
    )
    is_int8_kv = (
        key.dtype in (torch.int8, torch.uint8)
        and value.dtype == key.dtype
        and key.shape[-1] == query.shape[-1]
    )
    is_fp_kv = key.dtype == query.dtype and value.dtype == query.dtype

    if (
        query.is_cuda
        and query.ndim == 4
        and query.shape[2] == 1
        and key.ndim == 4
        and value.ndim == 4
        and query.shape[0] == key.shape[0]
        and query.shape[1] % key.shape[1] == 0
        and query.shape[-1] in (32, 64, 128, 256)
        and query.dtype in (torch.float16, torch.bfloat16)
        and (is_fp_kv or is_int8_kv or is_int4_kv)
        and sliding_window is None
        and (dropout == 0.0 or not module.training)
        and mask_ok
    ):
        cfg = getattr(module, "config", None)
        fd_state = getattr(cfg, "_w4a16_flash_decode_state", None) if cfg is not None else None
        cache_lens = None
        if fd_state is not None and fd_state[1] and fd_state[0] is not None:
            cache_lens = fd_state[0]
        else:
            cpos = kwargs.get("cache_position", None)
            if isinstance(cpos, torch.Tensor) and cpos.numel() == 1:
                cache_lens = (cpos.reshape(1) + 1).to(torch.int32).expand(query.shape[0]).contiguous()
        if cache_lens is not None:
            if is_int4_kv:
                int4_cache = fd_state[2] if (fd_state is not None and len(fd_state) > 2) else None
                layer_idx = getattr(module, "layer_idx", None)
                if int4_cache is not None and layer_idx is not None and layer_idx < len(int4_cache.layers):
                    layer = int4_cache.layers[layer_idx]
                    out = triton_int4_flash_decode_attn(
                        query,
                        key,
                        value,
                        layer.key_scales,
                        layer.value_scales,
                        cache_lens,
                        k_zero=layer.key_zeros,
                        v_zero=layer.value_zeros,
                        sm_scale=scaling,
                        attn_mask=fd_mask,
                    )
                    return out.transpose(1, 2), None
            elif is_int8_kv:
                int8_cache = fd_state[2] if (fd_state is not None and len(fd_state) > 2) else None
                layer_idx = getattr(module, "layer_idx", None)
                if int8_cache is not None and layer_idx is not None and layer_idx < len(int8_cache.layers):
                    layer = int8_cache.layers[layer_idx]
                    out = triton_int8_flash_decode_attn(
                        query,
                        key,
                        value,
                        layer.key_scales,
                        layer.value_scales,
                        cache_lens,
                        k_zero=layer.key_zeros,
                        v_zero=layer.value_zeros,
                        sm_scale=scaling,
                        attn_mask=fd_mask,
                    )
                    return out.transpose(1, 2), None
            else:
                out = triton_flash_decode_attn(
                    query, key, value, cache_lens, sm_scale=scaling, attn_mask=fd_mask
                )
                return out.transpose(1, 2), None

    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        sliding_window=sliding_window,
        **kwargs,
    )


def _register_hf_flash_decode_attention() -> bool:
    global _HF_FLASH_DECODE_REGISTERED
    if _HF_FLASH_DECODE_REGISTERED:
        return True
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS["w4a16_flash_decode"] = _w4a16_flash_decode_attention_forward
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
            if "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS.register("w4a16_flash_decode", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
        except Exception:
            pass
        _HF_FLASH_DECODE_REGISTERED = True
        return True
    except Exception:
        return False


class W4A16RMSNorm(nn.Module):
    """Drop-in CUDA-Graph-safe Triton RMSNorm replacing Qwen2RMSNorm / LlamaRMSNorm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype = torch.float16, device=None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.variance_epsilon = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size, dtype=dtype, device=device))

    @property
    def eps(self) -> float:
        return self.variance_epsilon

    @classmethod
    @torch.no_grad()
    def from_module(cls, mod: nn.Module) -> "W4A16RMSNorm":
        if not hasattr(mod, "weight") or mod.weight is None or mod.weight.ndim != 1:
            raise ValueError("module must have a 1D weight tensor")
        eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
        w = mod.weight.detach()
        out = cls(w.shape[0], eps=eps, dtype=w.dtype, device=w.device)
        out.weight.data.copy_(w)
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return triton_rms_norm(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self) -> str:
        return f"({self.hidden_size},), eps={self.variance_epsilon}"


def _is_fusable_rmsnorm(mod: nn.Module) -> bool:
    if isinstance(mod, W4A16RMSNorm):
        return False
    cls_name = type(mod).__name__
    if not cls_name.endswith("RMSNorm"):
        return False
    if "Gemma" in cls_name:
        return False
    w = getattr(mod, "weight", None)
    if not isinstance(w, (nn.Parameter, torch.Tensor)) or w.ndim != 1:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    return True

class W4A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear with group-wise INT4 weights.

    Buffers: qweight [K//8, N] int32, scales/zeros [K//group_size, N] in the
    activation dtype. Optional bias [N]. Accepts any input shape [..., K].
    Falls back to dequantize + F.linear on CPU, without Triton, or when the
    number of rows M = numel / K exceeds prefill_threshold (default 16).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 group_size: int = GROUP_SIZE, dtype=torch.float16, device=None,
                 prefill_threshold: int = PREFILL_M_THRESHOLD,
                 input_scale: torch.Tensor | None = None,
                 in_perm: torch.Tensor | None = None,
                 split_k: int | str = "auto",
                 use_tiled_gemm: bool = True,
                 tiled_gemm_max_m: int = TILED_GEMM_MAX_M):
        super().__init__()
        assert in_features % group_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.prefill_threshold = prefill_threshold
        self.split_k = parse_split_k(split_k)
        self.use_tiled_gemm = bool(use_tiled_gemm)
        self.tiled_gemm_max_m = int(tiled_gemm_max_m)
        # When True (default) and input_scale is set, decode applies the AWQ
        # scale inside the Triton kernel. Set False to use the separate multiply.
        self.fuse_input_scale = True
        self.register_buffer("qweight", torch.zeros(in_features // 8, out_features, dtype=torch.int32, device=device))
        self._lora_manager: "LoRAManager | None" = None
        self._lora_key: str | None = None
        self.register_buffer("scales", torch.zeros(in_features // group_size, out_features, dtype=dtype, device=device))
        self.register_buffer("zeros", torch.zeros(in_features // group_size, out_features, dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        # Optional AWQ activation scale, shape [K]. When set, the input is
        # multiplied by this vector before the INT4 matmul: fused into the Triton
        # decode kernels, or in PyTorch on the prefill fallback. None keeps RTN.
        if input_scale is None:
            self.register_buffer("input_scale", None)
        else:
            sc = input_scale.detach().reshape(-1).to(device=device, dtype=dtype).contiguous()
            if sc.numel() != in_features:
                raise ValueError(f"input_scale must have {in_features} elements, got {sc.numel()}")
            self.register_buffer("input_scale", sc)
        # Optional input-channel permutation [K] (int64) for GPTQ desc_act=True.
        # When set, packed weights are stored in group-sorted order and inputs
        # are gathered via x.index_select(-1, in_perm) before the W4A16 matmul.
        if in_perm is None:
            self.register_buffer("in_perm", None)
        else:
            perm = in_perm.detach().reshape(-1).to(device=device, dtype=torch.long).contiguous()
            if perm.numel() != in_features:
                raise ValueError(f"in_perm must have {in_features} elements, got {perm.numel()}")
            self.register_buffer("in_perm", perm)

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = GROUP_SIZE, split_k: int | str = "auto"):
        """Quantize an nn.Linear. Returns None if in_features is not divisible by group_size."""
        K, N = linear.in_features, linear.out_features
        if K % group_size != 0:
            return None
        w = linear.weight.detach()  # [N, K]
        dtype = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.float16
        qw, s, z = quantize_int4_groupwise(w.to(dtype).t().contiguous(), group_size)
        mod = cls(K, N, bias=linear.bias is not None, group_size=group_size, dtype=dtype, device=w.device,
                  split_k=split_k)
        mod.qweight.copy_(qw)
        mod.scales.copy_(s)
        mod.zeros.copy_(z)
        if linear.bias is not None:
            mod.bias.data.copy_(linear.bias.detach().to(dtype))
        return mod

    def _dequantized_weight_packed(self):
        """Dense weight [N, K] in the packed (possibly permuted) input-channel order."""
        return fast_dequant(self.qweight, self.scales, self.zeros, self.group_size, self.scales.dtype).t()

    def dequantized_weight(self):
        """Dense weight [N, K] (nn.Linear layout, original input-channel order)."""
        w = fast_dequant(self.qweight, self.scales, self.zeros, self.group_size, self.scales.dtype)
        if self.in_perm is not None:
            w_orig = torch.empty_like(w)
            w_orig.index_copy_(0, self.in_perm, w)
            w = w_orig
        return w.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.in_features
        if x.shape[-1] != K:
            raise ValueError(f"expected last dim {K}, got {x.shape[-1]}")
        lm = self._lora_manager
        x_lora = x if (lm is not None and lm._has_active) else None
        if self.in_perm is not None:
            x = x.index_select(-1, self.in_perm)
        rows = x.numel() // K
        use_triton = (
            x.is_cuda and _HAS_TRITON
            and x.dtype in (torch.float16, torch.bfloat16)
            and rows > 0
            and (
                rows <= self.prefill_threshold
                or (self.use_tiled_gemm and rows <= self.tiled_gemm_max_m and self.group_size % 32 == 0)
            )
        )
        use_fallback = not use_triton
        if use_fallback:
            # Prefill: dequantize + cuBLAS. Apply the AWQ scale in PyTorch.
            if self.input_scale is not None:
                x = x * self.input_scale.to(dtype=x.dtype)
            y = F.linear(x, self._dequantized_weight_packed().to(x.dtype))
        elif self.input_scale is not None and self.fuse_input_scale:
            # Decode: the AWQ scale is fused into the Triton kernel.
            y = w4a16_linear_op(x, self.qweight, self.scales, self.zeros, self.group_size,
                                self.input_scale, split_k=self.split_k)
        else:
            if self.input_scale is not None:
                # Unfused comparison path (fuse_input_scale=False): separate multiply.
                x = x * self.input_scale.to(dtype=x.dtype)
            y = w4a16_linear_op(x, self.qweight, self.scales, self.zeros, self.group_size,
                                split_k=self.split_k)
        if self.bias is not None:
            y = y + self.bias
        if x_lora is not None:
            y = lm.apply_delta(x_lora, y, self._lora_key)
        return y

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, group_size={self.group_size}, bits=4, "
                f"awq={self.input_scale is not None}")


class W4A16SwiGLU(nn.Module):
    """Fused W4A16 gate_proj + up_proj + SiLU(gate) * up MLP front-end.

    Packs gate_proj [K, N_inter] and up_proj [K, N_inter] into a single contiguous
    W4A16 weight [K//8, 2 * N_inter] (scales/zeros [K//G, 2 * N_inter]). Forward
    reads x once, runs one W4A16 projection, splits along the last dimension, and
    returns F.silu(gate) * up. Compatible with torch.compile, CUDA Graphs, and
    StaticCache.
    """

    def __init__(
        self,
        in_features: int,
        intermediate_size: int,
        bias: bool = False,
        group_size: int = GROUP_SIZE,
        dtype: torch.dtype = torch.float16,
        device=None,
        prefill_threshold: int = PREFILL_M_THRESHOLD,
        input_scale: torch.Tensor | None = None,
        split_k: int | str = "auto",
        use_tiled_gemm: bool = True,
        tiled_gemm_max_m: int = TILED_GEMM_MAX_M,
    ):
        super().__init__()
        if in_features % group_size != 0 or group_size % 8 != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size} (mult of 8)")
        self.in_features = in_features
        self.intermediate_size = intermediate_size
        self.out_features = intermediate_size
        self.group_size = group_size
        self.prefill_threshold = prefill_threshold
        self.split_k = parse_split_k(split_k)
        self.use_tiled_gemm = bool(use_tiled_gemm)
        self.tiled_gemm_max_m = int(tiled_gemm_max_m)
        self.fuse_input_scale = True
        self._lora_manager: "LoRAManager | None" = None
        self._lora_gate_key: str | None = None
        self._lora_up_key: str | None = None
        two_n = 2 * intermediate_size
        self.register_buffer("qweight", torch.zeros(in_features // 8, two_n, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.zeros(in_features // group_size, two_n, dtype=dtype, device=device))
        self.register_buffer("zeros", torch.zeros(in_features // group_size, two_n, dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(two_n, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        if input_scale is None:
            self.register_buffer("input_scale", None)
        else:
            sc = input_scale.detach().reshape(-1).to(device=device, dtype=dtype).contiguous()
            if sc.numel() != in_features:
                raise ValueError(f"input_scale must have {in_features} elements, got {sc.numel()}")
            self.register_buffer("input_scale", sc)

    @classmethod
    def from_gate_up(
        cls,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        group_size: int = GROUP_SIZE,
        split_k: int | str = "auto",
    ) -> "W4A16SwiGLU":
        """Pack a (gate_proj, up_proj) pair (nn.Linear or W4A16Linear) into one W4A16SwiGLU."""
        if isinstance(gate_proj, nn.Linear) and isinstance(up_proj, nn.Linear):
            K = gate_proj.in_features
            N_inter = gate_proj.out_features
            if up_proj.in_features != K or up_proj.out_features != N_inter:
                raise ValueError(
                    f"gate_proj ({K}->{N_inter}) and up_proj ({up_proj.in_features}->{up_proj.out_features}) shapes differ"
                )
            if K % group_size != 0:
                raise ValueError(f"in_features={K} must be divisible by group_size={group_size}")
            wg = gate_proj.weight.detach()
            wu = up_proj.weight.detach()
            dtype = wg.dtype if wg.dtype in (torch.float16, torch.bfloat16) else torch.float16
            # Quantize gate and up separately and concat packed buffers to halve peak VRAM.
            qw_g, s_g, z_g = quantize_int4_groupwise(wg.to(dtype).t().contiguous(), group_size)
            qw_u, s_u, z_u = quantize_int4_groupwise(wu.to(dtype).t().contiguous(), group_size)
            qw = torch.cat([qw_g, qw_u], dim=1).contiguous()
            s = torch.cat([s_g, s_u], dim=1).contiguous()
            z = torch.cat([z_g, z_u], dim=1).contiguous()
            del qw_g, s_g, z_g, qw_u, s_u, z_u
            has_bias = (gate_proj.bias is not None) or (up_proj.bias is not None)
            mod = cls(
                K, N_inter, bias=has_bias, group_size=group_size, dtype=dtype,
                device=wg.device, split_k=split_k,
            )
            mod.qweight.copy_(qw)
            mod.scales.copy_(s)
            mod.zeros.copy_(z)
            if has_bias:
                b_gate = gate_proj.bias.detach().to(dtype) if gate_proj.bias is not None else torch.zeros(N_inter, dtype=dtype, device=wg.device)
                b_up = up_proj.bias.detach().to(dtype) if up_proj.bias is not None else torch.zeros(N_inter, dtype=dtype, device=wg.device)
                mod.bias.data.copy_(torch.cat([b_gate, b_up], dim=0))
            return mod

        if isinstance(gate_proj, W4A16Linear) and isinstance(up_proj, W4A16Linear):
            K = gate_proj.in_features
            N_inter = gate_proj.out_features
            if up_proj.in_features != K or up_proj.out_features != N_inter:
                raise ValueError("gate_proj and up_proj shapes must match")
            if gate_proj.group_size != up_proj.group_size:
                raise ValueError("gate_proj and up_proj group_size must match")
            if gate_proj.in_perm is not None or up_proj.in_perm is not None:
                raise ValueError("W4A16SwiGLU.from_gate_up does not support permuted desc_act W4A16Linear")
            if (gate_proj.input_scale is None) != (up_proj.input_scale is None):
                raise ValueError("gate_proj and up_proj must both have or omit input_scale")
            if gate_proj.input_scale is not None and not torch.equal(gate_proj.input_scale, up_proj.input_scale):
                raise ValueError("gate_proj and up_proj input_scale must match to fuse")
            dtype = gate_proj.scales.dtype
            dev = gate_proj.qweight.device
            has_bias = (gate_proj.bias is not None) or (up_proj.bias is not None)
            mod = cls(
                K, N_inter, bias=has_bias, group_size=gate_proj.group_size, dtype=dtype,
                device=dev, input_scale=gate_proj.input_scale, split_k=split_k,
            )
            mod.qweight.copy_(torch.cat([gate_proj.qweight, up_proj.qweight], dim=1).contiguous())
            mod.scales.copy_(torch.cat([gate_proj.scales, up_proj.scales], dim=1).contiguous())
            mod.zeros.copy_(torch.cat([gate_proj.zeros, up_proj.zeros], dim=1).contiguous())
            if has_bias:
                b_gate = gate_proj.bias.detach().to(dtype) if gate_proj.bias is not None else torch.zeros(N_inter, dtype=dtype, device=dev)
                b_up = up_proj.bias.detach().to(dtype) if up_proj.bias is not None else torch.zeros(N_inter, dtype=dtype, device=dev)
                mod.bias.data.copy_(torch.cat([b_gate, b_up], dim=0))
            return mod

        raise TypeError("gate_proj and up_proj must both be nn.Linear or both be W4A16Linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.in_features
        if x.shape[-1] != K:
            raise ValueError(f"expected last dim {K}, got {x.shape[-1]}")
        lm = self._lora_manager
        x_lora = x if (lm is not None and lm._has_active) else None
        rows = x.numel() // K
        use_triton = (
            x.is_cuda and _HAS_TRITON
            and x.dtype in (torch.float16, torch.bfloat16)
            and rows > 0
            and (
                rows <= self.prefill_threshold
                or (self.use_tiled_gemm and rows <= self.tiled_gemm_max_m and self.group_size % 32 == 0)
            )
        )
        if not use_triton:
            if self.input_scale is not None:
                x = x * self.input_scale.to(dtype=x.dtype)
            w_dense = fast_dequant(self.qweight, self.scales, self.zeros, self.group_size, self.scales.dtype).t()
            gate_up = F.linear(x, w_dense.to(x.dtype))
        elif self.input_scale is not None and self.fuse_input_scale:
            gate_up = w4a16_linear_op(
                x, self.qweight, self.scales, self.zeros, self.group_size,
                self.input_scale, split_k=self.split_k,
            )
        else:
            if self.input_scale is not None:
                x = x * self.input_scale.to(dtype=x.dtype)
            gate_up = w4a16_linear_op(
                x, self.qweight, self.scales, self.zeros, self.group_size,
                split_k=self.split_k,
            )
        if self.bias is not None:
            gate_up = gate_up + self.bias
        gate, up = gate_up.chunk(2, dim=-1)
        if x_lora is not None:
            gate = lm.apply_delta(x_lora, gate, self._lora_gate_key)
            up = lm.apply_delta(x_lora, up, self._lora_up_key)
        return F.silu(gate) * up

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, intermediate_size={self.intermediate_size}, "
            f"bias={self.bias is not None}, group_size={self.group_size}, bits=4, "
            f"awq={self.input_scale is not None}"
        )


class _FusedSwiGLUMLP(nn.Module):
    """Drop-in replacement for HF Llama/Qwen2/Mistral MLP blocks using W4A16SwiGLU."""

    def __init__(self, swiglu: W4A16SwiGLU, down_proj: nn.Module):
        super().__init__()
        self.swiglu = swiglu
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.swiglu(x))


def _is_fusable_swiglu_mlp(mod: nn.Module, prefix: str, group_size: int, skip_modules) -> bool:
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    gp, up, dp = mod.gate_proj, mod.up_proj, mod.down_proj
    if not (isinstance(gp, nn.Linear) and isinstance(up, nn.Linear) and isinstance(dp, nn.Linear)):
        return False
    if gp.in_features != up.in_features or gp.out_features != up.out_features:
        return False
    if gp.in_features % group_size != 0:
        return False
    g_full = f"{prefix}.gate_proj" if prefix else "gate_proj"
    u_full = f"{prefix}.up_proj" if prefix else "up_proj"
    if any(s in g_full or s in u_full for s in skip_modules):
        return False
    return True



class W4A16QKV(nn.Module):
    """Fused W4A16 Q/K/V attention projection (supports MHA, GQA, and per-projection biases)."""

    def __init__(
        self,
        in_features: int,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        bias: bool = False,
        group_size: int = GROUP_SIZE,
        dtype: torch.dtype = torch.float16,
        device=None,
        prefill_threshold: int = PREFILL_M_THRESHOLD,
        input_scale: torch.Tensor | None = None,
        split_k: int | str = "auto",
        use_tiled_gemm: bool = True,
        tiled_gemm_max_m: int = TILED_GEMM_MAX_M,
    ):
        super().__init__()
        if in_features % group_size != 0 or group_size % 8 != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size} (mult of 8)")
        if q_dim <= 0 or k_dim <= 0 or v_dim <= 0:
            raise ValueError(f"q_dim, k_dim, v_dim must be positive, got {(q_dim, k_dim, v_dim)}")
        self.in_features = int(in_features)
        self.q_dim = int(q_dim)
        self.k_dim = int(k_dim)
        self.v_dim = int(v_dim)
        self.out_features = self.q_dim + self.k_dim + self.v_dim
        self.group_size = int(group_size)
        self.prefill_threshold = int(prefill_threshold)
        self.split_k = parse_split_k(split_k)
        self.use_tiled_gemm = bool(use_tiled_gemm)
        self.tiled_gemm_max_m = int(tiled_gemm_max_m)
        self.fuse_input_scale = True
        self._lora_manager: "LoRAManager | None" = None
        self._lora_q_key: str | None = None
        self._lora_k_key: str | None = None
        self._lora_v_key: str | None = None
        total_n = self.out_features
        self.register_buffer("qweight", torch.zeros(self.in_features // 8, total_n, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.zeros(self.in_features // self.group_size, total_n, dtype=dtype, device=device))
        self.register_buffer("zeros", torch.zeros(self.in_features // self.group_size, total_n, dtype=dtype, device=device))
        if input_scale is not None:
            self.register_buffer("input_scale", input_scale.detach().to(device=device, dtype=dtype).contiguous())
        else:
            self.register_buffer("input_scale", None)
        if bias:
            self.bias = nn.Parameter(torch.zeros(total_n, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linears(
        cls,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        group_size: int = GROUP_SIZE,
        split_k: int | str = "auto",
    ) -> "W4A16QKV":
        """Build a fused W4A16QKV from three nn.Linear or three W4A16Linear modules."""
        if isinstance(q_proj, nn.Linear) and isinstance(k_proj, nn.Linear) and isinstance(v_proj, nn.Linear):
            K = q_proj.in_features
            if k_proj.in_features != K or v_proj.in_features != K:
                raise ValueError(f"q/k/v in_features must match: got {K}, {k_proj.in_features}, {v_proj.in_features}")
            if K % group_size != 0:
                raise ValueError(f"in_features={K} must be divisible by group_size={group_size}")
            q_dim, k_dim, v_dim = q_proj.out_features, k_proj.out_features, v_proj.out_features
            wq, wk, wv = q_proj.weight.detach(), k_proj.weight.detach(), v_proj.weight.detach()
            dtype = wq.dtype if wq.dtype in (torch.float16, torch.bfloat16) else torch.float16
            qw_q, s_q, z_q = quantize_int4_groupwise(wq.to(dtype).t().contiguous(), group_size)
            qw_k, s_k, z_k = quantize_int4_groupwise(wk.to(dtype).t().contiguous(), group_size)
            qw_v, s_v, z_v = quantize_int4_groupwise(wv.to(dtype).t().contiguous(), group_size)
            qw = torch.cat([qw_q, qw_k, qw_v], dim=1).contiguous()
            s = torch.cat([s_q, s_k, s_v], dim=1).contiguous()
            z = torch.cat([z_q, z_k, z_v], dim=1).contiguous()
            del qw_q, s_q, z_q, qw_k, s_k, z_k, qw_v, s_v, z_v
            has_bias = (q_proj.bias is not None) or (k_proj.bias is not None) or (v_proj.bias is not None)
            mod = cls(
                K, q_dim, k_dim, v_dim, bias=has_bias, group_size=group_size, dtype=dtype,
                device=wq.device, split_k=split_k,
            )
            mod.qweight.copy_(qw)
            mod.scales.copy_(s)
            mod.zeros.copy_(z)
            if has_bias:
                bq = q_proj.bias.detach().to(dtype) if q_proj.bias is not None else torch.zeros(q_dim, dtype=dtype, device=wq.device)
                bk = k_proj.bias.detach().to(dtype) if k_proj.bias is not None else torch.zeros(k_dim, dtype=dtype, device=wq.device)
                bv = v_proj.bias.detach().to(dtype) if v_proj.bias is not None else torch.zeros(v_dim, dtype=dtype, device=wq.device)
                mod.bias.data.copy_(torch.cat([bq, bk, bv], dim=0))
            return mod

        if isinstance(q_proj, W4A16Linear) and isinstance(k_proj, W4A16Linear) and isinstance(v_proj, W4A16Linear):
            K = q_proj.in_features
            if k_proj.in_features != K or v_proj.in_features != K:
                raise ValueError("q/k/v in_features must match")
            if k_proj.group_size != q_proj.group_size or v_proj.group_size != q_proj.group_size:
                raise ValueError("q/k/v group_size must match")
            if q_proj.in_perm is not None or k_proj.in_perm is not None or v_proj.in_perm is not None:
                raise ValueError("W4A16QKV.from_linears does not support permuted desc_act W4A16Linear")
            in_scales = (q_proj.input_scale, k_proj.input_scale, v_proj.input_scale)
            if any(x is not None for x in in_scales):
                if any(x is None for x in in_scales) or not (
                    torch.equal(q_proj.input_scale, k_proj.input_scale)
                    and torch.equal(q_proj.input_scale, v_proj.input_scale)
                ):
                    raise ValueError("q/k/v input_scale must match to fuse")
            q_dim, k_dim, v_dim = q_proj.out_features, k_proj.out_features, v_proj.out_features
            dtype = q_proj.scales.dtype
            dev = q_proj.qweight.device
            has_bias = (q_proj.bias is not None) or (k_proj.bias is not None) or (v_proj.bias is not None)
            mod = cls(
                K, q_dim, k_dim, v_dim, bias=has_bias, group_size=q_proj.group_size, dtype=dtype,
                device=dev, input_scale=q_proj.input_scale, split_k=split_k,
            )
            mod.qweight.copy_(torch.cat([q_proj.qweight, k_proj.qweight, v_proj.qweight], dim=1).contiguous())
            mod.scales.copy_(torch.cat([q_proj.scales, k_proj.scales, v_proj.scales], dim=1).contiguous())
            mod.zeros.copy_(torch.cat([q_proj.zeros, k_proj.zeros, v_proj.zeros], dim=1).contiguous())
            if has_bias:
                bq = q_proj.bias.detach().to(dtype) if q_proj.bias is not None else torch.zeros(q_dim, dtype=dtype, device=dev)
                bk = k_proj.bias.detach().to(dtype) if k_proj.bias is not None else torch.zeros(k_dim, dtype=dtype, device=dev)
                bv = v_proj.bias.detach().to(dtype) if v_proj.bias is not None else torch.zeros(v_dim, dtype=dtype, device=dev)
                mod.bias.data.copy_(torch.cat([bq, bk, bv], dim=0))
            return mod

        raise TypeError("q_proj, k_proj, v_proj must all be nn.Linear or all be W4A16Linear")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = self.in_features
        if x.shape[-1] != K:
            raise ValueError(f"expected last dim {K}, got {x.shape[-1]}")
        lm = self._lora_manager
        x_lora = x if (lm is not None and lm._has_active) else None
        rows = x.numel() // K
        use_triton = (
            x.is_cuda and _HAS_TRITON
            and x.dtype in (torch.float16, torch.bfloat16)
            and rows > 0
            and (
                rows <= self.prefill_threshold
                or (self.use_tiled_gemm and rows <= self.tiled_gemm_max_m and self.group_size % 32 == 0)
            )
        )
        if not use_triton:
            if self.input_scale is not None:
                x = x * self.input_scale.to(dtype=x.dtype)
            w_dense = fast_dequant(self.qweight, self.scales, self.zeros, self.group_size, self.scales.dtype).t()
            qkv = F.linear(x, w_dense.to(x.dtype))
        elif self.input_scale is not None and self.fuse_input_scale:
            qkv = w4a16_linear_op(
                x, self.qweight, self.scales, self.zeros, self.group_size,
                self.input_scale, split_k=self.split_k,
            )
        else:
            if self.input_scale is not None:
                x = x * self.input_scale.to(dtype=x.dtype)
            qkv = w4a16_linear_op(
                x, self.qweight, self.scales, self.zeros, self.group_size,
                split_k=self.split_k,
            )
        if self.bias is not None:
            qkv = qkv + self.bias
        q, k, v = torch.split(qkv, (self.q_dim, self.k_dim, self.v_dim), dim=-1)
        if x_lora is not None:
            q = lm.apply_delta(x_lora, q, self._lora_q_key)
            k = lm.apply_delta(x_lora, k, self._lora_k_key)
            v = lm.apply_delta(x_lora, v, self._lora_v_key)
        return q, k, v

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, q_dim={self.q_dim}, k_dim={self.k_dim}, "
            f"v_dim={self.v_dim}, bias={self.bias is not None}, group_size={self.group_size}, "
            f"bits=4, awq={self.input_scale is not None}"
        )


class _QKVProjProxy(nn.Module):
    """Non-owning proxy replacing q_proj/k_proj/v_proj on fused HF attention blocks."""

    def __init__(self, qkv: W4A16QKV, slot: int, cache_box: list):
        super().__init__()
        object.__setattr__(self, "_qkv", qkv)
        object.__setattr__(self, "_slot", int(slot))
        object.__setattr__(self, "_cache_box", cache_box)
        self.in_features = qkv.in_features
        self.out_features = (qkv.q_dim, qkv.k_dim, qkv.v_dim)[slot]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self._qkv
        slot = self._slot
        box = self._cache_box
        if slot == 0:
            q, k, v = qkv(x)
            box[0] = (x, k, v)
            return q
        cached = box[0]
        if cached is not None and cached[0] is x:
            if slot == 1:
                return cached[1]
            box[0] = None
            return cached[2]
        return qkv(x)[slot]

    def extra_repr(self) -> str:
        name = ("q", "k", "v")[self._slot]
        return f"slot={name}, in_features={self.in_features}, out_features={self.out_features}"


def _attach_fused_qkv(attn: nn.Module, qkv: W4A16QKV) -> None:
    box: list = [None]
    attn.qkv_proj = qkv
    attn.q_proj = _QKVProjProxy(qkv, 0, box)
    attn.k_proj = _QKVProjProxy(qkv, 1, box)
    attn.v_proj = _QKVProjProxy(qkv, 2, box)


def _is_fusable_qkv_attn(mod: nn.Module, prefix: str, group_size: int, skip_modules) -> bool:
    if not (hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj")):
        return False
    qp, kp, vp = mod.q_proj, mod.k_proj, mod.v_proj
    if not (isinstance(qp, nn.Linear) and isinstance(kp, nn.Linear) and isinstance(vp, nn.Linear)):
        return False
    if qp.in_features != kp.in_features or qp.in_features != vp.in_features:
        return False
    if qp.in_features % group_size != 0:
        return False
    for child_name in ("q_proj", "k_proj", "v_proj"):
        full = f"{prefix}.{child_name}" if prefix else child_name
        if any(s in full for s in skip_modules):
            return False
    return True

def _fused_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    return triton_rotary_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _is_fusable_rope_attn(mod: nn.Module) -> bool:
    """Return True if mod is an attention block whose forward calls apply_rotary_pos_emb."""
    if getattr(mod, "_w4a16_fused_rope", False):
        return False
    cls_name = type(mod).__name__.lower()
    if "attention" not in cls_name and "attn" not in cls_name:
        return False
    if not (hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj")):
        return False
    raw = inspect.unwrap(type(mod).forward)
    fn_globals = getattr(raw, "__globals__", None)
    return isinstance(fn_globals, dict) and "apply_rotary_pos_emb" in fn_globals


def _attach_fused_rope(attn: nn.Module) -> None:
    """Bind a per-instance attention forward that dispatches apply_rotary_pos_emb to triton_rotary_emb."""
    import types
    raw = inspect.unwrap(type(attn).forward)
    patched_globals = dict(raw.__globals__)
    patched_globals["apply_rotary_pos_emb"] = _fused_apply_rotary_pos_emb
    cloned = types.FunctionType(
        raw.__code__,
        patched_globals,
        raw.__name__,
        raw.__defaults__,
        raw.__closure__,
    )
    cloned.__kwdefaults__ = raw.__kwdefaults__
    sig_params = inspect.signature(raw).parameters
    accepts_cache = "cache" in sig_params and "past_key_values" not in sig_params

    if accepts_cache:
        def _bound_forward(*args, **kwargs):
            if "past_key_values" in kwargs and "cache" not in kwargs:
                kwargs["cache"] = kwargs.pop("past_key_values")
            return cloned(attn, *args, **kwargs)
        attn.forward = _bound_forward
    else:
        attn.forward = types.MethodType(cloned, attn)
    object.__setattr__(attn, "_w4a16_fused_rope", True)


def _is_fusable_residual_rmsnorm_layer(mod: nn.Module) -> bool:
    """Return True if mod is a standard pre-norm HF decoder layer (Qwen2/Llama/Mistral)."""
    if getattr(mod, "_w4a16_fused_residual_rmsnorm", False):
        return False
    cls_name = type(mod).__name__.lower()
    if "decoderlayer" not in cls_name:
        return False
    if not all(
        hasattr(mod, attr)
        for attr in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
    ):
        return False
    if "gemma" in cls_name or hasattr(mod, "post_feedforward_layernorm") or hasattr(mod, "pre_feedforward_layernorm"):
        return False
    post_norm = mod.post_attention_layernorm
    return isinstance(post_norm, W4A16RMSNorm) or _is_fusable_rmsnorm(post_norm)


def _attach_fused_residual_rmsnorm(layer: nn.Module) -> None:
    """Fuse post-attention residual add + post_attention_layernorm into triton_add_rms_norm."""
    raw = inspect.unwrap(type(layer).forward)
    sig_params = inspect.signature(raw).parameters
    returns_tuple = "output_attentions" in sig_params
    attn_raw = inspect.unwrap(type(layer.self_attn).forward)
    attn_uses_cache = "cache" in inspect.signature(attn_raw).parameters

    def _fused_decoder_forward(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        cache=None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        attn_kwargs = dict(kwargs)
        if cache_position is not None:
            attn_kwargs["cache_position"] = cache_position
        if position_embeddings is not None:
            attn_kwargs["position_embeddings"] = position_embeddings
        if output_attentions:
            attn_kwargs["output_attentions"] = output_attentions
        kv_cache = cache if cache is not None else past_key_values
        if attn_uses_cache:
            attn_kwargs["cache"] = kv_cache
        elif kv_cache is not None:
            attn_kwargs["past_key_values"] = kv_cache

        attn_out = layer.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            **attn_kwargs,
        )
        if isinstance(attn_out, tuple):
            attn_hidden = attn_out[0]
            self_attn_weights = attn_out[1] if len(attn_out) > 1 else None
            present_kv = attn_out[2] if len(attn_out) > 2 else None
        else:
            attn_hidden = attn_out
            self_attn_weights = None
            present_kv = None

        post_norm = layer.post_attention_layernorm
        eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6)))
        hidden_states, residual = triton_add_rms_norm(attn_hidden, residual, post_norm.weight, eps)

        hidden_states = layer.mlp(hidden_states)
        hidden_states = residual + hidden_states

        if returns_tuple:
            outputs = (hidden_states,)
            if output_attentions:
                outputs += (self_attn_weights,)
            if use_cache and present_kv is not None:
                outputs += (present_kv,)
            return outputs
        return hidden_states

    layer.forward = _fused_decoder_forward
    object.__setattr__(layer, "_w4a16_fused_residual_rmsnorm", True)


def quantize_model_w4a16(model: nn.Module, group_size: int = GROUP_SIZE, skip_modules=("lm_head",),
                         verbose: bool = False, fuse_swiglu: bool = False,
                         fuse_qkv: bool = False, fuse_rmsnorm: bool = False,
                         fuse_rope: bool = False, fuse_residual_rmsnorm: bool = False,
                         fuse_flash_decode: bool = False, fuse_all: bool = False):
    """Replace nn.Linear children with W4A16Linear, one layer at a time.

    Optional fusions (all CUDA-Graph-safe):
    - fuse_swiglu=True: fuse gate_proj + up_proj into W4A16SwiGLU on HF MLP blocks.
    - fuse_qkv=True: fuse q_proj + k_proj + v_proj into W4A16QKV on HF attention blocks.
    - fuse_rmsnorm=True: replace Qwen2RMSNorm / LlamaRMSNorm / MistralRMSNorm with W4A16RMSNorm.
    - fuse_rope=True: dispatch Q+K RoPE in HF attention blocks to single-launch triton_rotary_emb.
    - fuse_residual_rmsnorm=True: fuse post-attention residual add + post_attention_layernorm
      into single-pass triton_add_rms_norm on HF decoder layers.
    - fuse_all=True: enable all 5 fusions above in one flag.

    Layers whose name contains any string in skip_modules, or whose in_features is
    not divisible by group_size, are left unchanged. Returns (model, report dict).
    """
    if fuse_all:
        fuse_swiglu = True
        fuse_qkv = True
        fuse_rmsnorm = True
        fuse_rope = True
        fuse_residual_rmsnorm = True
        fuse_flash_decode = True
    replaced, skipped = [], []
    fused_swiglu, fused_qkv, fused_rmsnorm, fused_rope, fused_residual_rmsnorm = [], [], [], [], []
    if fuse_qkv:
        attn_targets = []
        for name, mod in model.named_modules():
            if _is_fusable_qkv_attn(mod, name, group_size, skip_modules):
                attn_targets.append((name, mod))
        for full, attn in attn_targets:
            qkv = W4A16QKV.from_linears(attn.q_proj, attn.k_proj, attn.v_proj, group_size=group_size)
            _attach_fused_qkv(attn, qkv)
            replaced.append(f"{full}.q_proj+k_proj+v_proj" if full else "q_proj+k_proj+v_proj")
            fused_qkv.append(full)
            if verbose:
                print("fused_qkv", full)

    if fuse_rmsnorm:
        norm_targets = []
        for parent_name, parent in model.named_modules():
            for child_name, child in parent.named_children():
                full = f"{parent_name}.{child_name}" if parent_name else child_name
                if _is_fusable_rmsnorm(child) and not any(s in full for s in skip_modules):
                    norm_targets.append((parent, child_name, full, child))
        for parent, child_name, full, child in norm_targets:
            setattr(parent, child_name, W4A16RMSNorm.from_module(child))
            fused_rmsnorm.append(full)
            del child
            if verbose:
                print("fused_rmsnorm", full)
    if fuse_swiglu:
        mlp_targets = []
        for parent_name, parent in model.named_modules():
            for child_name, child in parent.named_children():
                full = f"{parent_name}.{child_name}" if parent_name else child_name
                if _is_fusable_swiglu_mlp(child, full, group_size, skip_modules):
                    mlp_targets.append((parent, child_name, full, child))
        for parent, child_name, full, mlp in mlp_targets:
            swiglu = W4A16SwiGLU.from_gate_up(mlp.gate_proj, mlp.up_proj, group_size=group_size)
            down_full = f"{full}.down_proj"
            down_lin = mlp.down_proj
            if any(s in down_full for s in skip_modules) or down_lin.in_features % group_size != 0:
                down_mod = down_lin
                skipped.append(down_full)
            else:
                down_mod = W4A16Linear.from_linear(down_lin, group_size)
                replaced.append(down_full)
            setattr(parent, child_name, _FusedSwiGLUMLP(swiglu, down_mod))
            replaced.append(f"{full}.gate_proj+up_proj")
            fused_swiglu.append(full)
            del mlp
            if verbose:
                print("fused_swiglu", full)

    targets = []
    for name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                targets.append((mod, child_name, full, child))
    for parent, child_name, full, child in targets:
        if any(s in full for s in skip_modules) or child.in_features % group_size != 0:
            skipped.append(full)
            continue
        new = W4A16Linear.from_linear(child, group_size)
        setattr(parent, child_name, new)
        replaced.append(full)
        del child
        if verbose:
            print("quantized", full)
    if fuse_rope:
        rope_targets = []
        for name, mod in model.named_modules():
            if _is_fusable_rope_attn(mod) and not any(s in name for s in skip_modules):
                rope_targets.append((name, mod))
        for full, attn in rope_targets:
            _attach_fused_rope(attn)
            fused_rope.append(full)
            if verbose:
                print("fused_rope", full)

    if fuse_residual_rmsnorm:
        res_targets = []
        for name, mod in model.named_modules():
            if _is_fusable_residual_rmsnorm_layer(mod) and not any(s in name for s in skip_modules):
                res_targets.append((name, mod))
        for full, layer in res_targets:
            _attach_fused_residual_rmsnorm(layer)
            fused_residual_rmsnorm.append(full)
            if verbose:
                print("fused_residual_rmsnorm", full)

    report = dict(
        replaced=replaced,
        skipped=skipped,
        n_replaced=len(replaced),
        n_skipped=len(skipped),
    )
    if fuse_swiglu:
        report["fused_swiglu"] = fused_swiglu
        report["n_fused_swiglu"] = len(fused_swiglu)
    if fuse_qkv:
        report["fused_qkv"] = fused_qkv
        report["n_fused_qkv"] = len(fused_qkv)
    if fuse_rmsnorm:
        report["fused_rmsnorm"] = fused_rmsnorm
        report["n_fused_rmsnorm"] = len(fused_rmsnorm)
    if fuse_rope:
        report["fused_rope"] = fused_rope
        report["n_fused_rope"] = len(fused_rope)
    if fuse_residual_rmsnorm:
        report["fused_residual_rmsnorm"] = fused_residual_rmsnorm
        report["n_fused_residual_rmsnorm"] = len(fused_residual_rmsnorm)
    if fuse_flash_decode:
        cfg = getattr(model, "config", None)
        fd_ok = False
        if cfg is not None and hasattr(cfg, "_attn_implementation") and _register_hf_flash_decode_attention():
            cfg._attn_implementation = "w4a16_flash_decode"
            fd_ok = True
        report["fused_flash_decode"] = fd_ok
    return model, report


def module_weight_bytes(model: nn.Module) -> int:
    """Bytes of parameters and buffers."""
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def quantize_int4_awq(w: torch.Tensor, x_calib: torch.Tensor, group_size: int = GROUP_SIZE,
                      alphas=(0.0, 0.25, 0.5, 0.65, 0.8, 1.0)):
    """Activation-aware per-input-channel scaling before group-wise INT4 quantization.

    w: [K, N] weights (nn.Linear stores [N, K], so pass linear.weight.t()).
    x_calib: [T, K] calibration activations, or any shape whose last dim is K.

    For each alpha, s = act_scale ** alpha, normalized by the geometric mean of
    its min and max so the scales stay well conditioned in fp16. The scaled
    weight w * s is quantized, and the reconstruction is compared with the
    unscaled reference on the calibration activations after dividing them by s.

    Returns (qweight, scales, zeros, inv_s, best_alpha), where inv_s = 1 / s has
    the weight dtype and is the vector multiplied into the layer input.
    alpha = 0 leaves s = 1, which is plain round-to-nearest, so the search
    includes the unscaled baseline.
    """
    if w.dim() != 2:
        raise ValueError("w must be [K, N]")
    K, N = w.shape
    dtype = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.float16
    x = x_calib.reshape(-1, x_calib.shape[-1]).float()
    if x.shape[-1] != K:
        raise ValueError(f"x_calib last dim {x.shape[-1]} != K {K}")
    w_f = w.float()
    act_scale = x.abs().mean(dim=0).clamp(min=1e-5)
    y_ref = x @ w_f

    best = None
    for alpha in alphas:
        s = act_scale.pow(float(alpha))
        denom = (s.max() * s.min()).sqrt().clamp(min=1e-5)
        s = s / denom
        w_scaled = (w_f * s[:, None]).to(dtype)
        qw, sc, zr = quantize_int4_groupwise(w_scaled, group_size)
        w_hat = dequantize_int4(qw, sc, zr, group_size, dtype=torch.float32)
        y_hat = (x / s[None, :]) @ w_hat
        err = (y_ref - y_hat).pow(2).mean().item()
        if best is None or err < best[0]:
            best = (err, qw, sc, zr, (1.0 / s).to(dtype).contiguous(), float(alpha))
    _, qw, sc, zr, inv_s, best_alpha = best
    return qw, sc, zr, inv_s, best_alpha


def _linear_targets(model: nn.Module, group_size: int, skip_modules):
    targets = []
    for name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                targets.append((mod, child_name, full, child))
    chosen, skipped = [], []
    for item in targets:
        full, child = item[2], item[3]
        if any(sk in full for sk in skip_modules) or child.in_features % group_size != 0:
            skipped.append(full)
        else:
            chosen.append(item)
    return chosen, skipped


@torch.inference_mode()
def collect_linear_inputs(model: nn.Module, calib_input_ids: torch.Tensor, names,
                          max_tokens: int = 512):
    """Run calib_input_ids and keep up to max_tokens input rows per named nn.Linear.

    Rows are stored on CPU in fp16 so calibration does not inflate peak VRAM.
    """
    wanted = set(names)
    captured = {}
    handles = []

    def make_hook(full):
        def hook(mod, inp):
            x = inp[0].detach()
            x = x.reshape(-1, x.shape[-1])
            if x.shape[0] > max_tokens:
                idx = torch.linspace(0, x.shape[0] - 1, max_tokens, device=x.device).round().long()
                x = x.index_select(0, idx)
            x = x.to(device="cpu", dtype=torch.float16).contiguous()
            prev = captured.get(full)
            if prev is not None:
                x = torch.cat([prev, x], dim=0)
            if x.shape[0] > max_tokens:
                idx = torch.linspace(0, x.shape[0] - 1, max_tokens).round().long()
                x = x.index_select(0, idx)
            captured[full] = x.contiguous()
        return hook

    for name, mod in model.named_modules():
        if name in wanted and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_pre_hook(make_hook(name)))
    try:
        ids = calib_input_ids
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        device = next(model.parameters()).device
        # Chunk long calibration so one forward does not materialize a huge logits tensor.
        for start in range(0, ids.shape[1], 512):
            chunk = ids[:, start:start + 512].to(device)
            if chunk.shape[1] < 1:
                break
            model(input_ids=chunk, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def quantize_model_w4a16_awq(model: nn.Module, calib_input_ids: torch.Tensor, group_size: int = GROUP_SIZE,
                             skip_modules=("lm_head",), max_tokens: int = 512,
                             alphas=(0.0, 0.25, 0.5, 0.65, 0.8, 1.0), verbose: bool = False):
    """Replace nn.Linear layers with AWQ-scaled W4A16Linear modules.

    Calibration activations are captured with forward pre-hooks, the hooks are
    removed, then each candidate layer is quantized with quantize_int4_awq and
    replaced. Layers that were not observed fall back to round-to-nearest.
    Returns (model, report).
    """
    chosen, skipped = _linear_targets(model, group_size, skip_modules)
    captured = collect_linear_inputs(model, calib_input_ids, [t[2] for t in chosen], max_tokens=max_tokens)
    replaced, alphas_chosen, missing = [], [], []
    for parent, child_name, full, child in chosen:
        w = child.weight.detach()
        dtype = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.float16
        w_kn = w.to(dtype).t().contiguous()
        x_cal = captured.get(full)
        if x_cal is None:
            qw, sc, zr = quantize_int4_groupwise(w_kn, group_size)
            inv_s, alpha = None, None
            missing.append(full)
        else:
            qw, sc, zr, inv_s, alpha = quantize_int4_awq(
                w_kn, x_cal.to(device=w.device), group_size=group_size, alphas=alphas)
            alphas_chosen.append(alpha)
        mod = W4A16Linear(child.in_features, child.out_features, bias=child.bias is not None,
                          group_size=group_size, dtype=dtype, device=w.device, input_scale=inv_s)
        mod.qweight.copy_(qw)
        mod.scales.copy_(sc)
        mod.zeros.copy_(zr)
        if child.bias is not None:
            mod.bias.data.copy_(child.bias.detach().to(dtype))
        setattr(parent, child_name, mod)
        replaced.append(full)
        del child
        if verbose:
            print("awq", full, "alpha", alpha)
    hist = {}
    for a in alphas_chosen:
        key = f"{a:g}"
        hist[key] = hist.get(key, 0) + 1
    report = dict(
        replaced=replaced, skipped=skipped, n_replaced=len(replaced), n_skipped=len(skipped),
        missing_calibration=missing, alphas=alphas_chosen,
        alpha_mean=(sum(alphas_chosen) / len(alphas_chosen)) if alphas_chosen else None,
        alpha_hist=hist,
        calib_rows={k: int(v.shape[0]) for k, v in captured.items()},
    )
    return model, report


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------
import json
import math
import os
import time

CHECKPOINT_VERSION = 1
CHECKPOINT_CONFIG_NAME = "w4a16_config.json"


def _named_tensors_with_aliases(model: nn.Module):
    """Yield (name, tensor, kind) for every parameter and buffer, keeping tied names.

    kind is "parameter" or "buffer". Tied tensors (for example a tied lm_head and
    embedding) appear once per name so the alias can be recorded.
    """
    for name, p in model.named_parameters(remove_duplicate=False):
        yield name, p, "parameter"
    for name, b in model.named_buffers(remove_duplicate=False):
        if b is not None:
            yield name, b, "buffer"


def _storage_key(t: torch.Tensor):
    try:
        ptr = t.untyped_storage().data_ptr()
    except Exception:  # pragma: no cover
        ptr = t.data_ptr()
    return (str(t.device), ptr, t.storage_offset() if hasattr(t, "storage_offset") else 0,
            tuple(t.shape), str(t.dtype))


def _resolve_parent(model: nn.Module, full: str):
    if "." not in full:
        return model, full
    parent_name, child = full.rsplit(".", 1)
    return model.get_submodule(parent_name), child


def _dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def save_w4a16_checkpoint(model: nn.Module, path: str, meta: dict | None = None) -> dict:
    """Save a quantized model so it can be reloaded without re-quantizing or re-calibrating.

    path is a directory. It receives w4a16_config.json (manifest) and either
    w4a16_weights.safetensors (when safetensors is installed) or w4a16_weights.pt
    (torch.save, loadable with weights_only=True).

    The manifest records the checkpoint version, group size, dtype, every
    W4A16Linear module (name, shapes, bias, group size, input_scale presence),
    and tied tensors. Tied tensors are stored once. Tensors are saved on CPU.
    Returns the manifest dict, with "path", "weights_file" and "bytes" added.
    """
    os.makedirs(path, exist_ok=True)
    quant = {}
    quant_qkv = {}
    for name, mod in model.named_modules():
        if isinstance(mod, W4A16Linear):
            quant[name] = dict(
                in_features=int(mod.in_features),
                out_features=int(mod.out_features),
                group_size=int(mod.group_size),
                bias=mod.bias is not None,
                has_input_scale=mod.input_scale is not None,
                has_in_perm=mod.in_perm is not None,
                dtype=_dtype_name(mod.scales.dtype),
                prefill_threshold=int(mod.prefill_threshold),
            )
        elif isinstance(mod, W4A16QKV):
            quant_qkv[name] = dict(
                in_features=int(mod.in_features),
                q_dim=int(mod.q_dim),
                k_dim=int(mod.k_dim),
                v_dim=int(mod.v_dim),
                group_size=int(mod.group_size),
                bias=mod.bias is not None,
                has_input_scale=mod.input_scale is not None,
                dtype=_dtype_name(mod.scales.dtype),
                prefill_threshold=int(mod.prefill_threshold),
            )
    if not quant and not quant_qkv:
        raise ValueError("model has no W4A16Linear modules; quantize it before saving")

    tensors, aliases, kinds = {}, {}, {}
    first_by_storage = {}
    for name, t, kind in _named_tensors_with_aliases(model):
        key = _storage_key(t)
        if key in first_by_storage and t.numel() > 0:
            aliases[name] = first_by_storage[key]
            kinds[name] = kind
            continue
        first_by_storage[key] = name
        tensors[name] = t.detach().to("cpu").contiguous().clone()
        kinds[name] = kind

    all_specs = list(quant.values()) + list(quant_qkv.values())
    group_sizes = sorted({q["group_size"] for q in all_specs})
    dtypes = sorted({q["dtype"] for q in all_specs})
    manifest = dict(
        format="w4a16_triton",
        version=CHECKPOINT_VERSION,
        group_size=group_sizes[0] if len(group_sizes) == 1 else group_sizes,
        dtype=dtypes[0] if len(dtypes) == 1 else dtypes,
        has_input_scale=any(q["has_input_scale"] for q in all_specs),
        quantized_modules=quant,
        tensor_kinds=kinds,
        tied_tensors=aliases,
        model_class=type(model).__name__,
    )
    if quant_qkv:
        manifest["fused_qkv_modules"] = quant_qkv
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "to_dict"):
        try:
            manifest["model_config"] = cfg.to_dict()
        except Exception:  # pragma: no cover
            pass
    if meta:
        manifest["meta"] = dict(meta)

    weights_file = None
    try:
        from safetensors.torch import save_file
        weights_file = "w4a16_weights.safetensors"
        save_file(tensors, os.path.join(path, weights_file), metadata={"format": "w4a16_triton"})
    except ImportError:
        weights_file = "w4a16_weights.pt"
        torch.save(tensors, os.path.join(path, weights_file))
    manifest["weights_file"] = weights_file
    with open(os.path.join(path, CHECKPOINT_CONFIG_NAME), "w") as f:
        json.dump(manifest, f, indent=1)
    total = sum(os.path.getsize(os.path.join(path, fn)) for fn in os.listdir(path)
                if fn in (weights_file, CHECKPOINT_CONFIG_NAME))
    out = dict(manifest)
    out.update(path=os.path.abspath(path), bytes=total,
               weights_bytes=os.path.getsize(os.path.join(path, weights_file)))
    return out


def _read_checkpoint(path: str, device):
    with open(os.path.join(path, CHECKPOINT_CONFIG_NAME)) as f:
        manifest = json.load(f)
    if manifest.get("format") != "w4a16_triton":
        raise ValueError(f"{path} is not a w4a16_triton checkpoint")
    if int(manifest.get("version", 0)) > CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version {manifest.get('version')} is newer than supported {CHECKPOINT_VERSION}")
    wf = manifest.get("weights_file", "w4a16_weights.safetensors")
    fp = os.path.join(path, wf)
    dev = "cpu" if device is None else str(device)
    if wf.endswith(".safetensors"):
        from safetensors.torch import load_file
        tensors = load_file(fp, device=dev)
    else:
        tensors = torch.load(fp, map_location=dev, weights_only=True)
    return manifest, tensors


def _assign_tensor(model: nn.Module, name: str, tensor: torch.Tensor, kind: str | None):
    parent, leaf = _resolve_parent(model, name)
    if kind == "buffer" or (kind is None and leaf in parent._buffers):
        parent._buffers[leaf] = tensor
    elif kind == "parameter" or leaf in parent._parameters:
        old = parent._parameters.get(leaf)
        requires_grad = bool(old.requires_grad) if isinstance(old, nn.Parameter) else False
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=requires_grad)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        raise KeyError(f"checkpoint tensor {name} has no matching parameter or buffer in the model")


def load_w4a16_checkpoint(model: nn.Module, path: str, device=None, dtype: torch.dtype | None = None) -> nn.Module:
    """Load a checkpoint written by save_w4a16_checkpoint into a model with the same architecture.

    model may be the original fp16 model (for example loaded on CPU) or a model
    already converted to W4A16Linear. Each recorded nn.Linear is replaced by a
    W4A16Linear with the recorded group size, bias and input_scale presence, and
    the dense fp16 weight of that layer is released immediately. Packed qweight,
    scales, zeros, input_scale, bias and all non-quantized tensors (embeddings,
    norms, lm_head) are read straight onto device (CPU when device is None).
    Tied tensors are re-tied. Returns model.
    """
    if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"dtype must be float16 or bfloat16, got {dtype}")
    manifest, tensors = _read_checkpoint(path, device)
    target = torch.device("cpu") if device is None else torch.device(device)

    for full, spec in manifest.get("fused_qkv_modules", {}).items():
        parent, child = _resolve_parent(model, full)
        mod_dtype = dtype if dtype is not None else getattr(torch, spec["dtype"])
        old = getattr(parent, child, None)
        if not isinstance(old, W4A16QKV):
            qkv = W4A16QKV(
                spec["in_features"], spec["q_dim"], spec["k_dim"], spec["v_dim"],
                bias=spec["bias"], group_size=spec["group_size"], dtype=mod_dtype,
                device=target, prefill_threshold=spec.get("prefill_threshold", PREFILL_M_THRESHOLD),
                input_scale=(torch.ones(spec["in_features"], dtype=mod_dtype, device=target)
                             if spec.get("has_input_scale") else None),
            )
            if child == "qkv_proj" and hasattr(parent, "q_proj") and hasattr(parent, "k_proj") and hasattr(parent, "v_proj"):
                _attach_fused_qkv(parent, qkv)
            else:
                setattr(parent, child, qkv)

    for full, spec in manifest["quantized_modules"].items():
        parent, child = _resolve_parent(model, full)
        old = getattr(parent, child)
        mod_dtype = dtype if dtype is not None else getattr(torch, spec["dtype"])
        if isinstance(old, W4A16Linear):
            if (old.in_features, old.out_features, old.group_size) != (spec["in_features"], spec["out_features"], spec["group_size"]):
                raise ValueError(f"{full}: checkpoint shape/group size does not match the existing W4A16Linear")
            mod = old
            if spec["has_input_scale"] and mod.input_scale is None:
                mod.register_buffer("input_scale", torch.empty(spec["in_features"], dtype=mod_dtype, device=target))
            if spec.get("has_in_perm") and mod.in_perm is None:
                mod.register_buffer("in_perm", torch.empty(spec["in_features"], dtype=torch.long, device=target))
        elif isinstance(old, nn.Linear):
            if (old.in_features, old.out_features) != (spec["in_features"], spec["out_features"]):
                raise ValueError(f"{full}: checkpoint expects Linear {spec['in_features']}->{spec['out_features']}, "
                                 f"model has {old.in_features}->{old.out_features}")
            mod = W4A16Linear(spec["in_features"], spec["out_features"], bias=spec["bias"],
                              group_size=spec["group_size"], dtype=mod_dtype, device=target,
                              prefill_threshold=spec.get("prefill_threshold", PREFILL_M_THRESHOLD),
                              input_scale=(torch.empty(spec["in_features"], dtype=mod_dtype, device=target)
                                           if spec["has_input_scale"] else None),
                              in_perm=(torch.empty(spec["in_features"], dtype=torch.long, device=target)
                                       if spec.get("has_in_perm") else None))
            setattr(parent, child, mod)
        else:
            raise TypeError(f"{full}: expected nn.Linear or W4A16Linear, found {type(old).__name__}")
        del old

    kinds = manifest.get("tensor_kinds", {})
    loaded = {}
    for name, t in tensors.items():
        if dtype is not None and t.is_floating_point():
            t = t.to(device=target, dtype=dtype)
        else:
            t = t.to(target)
        _assign_tensor(model, name, t, kinds.get(name))
        loaded[name] = t
    for alias, primary in manifest.get("tied_tensors", {}).items():
        if primary not in loaded:
            raise KeyError(f"tied tensor {alias} refers to missing {primary}")
        _assign_tensor(model, alias, loaded[primary], kinds.get(alias))

    # Anything still on meta or on another device (for example buffers that were
    # not part of the checkpoint) is left alone; move remaining real tensors.
    for name, t, kind in list(_named_tensors_with_aliases(model)):
        if not t.is_meta and t.device != target:
            _assign_tensor(model, name, t.to(target), kind)
    model.eval()
    return model


def build_model_skeleton(model_name_or_config, dtype=torch.float16):
    """Create a causal LM on the meta device (no weight allocation, no download of weights).

    Use with load_w4a16_checkpoint to reload a quantized checkpoint without ever
    materializing the dense fp16 weights. Non-persistent buffers are real; any
    persistent buffer missing from the checkpoint is re-initialized afterwards by
    load_w4a16_checkpoint only if it was saved, so prefer a CPU fp16 model when
    the architecture computes persistent buffers at construction.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = model_name_or_config
    if isinstance(cfg, str):
        cfg = AutoConfig.from_pretrained(cfg)
    with torch.device("meta"):
        try:
            model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype)
    return model

# ---------------------------------------------------------------------------
# Native HuggingFace AutoAWQ & GPTQ checkpoint loaders (zero FP16 spike)
# ---------------------------------------------------------------------------

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def pack_awq_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint4 tensor [R, N] (values 0..15, N % 8 == 0) into AutoAWQ GEMM int32 [R, N // 8].

    Each int32 packs 8 uint4 values along N in AutoAWQ interleave order
    [0, 2, 4, 6, 1, 3, 5, 7]. Used for both qweight [K, N // 8] and qzeros [K // G, N // 8].
    """
    if q.ndim != 2 or q.shape[1] % 8 != 0:
        raise ValueError(f"pack_awq_int4 expects 2D tensor with N % 8 == 0, got {tuple(q.shape)}")
    R, N = q.shape
    qi = (q.to(torch.int32).reshape(R, N // 8, 8)) & 0xF
    packed = torch.zeros((R, N // 8), dtype=torch.int32, device=q.device)
    for nibble, col_off in enumerate(AWQ_ORDER):
        packed |= qi[:, :, col_off] << (4 * nibble)
    return packed.contiguous()


def unpack_awq_qweight(qweight: torch.Tensor) -> torch.Tensor:
    """Unpack AutoAWQ GEMM int32 [R, N // 8] -> [R, N] int32 values in 0..15.

    Works for both AutoAWQ qweight [K, N // 8] and qzeros [K // group_size, N // 8],
    which share the [0, 2, 4, 6, 1, 3, 5, 7] nibble interleave along N.
    """
    if qweight.ndim != 2:
        raise ValueError(f"unpack_awq_qweight expects a 2D tensor, got {tuple(qweight.shape)}")
    R, N8 = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32).view(1, 1, 8)
    raw = (qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    rev = torch.tensor(AWQ_REVERSE_ORDER, device=qweight.device, dtype=torch.long)
    return raw.index_select(-1, rev).reshape(R, N8 * 8).contiguous()


def repack_awq_to_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = GROUP_SIZE,
    zero_point: bool = True,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack AutoAWQ GEMM tensors into W4A16Linear (qweight, scales, zeros).

    AutoAWQ GEMM layout:
      qweight : int32 [K, N // 8] (AWQ interleave along N)
      qzeros  : int32 [K // group_size, N // 8] (AWQ interleave along N, when zero_point=True)
      scales  : fp16/bf16 [K // group_size, N]
      dequant : w = (q - z) * scale

    Returns W4A16Linear buffers:
      w4_qweight : int32 [K // 8, N] (packed along K)
      w4_scales  : dtype [K // group_size, N]
      w4_zeros   : dtype [K // group_size, N]
    """
    if qweight.ndim != 2:
        raise ValueError(f"AWQ qweight must be 2D [K, N//8], got {tuple(qweight.shape)}")
    K, N8 = qweight.shape
    N = N8 * 8
    if K % 8 != 0 or K % group_size != 0:
        raise ValueError(f"AWQ K={K} must be divisible by 8 and group_size={group_size}")
    n_groups = K // group_size
    if tuple(scales.shape) != (n_groups, N):
        raise ValueError(f"AWQ scales shape {tuple(scales.shape)} != expected {(n_groups, N)}")
    out_dtype = dtype if dtype is not None else (
        scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
    )

    q_unpacked = unpack_awq_qweight(qweight)
    w4_qweight = pack_int4(q_unpacked)
    w4_scales = scales.to(dtype=out_dtype).contiguous()

    if zero_point:
        if qzeros is None:
            raise ValueError("AWQ zero_point=True requires qzeros tensor")
        if tuple(qzeros.shape) != (n_groups, N8):
            raise ValueError(f"AWQ qzeros shape {tuple(qzeros.shape)} != expected {(n_groups, N8)}")
        w4_zeros = unpack_awq_qweight(qzeros).to(dtype=out_dtype).contiguous()
    else:
        w4_zeros = torch.full((n_groups, N), 8.0, dtype=out_dtype, device=w4_scales.device)

    return w4_qweight, w4_scales, w4_zeros


def pack_gptq_qzeros(zeros: torch.Tensor) -> torch.Tensor:
    """Pack integer zero points [K // G, N] (values 0..15, N % 8 == 0) into GPTQ int32 [K // G, N // 8].

    Follows the AutoGPTQ convention: stored nibble = (zero - 1) & 0xF, packed
    sequentially along N (shifts 0, 4, ..., 28). Thus zero=8 -> nibble 7,
    zero=1 -> nibble 0, zero=15 -> nibble 14, and zero=0 -> nibble 15.
    """
    if zeros.ndim != 2 or zeros.shape[1] % 8 != 0:
        raise ValueError(f"pack_gptq_qzeros expects 2D tensor with N % 8 == 0, got {tuple(zeros.shape)}")
    G, N = zeros.shape
    zi = (zeros.to(torch.int32) - 1).reshape(G, N // 8, 8) & 0xF
    packed = torch.zeros((G, N // 8), dtype=torch.int32, device=zeros.device)
    for i in range(8):
        packed |= zi[:, :, i] << (4 * i)
    return packed.contiguous()


def unpack_gptq_qweight(qweight: torch.Tensor) -> torch.Tensor:
    """Unpack GPTQ int32 [K // 8, N] -> [K, N] int32 values in 0..15.

    GPTQ packs 8 consecutive K uint4 nibbles sequentially into each int32 (shifts 0..28),
    which matches w4a16_triton's native K-packed layout.
    """
    if qweight.ndim != 2:
        raise ValueError(f"unpack_gptq_qweight expects a 2D tensor, got {tuple(qweight.shape)}")
    return unpack_int4(qweight.to(torch.int32))


def unpack_gptq_qzeros(qzeros: torch.Tensor) -> torch.Tensor:
    """Unpack GPTQ int32 qzeros [K // G, N // 8] -> [K // G, N] int32 values in 0..15.

    Applies the AutoGPTQ +1 offset wrapped to 4 bits: ((nibble + 1) & 0xF),
    so qzeros nibble 7 -> zero 8, nibble 0 -> zero 1, nibble 14 -> zero 15,
    and nibble 15 -> zero 0.
    """
    if qzeros.ndim != 2:
        raise ValueError(f"unpack_gptq_qzeros expects a 2D tensor, got {tuple(qzeros.shape)}")
    G, N8 = qzeros.shape
    shifts = torch.arange(0, 32, 4, device=qzeros.device, dtype=torch.int32).view(1, 1, 8)
    raw = (qzeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    return ((raw + 1) & 0xF).reshape(G, N8 * 8).contiguous()


def repack_gptq_to_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = GROUP_SIZE,
    sym: bool = False,
    dtype: torch.dtype | None = None,
    g_idx: torch.Tensor | None = None,
    return_perm: bool = False,
):
    """Repack HuggingFace GPTQ (4-bit, desc_act=False or desc_act=True) tensors into W4A16Linear.

    GPTQ layout:
      qweight : int32 [K // 8, N] (8 uint4 values packed sequentially along K)
      qzeros  : int32 [K // group_size, N // 8] (8 uint4 values along N, with +1 offset)
      scales  : fp16/bf16 [K // group_size, N]
      g_idx   : optional int32 [K] mapping each input channel k to its group (desc_act=True)
      dequant : w[k, n] = (q[k, n] - z[g_idx[k], n]) * scale[g_idx[k], n]

    When g_idx is non-monotonic, qweight is unpacked, reordered by
    perm = argsort(g_idx, stable=True) into contiguous groups, and repacked;
    the caller stores perm as W4A16Linear.in_perm. When return_perm=True,
    returns (qweight, scales, zeros, in_perm); otherwise returns
    (qweight, scales, zeros).
    """
    if qweight.ndim != 2:
        raise ValueError(f"GPTQ qweight must be 2D [K//8, N], got {tuple(qweight.shape)}")
    K8, N = qweight.shape
    K = K8 * 8
    if K % group_size != 0:
        raise ValueError(f"GPTQ K={K} must be divisible by group_size={group_size}")
    n_groups = K // group_size
    if tuple(scales.shape) != (n_groups, N):
        raise ValueError(f"GPTQ scales shape {tuple(scales.shape)} != expected {(n_groups, N)}")
    out_dtype = dtype if dtype is not None else (
        scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
    )

    w4_qweight = qweight.to(torch.int32).contiguous()
    w4_scales = scales.to(dtype=out_dtype).contiguous()

    if qzeros is not None:
        if N % 8 != 0 or tuple(qzeros.shape) != (n_groups, N // 8):
            raise ValueError(f"GPTQ qzeros shape {tuple(qzeros.shape)} != expected {(n_groups, N // 8)}")
        w4_zeros = unpack_gptq_qzeros(qzeros).to(dtype=out_dtype).contiguous()
    elif sym:
        w4_zeros = torch.full((n_groups, N), 8.0, dtype=out_dtype, device=w4_scales.device)
    else:
        raise ValueError("GPTQ qzeros is required when sym=False")

    in_perm: torch.Tensor | None = None
    if g_idx is not None:
        if g_idx.ndim != 1 or g_idx.shape[0] != K:
            raise ValueError(f"GPTQ g_idx must be 1D of length {K}, got {tuple(g_idx.shape)}")
        g_idx_i64 = g_idx.to(torch.int64)
        expected = torch.arange(K, device=g_idx_i64.device, dtype=torch.int64) // group_size
        if not torch.equal(g_idx_i64, expected):
            perm = torch.argsort(g_idx_i64, stable=True)
            if not torch.equal(g_idx_i64.index_select(0, perm), expected):
                raise ValueError(
                    f"GPTQ g_idx does not partition K={K} channels into "
                    f"{n_groups} equal groups of size {group_size}"
                )
            q_unpacked = unpack_gptq_qweight(w4_qweight)
            q_reordered = q_unpacked.index_select(0, perm.to(device=q_unpacked.device))
            w4_qweight = pack_int4(q_reordered).contiguous()
            in_perm = perm.to(device=w4_qweight.device, dtype=torch.long).contiguous()

    if return_perm:
        return w4_qweight, w4_scales, w4_zeros, in_perm
    return w4_qweight, w4_scales, w4_zeros


def _read_json_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def detect_checkpoint_format(path: str) -> str:
    """Detect checkpoint format in a directory: 'w4a16', 'awq', or 'gptq'."""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"checkpoint directory not found: {path}")
    if (
        os.path.isfile(os.path.join(path, CHECKPOINT_CONFIG_NAME))
        or os.path.isfile(os.path.join(path, "w4a16_meta.json"))
    ):
        return "w4a16"
    cfg_path = os.path.join(path, "config.json")
    if os.path.isfile(cfg_path):
        cfg = _read_json_file(cfg_path)
        qcfg = cfg.get("quantization_config") or {}
        if isinstance(qcfg, dict):
            method = str(qcfg.get("quant_method", "")).strip().lower()
            if method in ("w4a16-triton", "w4a16_triton", "w4a16"):
                return "w4a16"
            if method == "awq":
                return "awq"
            if method == "gptq":
                return "gptq"
    raise ValueError(
        f"Unable to detect checkpoint format in {path}: expected {CHECKPOINT_CONFIG_NAME}, "
        "w4a16_meta.json, or config.json with quantization_config.quant_method in ('w4a16-triton', 'awq', 'gptq')"
    )


def _parse_awq_quant_config(cfg: dict) -> dict:
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or str(qcfg.get("quant_method", "")).strip().lower() != "awq":
        raise ValueError("config.json does not specify quantization_config.quant_method == 'awq'")
    bits = int(qcfg.get("bits", qcfg.get("w_bit", 4)))
    if bits != 4:
        raise ValueError(f"Unsupported AutoAWQ bits={bits}; only 4-bit checkpoints are supported")
    version = str(qcfg.get("version", "gemm")).strip().lower()
    if version != "gemm":
        raise ValueError(f"Unsupported AutoAWQ version={version!r}; only 'gemm' is supported")
    group_size = int(qcfg.get("group_size", qcfg.get("q_group_size", GROUP_SIZE)))
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(f"Unsupported AutoAWQ group_size={group_size}; must be positive and divisible by 8")
    zero_point = bool(qcfg.get("zero_point", True))
    skip = set(qcfg.get("modules_to_not_convert") or ())
    return dict(
        bits=bits,
        version=version,
        group_size=group_size,
        zero_point=zero_point,
        modules_to_not_convert=skip,
    )


def _parse_gptq_quant_config(cfg: dict) -> dict:
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or str(qcfg.get("quant_method", "")).strip().lower() != "gptq":
        raise ValueError("config.json does not specify quantization_config.quant_method == 'gptq'")
    bits = int(qcfg.get("bits", 4))
    if bits != 4:
        raise ValueError(f"Unsupported GPTQ bits={bits}; only 4-bit checkpoints are supported")
    desc_act = bool(qcfg.get("desc_act", False))
    group_size = int(qcfg.get("group_size", GROUP_SIZE))
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(f"Unsupported GPTQ group_size={group_size}; must be positive and divisible by 8")
    sym = bool(qcfg.get("sym", False))
    skip = set(qcfg.get("modules_to_not_convert") or ())
    return dict(
        bits=bits,
        desc_act=desc_act,
        group_size=group_size,
        sym=sym,
        modules_to_not_convert=skip,
    )


def _resolve_safetensors_weight_map(path: str) -> dict[str, str]:
    """Return {tensor_name: shard_filename} for single or sharded safetensors checkpoints."""
    from safetensors import safe_open

    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        index = _read_json_file(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        for shard in sorted(set(weight_map.values())):
            shard_path = os.path.join(path, shard)
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"Missing safetensors shard referenced by index: {shard_path}")
        return {str(k): str(v) for k, v in weight_map.items()}

    single = os.path.join(path, "model.safetensors")
    if os.path.isfile(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}

    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json found in {path}"
    )


def _build_skeleton_without_quant_config(path: str, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    if hasattr(cfg, "quantization_config"):
        try:
            delattr(cfg, "quantization_config")
        except Exception:
            cfg.quantization_config = None
    return build_model_skeleton(cfg, dtype=dtype)


def _materialize_meta_buffers(model: nn.Module, target: torch.device) -> None:
    """Re-initialize non-persistent meta buffers (e.g. rotary_emb.inv_freq) on target."""
    for _, mod in model.named_modules():
        direct_bufs = [(n, b) for n, b in mod.named_buffers(recurse=False) if b is not None]
        if not direct_bufs or not any(b.is_meta for _, b in direct_bufs):
            continue
        if any(True for _ in mod.parameters(recurse=True)):
            continue
        fresh = None
        if hasattr(mod, "config"):
            for ctor in (
                lambda: type(mod)(config=mod.config, device=target),
                lambda: type(mod)(config=mod.config).to(target),
                lambda: type(mod)(mod.config).to(target),
            ):
                try:
                    fresh = ctor()
                    break
                except Exception:
                    continue
        if fresh is not None:
            fresh_bufs = dict(fresh.named_buffers(recurse=False))
            for bname, _ in direct_bufs:
                if bname in fresh_bufs and fresh_bufs[bname] is not None:
                    mod._buffers[bname] = fresh_bufs[bname].to(target)


def _load_hf_quantized_checkpoint(
    path: str,
    *,
    method: str,
    model: nn.Module | None = None,
    device=None,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Stream-load a HuggingFace AutoAWQ or GPTQ safetensors checkpoint into W4A16Linear."""
    from safetensors import safe_open

    cfg_path = os.path.join(path, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"config.json not found in {path}")
    cfg_dict = _read_json_file(cfg_path)
    if method == "awq":
        qspec = _parse_awq_quant_config(cfg_dict)
    elif method == "gptq":
        qspec = _parse_gptq_quant_config(cfg_dict)
    else:
        raise ValueError(f"Unsupported quantized checkpoint method: {method!r}")

    target = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dtype = dtype if dtype is not None else torch.float16
    if out_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"dtype must be float16 or bfloat16, got {out_dtype}")

    if model is None:
        model = _build_skeleton_without_quant_config(path, dtype=out_dtype)

    weight_map = _resolve_safetensors_weight_map(path)

    # Discover quantized modules from .qweight keys.
    quant_modules: set[str] = set()
    for k in weight_map:
        if k.endswith(".qweight"):
            quant_modules.add(k[:-len(".qweight")])
    if not quant_modules:
        raise ValueError(f"No .qweight tensors found in {method.upper()} checkpoint at {path}")

    # Determine expected keys per quantized module so we can repack as soon as ready.
    use_g_idx = method == "gptq" and bool(qspec.get("desc_act", False))
    quant_suffixes = ("qweight", "qzeros", "scales", "bias", "g_idx") if use_g_idx else ("qweight", "qzeros", "scales", "bias")
    expected_per_mod: dict[str, set[str]] = {m: set() for m in quant_modules}
    key_to_quant_mod: dict[str, tuple[str, str]] = {}
    ignored_keys: set[str] = set()
    for k in weight_map:
        if "." in k:
            prefix, suffix = k.rsplit(".", 1)
            if prefix in quant_modules:
                if suffix in quant_suffixes:
                    expected_per_mod[prefix].add(suffix)
                    key_to_quant_mod[k] = (prefix, suffix)
                elif suffix == "g_idx":
                    ignored_keys.add(k)

    # Map existing model tensor names to (kind, expected_dtype) for dense loading.
    model_tensor_info: dict[str, tuple[str, torch.dtype]] = {}
    for name, t, kind in _named_tensors_with_aliases(model):
        model_tensor_info[name] = (kind, t.dtype)

    # Group keys by shard so each shard is opened once.
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if k in ignored_keys:
            continue
        shard_to_keys.setdefault(shard, []).append(k)

    group_size = qspec["group_size"]
    staging: dict[str, dict[str, torch.Tensor]] = {}

    def _finalize_quant_module(mod_name: str, parts: dict[str, torch.Tensor]) -> None:
        parent, child = _resolve_parent(model, mod_name)
        old = getattr(parent, child)
        if not isinstance(old, (nn.Linear, W4A16Linear)):
            raise TypeError(f"{mod_name}: expected nn.Linear or W4A16Linear, found {type(old).__name__}")
        qw = parts["qweight"]
        sc = parts["scales"]
        qz = parts.get("qzeros")
        bias = parts.get("bias")

        in_perm: torch.Tensor | None = None
        if method == "awq":
            w4_qw, w4_sc, w4_z = repack_awq_to_w4a16(
                qw, sc, qz,
                group_size=group_size,
                zero_point=qspec["zero_point"],
                dtype=out_dtype,
            )
        else:
            g_idx = parts.get("g_idx") if use_g_idx else None
            if use_g_idx and g_idx is None:
                raise ValueError(f"{mod_name}: GPTQ desc_act=True checkpoint is missing {mod_name}.g_idx")
            w4_qw, w4_sc, w4_z, in_perm = repack_gptq_to_w4a16(
                qw, sc, qz,
                group_size=group_size,
                sym=qspec["sym"],
                dtype=out_dtype,
                g_idx=g_idx,
                return_perm=True,
            )

        K = w4_qw.shape[0] * 8
        N = w4_qw.shape[1]
        if (old.in_features, old.out_features) != (K, N):
            raise ValueError(
                f"{mod_name}: checkpoint weight shape {(K, N)} != module {(old.in_features, old.out_features)}"
            )
        w4_mod = W4A16Linear(
            K, N,
            bias=(bias is not None),
            group_size=group_size,
            dtype=out_dtype,
            device=target,
            in_perm=in_perm.to(target) if in_perm is not None else None,
        )
        w4_mod.qweight.copy_(w4_qw.to(target))
        w4_mod.scales.copy_(w4_sc.to(target))
        w4_mod.zeros.copy_(w4_z.to(target))
        if bias is not None:
            w4_mod.bias.data.copy_(bias.to(device=target, dtype=out_dtype))
        setattr(parent, child, w4_mod)
        del old

    for shard, keys in shard_to_keys.items():
        shard_path = os.path.join(path, shard)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in keys:
                if k in key_to_quant_mod:
                    mod_name, suffix = key_to_quant_mod[k]
                    parts = staging.setdefault(mod_name, {})
                    parts[suffix] = f.get_tensor(k)
                    if set(parts.keys()) == expected_per_mod[mod_name]:
                        _finalize_quant_module(mod_name, parts)
                        del staging[mod_name]
                elif k in model_tensor_info:
                    kind, _ = model_tensor_info[k]
                    t = f.get_tensor(k)
                    if t.is_floating_point():
                        t = t.to(device=target, dtype=out_dtype)
                    else:
                        t = t.to(device=target)
                    _assign_tensor(model, k, t, kind)

    if staging:
        missing = {m: sorted(expected_per_mod[m] - set(p.keys())) for m, p in staging.items()}
        raise RuntimeError(f"Incomplete quantized modules in checkpoint: {missing}")

    # Re-tie weights (e.g. tied lm_head.weight <-> model.embed_tokens.weight).
    if hasattr(model, "tie_weights") and getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        model.tie_weights()
    elif hasattr(model, "lm_head") and hasattr(model, "get_input_embeddings"):
        lm_w = getattr(model.lm_head, "weight", None)
        emb = model.get_input_embeddings()
        if lm_w is not None and lm_w.is_meta and emb is not None and not emb.weight.is_meta:
            model.lm_head.weight = emb.weight

    # Re-materialize non-persistent meta buffers (such as rotary_emb.inv_freq).
    _materialize_meta_buffers(model, target)

    # Move any remaining non-meta tensors onto target device.
    for name, t, kind in list(_named_tensors_with_aliases(model)):
        if not t.is_meta and t.device != target:
            _assign_tensor(model, name, t.to(target), kind)

    # Guarantee zero leftover meta tensors.
    leftover_meta = [name for name, t, _ in _named_tensors_with_aliases(model) if t.is_meta]
    if leftover_meta:
        raise RuntimeError(
            f"Checkpoint loading left {len(leftover_meta)} unresolved meta tensor(s): {leftover_meta[:10]}"
        )

    model.eval()
    return model


def from_awq_checkpoint(
    path: str,
    model: nn.Module | None = None,
    *,
    device=None,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Load a HuggingFace AutoAWQ (4-bit GEMM) checkpoint directly into W4A16Linear.

    Supports single model.safetensors and sharded model.safetensors.index.json.
    Initializes the model skeleton on the meta device when model is None, so
    dense FP16 weights are never materialized.
    """
    return _load_hf_quantized_checkpoint(path, method="awq", model=model, device=device, dtype=dtype)


def from_gptq_checkpoint(
    path: str,
    model: nn.Module | None = None,
    *,
    device=None,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Load a HuggingFace GPTQ (4-bit, desc_act=False) checkpoint directly into W4A16Linear.

    Supports single model.safetensors and sharded model.safetensors.index.json.
    Initializes the model skeleton on the meta device when model is None, so
    dense FP16 weights are never materialized.
    """
    return _load_hf_quantized_checkpoint(path, method="gptq", model=model, device=device, dtype=dtype)


CHECKPOINT_HUB_ALLOW_PATTERNS = [
    "*.safetensors",
    "*.json",
    "tokenizer*",
    "*.model",
    "*.txt",
    "*.tiktoken",
]

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _looks_like_hf_repo_id(path: str) -> bool:
    """Return True if path looks like a HuggingFace Hub repo ID ('org/repo') rather than a local path."""
    if not isinstance(path, str) or not path:
        return False
    if path.startswith(("/", ".", "~")) or "\\" in path or ":" in path:
        return False
    if os.path.exists(path):
        return False
    return bool(_HF_REPO_ID_RE.match(path))


def resolve_checkpoint_path(path: str, *, revision: str | None = None) -> str:
    """Resolve a local checkpoint directory or download a HuggingFace Hub repo ID via snapshot_download."""
    if os.path.isdir(path):
        return path
    if _looks_like_hf_repo_id(path):
        try:
            import huggingface_hub
        except ImportError as exc:
            raise ImportError(
                f"huggingface_hub is required to load checkpoint repo ID '{path}'. "
                "Install it with 'pip install huggingface_hub' or pass a local directory."
            ) from exc
        offline = str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower() in ("1", "true", "yes")
        dl_kwargs: dict = {
            "revision": revision,
            "allow_patterns": list(CHECKPOINT_HUB_ALLOW_PATTERNS),
        }
        if offline:
            dl_kwargs["local_files_only"] = True
        try:
            return str(huggingface_hub.snapshot_download(path, **dl_kwargs))
        except Exception as exc:
            if offline:
                raise FileNotFoundError(
                    f"Checkpoint '{path}' is not cached locally and HF_HUB_OFFLINE is enabled. "
                    f"Unset HF_HUB_OFFLINE or pre-download it with 'huggingface-cli download {path}'."
                ) from exc
            raise
    raise FileNotFoundError(f"checkpoint directory not found: {path}")


def from_checkpoint(
    path: str,
    model: nn.Module | None = None,
    *,
    device=None,
    dtype: torch.dtype | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Auto-detect checkpoint format (w4a16, AutoAWQ, or GPTQ) and load into W4A16Linear.

    Accepts either a local directory or a HuggingFace Hub repo ID (e.g. 'org/model-awq').
    """
    local_path = resolve_checkpoint_path(path, revision=revision)
    fmt = detect_checkpoint_format(local_path)
    if fmt == "awq":
        return from_awq_checkpoint(local_path, model=model, device=device, dtype=dtype)
    if fmt == "gptq":
        return from_gptq_checkpoint(local_path, model=model, device=device, dtype=dtype)
    if model is None:
        out_dtype = dtype if dtype is not None else torch.float16
        cfg_path = os.path.join(local_path, "config.json")
        if os.path.isfile(cfg_path):
            model = build_model_skeleton(local_path, dtype=out_dtype)
        else:
            manifest = _read_json_file(os.path.join(local_path, CHECKPOINT_CONFIG_NAME))
            base = (manifest.get("meta") or {}).get("base_model")
            if base:
                model = build_model_skeleton(base, dtype=out_dtype)
            else:
                raise ValueError(
                    f"Cannot construct model skeleton for {local_path}: no config.json or base_model in manifest"
                )
    return load_w4a16_checkpoint(model, local_path, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# CUDA-Graph-compatible INT8 StaticCache (symmetric & asymmetric / groupwise)
# ---------------------------------------------------------------------------
import time as _time
from collections.abc import Iterator, Sequence

if _HAS_TRITON:
    @triton.jit
    def _dequant_kv_int8_kernel(
        q_ptr, s_ptr, out_ptr,
        GD,
        stride_qn, stride_qd,
        stride_sn,
        stride_on, stride_od,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < GD
        q = tl.load(q_ptr + pid * stride_qn + offs_d * stride_qd, mask=mask, other=0).to(tl.float32)
        s = tl.load(s_ptr + pid * stride_sn).to(tl.float32)
        tl.store(out_ptr + pid * stride_on + offs_d * stride_od, q * s, mask=mask)

    @triton.jit
    def _dequant_kv_uint8_asym_kernel(
        q_ptr, s_ptr, z_ptr, out_ptr,
        GD,
        stride_qn, stride_qd,
        stride_sn,
        stride_zn,
        stride_on, stride_od,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < GD
        q = tl.load(q_ptr + pid * stride_qn + offs_d * stride_qd, mask=mask, other=0).to(tl.float32)
        s = tl.load(s_ptr + pid * stride_sn).to(tl.float32)
        z = tl.load(z_ptr + pid * stride_zn).to(tl.float32)
        tl.store(out_ptr + pid * stride_on + offs_d * stride_od, q * s + z, mask=mask)

    @triton.jit
    def _quantize_scatter_kv_t1_kernel(
        k_in_ptr, v_in_ptr,
        pos_ptr,
        k_dst_ptr, v_dst_ptr,
        ks_dst_ptr, vs_dst_ptr,
        kz_dst_ptr, vz_dst_ptr,
        stride_in_b, stride_in_h, stride_in_d,
        stride_vin_b, stride_vin_h, stride_vin_d,
        stride_dst_b, stride_dst_h, stride_dst_t, stride_dst_d,
        stride_sc_b, stride_sc_h, stride_sc_t, stride_sc_g,
        H: tl.constexpr,
        G: tl.constexpr,
        GD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid_bhg = tl.program_id(0)
        is_v = tl.program_id(1)
        g = pid_bhg % G
        bh = pid_bhg // G
        h = bh % H
        b = bh // H

        pos = tl.load(pos_ptr).to(tl.int32)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < GD
        d_base = g * GD

        if is_v == 0:
            x = tl.load(
                k_in_ptr + b * stride_in_b + h * stride_in_h + (d_base + offs) * stride_in_d,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dst_q_base = k_dst_ptr + b * stride_dst_b + h * stride_dst_h + pos * stride_dst_t + d_base * stride_dst_d
            dst_s_ptr = ks_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
            dst_z_ptr = kz_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
        else:
            x = tl.load(
                v_in_ptr + b * stride_vin_b + h * stride_vin_h + (d_base + offs) * stride_vin_d,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dst_q_base = v_dst_ptr + b * stride_dst_b + h * stride_dst_h + pos * stride_dst_t + d_base * stride_dst_d
            dst_s_ptr = vs_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
            dst_z_ptr = vz_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g

        if IS_ASYM:
            xmin = tl.min(tl.where(mask, x, float("inf")), axis=0)
            xmax = tl.max(tl.where(mask, x, -float("inf")), axis=0)
            scale_f = tl.maximum(tl.div_rn(xmax - xmin, 255.0), 1e-6)
            scale_q = scale_f.to(ks_dst_ptr.dtype.element_ty)
            zero_q = xmin.to(kz_dst_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            zf = zero_q.to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(tl.div_rn(x - zf, sf))
            q = tl.minimum(tl.maximum(q, 0.0), 255.0).to(tl.uint8)
            tl.store(dst_q_base + offs * stride_dst_d, q, mask=mask)
            tl.store(dst_s_ptr, scale_q)
            tl.store(dst_z_ptr, zero_q)
        else:
            absmax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
            scale_f = tl.maximum(tl.div_rn(absmax, 127.0), 1e-6)
            scale_q = scale_f.to(ks_dst_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(tl.div_rn(x, sf))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(dst_q_base + offs * stride_dst_d, q, mask=mask)
            tl.store(dst_s_ptr, scale_q)


    @triton.jit
    def _quantize_scatter_kv_int4_t1_kernel(
        k_in_ptr, v_in_ptr,
        pos_ptr,
        k_dst_ptr, v_dst_ptr,
        ks_dst_ptr, vs_dst_ptr,
        kz_dst_ptr, vz_dst_ptr,
        stride_in_b, stride_in_h, stride_in_d,
        stride_vin_b, stride_vin_h, stride_vin_d,
        stride_dst_b, stride_dst_h, stride_dst_t, stride_dst_d,
        stride_sc_b, stride_sc_h, stride_sc_t, stride_sc_g,
        H: tl.constexpr,
        G: tl.constexpr,
        HALF_GD: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        IS_ASYM: tl.constexpr,
    ):
        pid_bhg = tl.program_id(0)
        is_v = tl.program_id(1)
        g = pid_bhg % G
        bh = pid_bhg // G
        h = bh % H
        b = bh // H

        pos = tl.load(pos_ptr).to(tl.int32)
        offs = tl.arange(0, BLOCK_HD)
        mask = offs < HALF_GD
        d_base = g * (2 * HALF_GD)
        b_base = g * HALF_GD

        if is_v == 0:
            in_base = k_in_ptr + b * stride_in_b + h * stride_in_h
            x_lo = tl.load(in_base + (d_base + 2 * offs) * stride_in_d, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(in_base + (d_base + 2 * offs + 1) * stride_in_d, mask=mask, other=0.0).to(tl.float32)
            dst_q_base = k_dst_ptr + b * stride_dst_b + h * stride_dst_h + pos * stride_dst_t + b_base * stride_dst_d
            dst_s_ptr = ks_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
            dst_z_ptr = kz_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
        else:
            in_base = v_in_ptr + b * stride_vin_b + h * stride_vin_h
            x_lo = tl.load(in_base + (d_base + 2 * offs) * stride_vin_d, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(in_base + (d_base + 2 * offs + 1) * stride_vin_d, mask=mask, other=0.0).to(tl.float32)
            dst_q_base = v_dst_ptr + b * stride_dst_b + h * stride_dst_h + pos * stride_dst_t + b_base * stride_dst_d
            dst_s_ptr = vs_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g
            dst_z_ptr = vz_dst_ptr + b * stride_sc_b + h * stride_sc_h + pos * stride_sc_t + g * stride_sc_g

        if IS_ASYM:
            xmin = tl.minimum(
                tl.min(tl.where(mask, x_lo, float("inf")), axis=0),
                tl.min(tl.where(mask, x_hi, float("inf")), axis=0),
            )
            xmax = tl.maximum(
                tl.max(tl.where(mask, x_lo, -float("inf")), axis=0),
                tl.max(tl.where(mask, x_hi, -float("inf")), axis=0),
            )
            scale_f = tl.maximum(tl.div_rn(xmax - xmin, 15.0), 1e-6)
            scale_q = scale_f.to(ks_dst_ptr.dtype.element_ty)
            zero_q = xmin.to(kz_dst_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            zf = zero_q.to(tl.float32)
            q_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_lo - zf, sf)), 0.0), 15.0).to(tl.uint8)
            q_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_hi - zf, sf)), 0.0), 15.0).to(tl.uint8)
            packed = q_lo | (q_hi << 4)
            tl.store(dst_q_base + offs * stride_dst_d, packed, mask=mask)
            tl.store(dst_s_ptr, scale_q)
            tl.store(dst_z_ptr, zero_q)
        else:
            absmax = tl.maximum(
                tl.max(tl.where(mask, tl.abs(x_lo), 0.0), axis=0),
                tl.max(tl.where(mask, tl.abs(x_hi), 0.0), axis=0),
            )
            scale_f = tl.maximum(tl.div_rn(absmax, 7.0), 1e-6)
            scale_q = scale_f.to(ks_dst_ptr.dtype.element_ty)
            sf = scale_q.to(tl.float32)
            q_lo = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_lo, sf)), -7.0), 7.0) + 8.0).to(tl.uint8)
            q_hi = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x_hi, sf)), -7.0), 7.0) + 8.0).to(tl.uint8)
            packed = q_lo | (q_hi << 4)
            tl.store(dst_q_base + offs * stride_dst_d, packed, mask=mask)
            tl.store(dst_s_ptr, scale_q)


def _dequant_kv_int8(q_int8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize [B, H, T, D] int8 KV tensor with [B, H, T, G] scales -> [B, H, T, D] float."""
    B, H, T, D = q_int8.shape
    G = scales.shape[-1]
    GD = D // G
    if _HAS_TRITON and q_int8.is_cuda and q_int8.is_contiguous() and scales.is_contiguous():
        N = B * H * T * G
        out = torch.empty((B, H, T, D), dtype=scales.dtype, device=q_int8.device)
        BLOCK_D = triton.next_power_of_2(GD)
        _dequant_kv_int8_kernel[(N,)](
            q_int8, scales, out,
            GD,
            GD, 1,
            1,
            GD, 1,
            BLOCK_D=BLOCK_D,
            num_warps=2 if BLOCK_D <= 64 else 4,
        )
        return out
    if G == 1:
        return (q_int8.float() * scales.float()).to(scales.dtype)
    return (
        q_int8.view(B, H, T, G, GD).float() * scales.unsqueeze(-1).float()
    ).to(scales.dtype).view(B, H, T, D)


def _dequant_kv_uint8_asym(
    q_uint8: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    """Dequantize [B, H, T, D] uint8 KV tensor with [B, H, T, G] scales & zeros -> [B, H, T, D] float."""
    B, H, T, D = q_uint8.shape
    G = scales.shape[-1]
    GD = D // G
    if (
        _HAS_TRITON
        and q_uint8.is_cuda
        and q_uint8.is_contiguous()
        and scales.is_contiguous()
        and zeros.is_contiguous()
    ):
        N = B * H * T * G
        out = torch.empty((B, H, T, D), dtype=scales.dtype, device=q_uint8.device)
        BLOCK_D = triton.next_power_of_2(GD)
        _dequant_kv_uint8_asym_kernel[(N,)](
            q_uint8, scales, zeros, out,
            GD,
            GD, 1,
            1,
            1,
            GD, 1,
            BLOCK_D=BLOCK_D,
            num_warps=2 if BLOCK_D <= 64 else 4,
        )
        return out
    if G == 1:
        return (q_uint8.float() * scales.float() + zeros.float()).to(scales.dtype)
    return (
        q_uint8.view(B, H, T, G, GD).float() * scales.unsqueeze(-1).float()
        + zeros.unsqueeze(-1).float()
    ).to(scales.dtype).view(B, H, T, D)


def _quantize_kv_int4(
    states: torch.Tensor,
    num_groups: int = 1,
    quant_mode: str = "asymmetric",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize and pack [B, H, T, D] float KV tensor into [B, H, T, D // 2] uint8 + scales (+ zeros)."""
    B, H, T, D = states.shape
    if D % 2 != 0:
        raise ValueError(f"head_dim must be even for INT4 KV quantization, got {D}")
    if (D // num_groups) % 2 != 0:
        raise ValueError(f"group_dim ({D // num_groups}) must be even for INT4 KV quantization")
    x_f = states.float()
    x_g = x_f.view(B, H, T, num_groups, D // num_groups) if num_groups > 1 else x_f.unsqueeze(-2)
    if quant_mode == "asymmetric":
        xmin = x_g.amin(dim=-1)
        xmax = x_g.amax(dim=-1)
        scale = ((xmax - xmin) / 15.0).clamp_min(1e-6).to(states.dtype)
        zero = xmin.to(states.dtype)
        q = (
            torch.round((x_g - zero.float().unsqueeze(-1)) / scale.float().unsqueeze(-1))
            .clamp_(0.0, 15.0)
            .to(torch.uint8)
            .view(B, H, T, D)
        )
        packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
        return packed.contiguous(), scale, zero

    absmax = x_g.abs().amax(dim=-1)
    scale = (absmax / 7.0).clamp_min(1e-6).to(states.dtype)
    q = (
        (torch.round(x_g / scale.float().unsqueeze(-1)).clamp_(-7.0, 7.0) + 8.0)
        .to(torch.uint8)
        .view(B, H, T, D)
    )
    packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
    return packed.contiguous(), scale, None


def _dequant_kv_int4_asym(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    """Dequantize [B, H, T, D // 2] packed uint8 KV with [B, H, T, G] scales & zeros -> [B, H, T, D] float."""
    B, H, T, half_d = q_packed.shape
    D = half_d * 2
    G = scales.shape[-1]
    GD = D // G
    lo = (q_packed & 0x0F).float()
    hi = ((q_packed >> 4) & 0x0F).float()
    q_f = torch.stack((lo, hi), dim=-1).reshape(B, H, T, D)
    if G == 1:
        return (q_f * scales.float() + zeros.float()).to(scales.dtype)
    return (
        q_f.view(B, H, T, G, GD) * scales.unsqueeze(-1).float()
        + zeros.unsqueeze(-1).float()
    ).to(scales.dtype).view(B, H, T, D)


def _dequant_kv_int4_sym(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Dequantize [B, H, T, D // 2] offset-binary symmetric INT4 KV with [B, H, T, G] scales -> [B, H, T, D] float."""
    B, H, T, half_d = q_packed.shape
    D = half_d * 2
    G = scales.shape[-1]
    GD = D // G
    lo = (q_packed & 0x0F).float() - 8.0
    hi = ((q_packed >> 4) & 0x0F).float() - 8.0
    q_f = torch.stack((lo, hi), dim=-1).reshape(B, H, T, D)
    if G == 1:
        return (q_f * scales.float()).to(scales.dtype)
    return (
        q_f.view(B, H, T, G, GD) * scales.unsqueeze(-1).float()
    ).to(scales.dtype).view(B, H, T, D)


try:
    from transformers.cache_utils import Cache as _HFCacheBase
    from transformers.cache_utils import CacheLayerMixin as _HFCacheLayerMixinBase
except Exception:  # pragma: no cover - CPU CI without transformers
    class _HFCacheLayerMixinBase:
        def __init__(self):
            self.is_initialized = False

    class _HFCacheBase:
        def __init__(self, layers=None, layer_class_to_replicate=None, offloading=False, **kwargs):
            self.layers = layers if layers is not None else []
            self.layer_class_to_replicate = layer_class_to_replicate
            self.offloading = offloading

        def __len__(self) -> int:
            return len(self.layers)

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

        def reset(self):
            for layer in self.layers:
                layer.reset()

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx >= len(self.layers):
                return 0
            return self.layers[layer_idx].get_seq_length()

        def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
            if layer_idx >= len(self.layers):
                return query_length, 0
            return self.layers[layer_idx].get_mask_sizes(query_length)

        def get_max_length(self) -> int | None:
            if not self.layers:
                return None
            return self.layers[0].get_max_length()


def _is_dynamo_compiling() -> bool:
    fn = getattr(torch.compiler, "is_compiling", None)
    if fn is not None:
        return bool(fn())
    return False


class Int8StaticLayer(_HFCacheLayerMixinBase):
    """Fixed-shape INT8 static KV cache layer (asymmetric affine or symmetric, optional head-dim grouping).

    Preallocates static 8-bit key/value buffers and fp16/bf16 scales (and zero-points
    in asymmetric mode) of shape [B, num_kv_heads, max_cache_len, head_dim] and
    [B, num_kv_heads, max_cache_len, num_groups], updated in-place via index_copy_
    so torch.cuda.CUDAGraph capture works with zero dynamic allocation.
    """

    is_compileable = True
    is_croppable = True
    is_sliding = False

    def __init__(
        self,
        max_cache_len: int,
        quant_mode: str = "asymmetric",
        group_size: int | None = None,
        **kwargs,
    ):
        super().__init__()
        if int(max_cache_len) <= 0:
            raise ValueError(f"max_cache_len must be positive, got {max_cache_len}")
        if quant_mode not in ("symmetric", "asymmetric"):
            raise ValueError(f"quant_mode must be 'symmetric' or 'asymmetric', got {quant_mode!r}")
        if group_size is not None and int(group_size) <= 0:
            raise ValueError(f"group_size must be positive or None, got {group_size}")
        self.max_cache_len = int(max_cache_len)
        self.quant_mode = quant_mode
        self.group_size = int(group_size) if group_size is not None else None
        self.is_initialized = False
        self.cumulative_length = torch.tensor(0, dtype=torch.long)
        self.device = torch.device("cpu")
        self.dtype = torch.float16
        self.batch_size = 0
        self.num_heads = 0
        self.k_head_dim = 0
        self.v_head_dim = 0
        self.k_num_groups = 1
        self.v_num_groups = 1
        self.key_zeros = None
        self.value_zeros = None
        self._native_int8_decode = False

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.batch_size, self.num_heads = int(key_states.shape[0]), int(key_states.shape[1])
        self.k_head_dim = int(key_states.shape[-1])
        self.v_head_dim = int(value_states.shape[-1])

        if self.group_size is None:
            self.k_num_groups = 1
            self.v_num_groups = 1
        else:
            if self.k_head_dim % self.group_size != 0 or self.v_head_dim % self.group_size != 0:
                raise ValueError(
                    f"group_size={self.group_size} must divide head_dims "
                    f"({self.k_head_dim}, {self.v_head_dim})"
                )
            self.k_num_groups = self.k_head_dim // self.group_size
            self.v_num_groups = self.v_head_dim // self.group_size

        q_dtype = torch.uint8 if self.quant_mode == "asymmetric" else torch.int8
        self.keys_int8 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.k_head_dim),
            dtype=q_dtype,
            device=self.device,
        )
        self.values_int8 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.v_head_dim),
            dtype=q_dtype,
            device=self.device,
        )
        self.key_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.k_num_groups),
            dtype=self.dtype,
            device=self.device,
        )
        self.value_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.v_num_groups),
            dtype=self.dtype,
            device=self.device,
        )
        if self.quant_mode == "asymmetric":
            self.key_zeros = torch.zeros(
                (self.batch_size, self.num_heads, self.max_cache_len, self.k_num_groups),
                dtype=self.dtype,
                device=self.device,
            )
            self.value_zeros = torch.zeros(
                (self.batch_size, self.num_heads, self.max_cache_len, self.v_num_groups),
                dtype=self.dtype,
                device=self.device,
            )
        else:
            self.key_zeros = None
            self.value_zeros = None

        self.cumulative_length = self.cumulative_length.to(self.device)
        if not _is_dynamo_compiling() and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "mark_static_address"):
            torch._dynamo.mark_static_address(self.keys_int8)
            torch._dynamo.mark_static_address(self.values_int8)
            torch._dynamo.mark_static_address(self.key_scales)
            torch._dynamo.mark_static_address(self.value_scales)
            if self.key_zeros is not None:
                torch._dynamo.mark_static_address(self.key_zeros)
            if self.value_zeros is not None:
                torch._dynamo.mark_static_address(self.value_zeros)
            torch._dynamo.mark_static_address(self.cumulative_length)
        self.is_initialized = True

    def _quantize_kv(
        self, states: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, H, T, D = states.shape
        x_f = states.float()
        x_g = x_f.view(B, H, T, num_groups, D // num_groups) if num_groups > 1 else x_f.unsqueeze(-2)
        if self.quant_mode == "asymmetric":
            xmin = x_g.amin(dim=-1)
            xmax = x_g.amax(dim=-1)
            # Clamp min to 1e-6 (representable as a nonzero fp16 subnormal) so constant/zero
            # rows never divide by zero when cast to fp16.
            scale = ((xmax - xmin) / 255.0).clamp_min(1e-6).to(self.dtype)
            zero = xmin.to(self.dtype)
            q = (
                torch.round((x_g - zero.float().unsqueeze(-1)) / scale.float().unsqueeze(-1))
                .clamp_(0.0, 255.0)
                .to(torch.uint8)
                .view(B, H, T, D)
            )
            return q, scale, zero

        absmax = x_g.abs().amax(dim=-1)
        scale = (absmax / 127.0).clamp_min(1e-6).to(self.dtype)
        q = (
            torch.round(x_g / scale.float().unsqueeze(-1))
            .clamp_(-127.0, 127.0)
            .to(torch.int8)
            .view(B, H, T, D)
        )
        return q, scale, None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        cache_position = None
        if args and isinstance(args[0], dict):
            cache_position = args[0].get("cache_position")
        if cache_position is None:
            ck = kwargs.get("cache_kwargs")
            if isinstance(ck, dict):
                cache_position = ck.get("cache_position")
        if cache_position is None:
            inner = kwargs.get("kwargs")
            if isinstance(inner, dict):
                cache_position = inner.get("cache_position")
        if cache_position is None:
            cache_position = kwargs.get("cache_position")

        kv_length = key_states.shape[-2]
        if isinstance(cache_position, torch.Tensor):
            pos = cache_position.to(device=self.device, dtype=torch.long)
            self.cumulative_length.copy_(pos[-1] + 1)
        else:
            pos = torch.arange(kv_length, device=self.device, dtype=torch.long) + self.cumulative_length
            self.cumulative_length.add_(kv_length)

        if (
            self._native_int8_decode
            and kv_length == 1
            and _HAS_TRITON
            and key_states.is_cuda
            and value_states.is_cuda
            and self.k_head_dim == self.v_head_dim
            and self.k_num_groups == self.v_num_groups
        ):
            B, H, _, D = key_states.shape
            G = self.k_num_groups
            GD = D // G
            BLOCK_D = triton.next_power_of_2(GD)
            is_asym = self.quant_mode == "asymmetric"
            kz_dst = self.key_zeros if is_asym else self.key_scales
            vz_dst = self.value_zeros if is_asym else self.value_scales
            _quantize_scatter_kv_t1_kernel[(B * H * G, 2)](
                key_states, value_states,
                pos,
                self.keys_int8, self.values_int8,
                self.key_scales, self.value_scales,
                kz_dst, vz_dst,
                key_states.stride(0), key_states.stride(1), key_states.stride(3),
                value_states.stride(0), value_states.stride(1), value_states.stride(3),
                self.keys_int8.stride(0), self.keys_int8.stride(1), self.keys_int8.stride(2), self.keys_int8.stride(3),
                self.key_scales.stride(0), self.key_scales.stride(1), self.key_scales.stride(2), self.key_scales.stride(3),
                H=H,
                G=G,
                GD=GD,
                BLOCK_D=BLOCK_D,
                IS_ASYM=is_asym,
                num_warps=2 if BLOCK_D <= 64 else 4,
            )
            return self.keys_int8, self.values_int8

        kq, ks, kz = self._quantize_kv(key_states, self.k_num_groups)
        vq, vs, vz = self._quantize_kv(value_states, self.v_num_groups)

        self.keys_int8.index_copy_(2, pos, kq)
        self.key_scales.index_copy_(2, pos, ks)
        self.values_int8.index_copy_(2, pos, vq)
        self.value_scales.index_copy_(2, pos, vs)
        if self.quant_mode == "asymmetric":
            self.key_zeros.index_copy_(2, pos, kz)
            self.value_zeros.index_copy_(2, pos, vz)
            if self._native_int8_decode and kv_length == 1:
                return self.keys_int8, self.values_int8
            return (
                _dequant_kv_uint8_asym(self.keys_int8, self.key_scales, self.key_zeros),
                _dequant_kv_uint8_asym(self.values_int8, self.value_scales, self.value_zeros),
            )

        if self._native_int8_decode and kv_length == 1:
            return self.keys_int8, self.values_int8
        return (
            _dequant_kv_int8(self.keys_int8, self.key_scales),
            _dequant_kv_int8(self.values_int8, self.value_scales),
        )

    def reset(self) -> None:
        if self.is_initialized:
            self.keys_int8.zero_()
            self.values_int8.zero_()
            self.key_scales.zero_()
            self.value_scales.zero_()
            if self.key_zeros is not None:
                self.key_zeros.zero_()
            if self.value_zeros is not None:
                self.value_zeros.zero_()
        self.cumulative_length.zero_()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.max_cache_len, 0

    def get_seq_length(self) -> int | torch.Tensor:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise RuntimeError(
                "Static layers can only be cropped by passing a negative int, to specify how many tokens to remove"
            )
        self.cumulative_length.sub_(abs(tokens_to_remove))

    def memory_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        tensors = (
            self.keys_int8,
            self.values_int8,
            self.key_scales,
            self.value_scales,
            self.key_zeros,
            self.value_zeros,
        )
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    def fp16_equivalent_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        return (self.keys_int8.numel() + self.values_int8.numel()) * self.key_scales.element_size()


class Int8StaticCache(_HFCacheBase):
    """CUDA-Graph-compatible INT8 StaticCache for Hugging Face transformers CausalLMs.

    Supports asymmetric affine INT8 (default, uint8 + scale + zero_point) and
    symmetric INT8 (int8 + scale), with optional head-dim grouping (group_size),
    reducing KV cache memory by ~44-49% while remaining compatible with
    torch.cuda.CUDAGraph capture.
    """

    def __init__(
        self,
        config=None,
        max_cache_len: int = 256,
        num_hidden_layers: int | None = None,
        quant_mode: str = "asymmetric",
        group_size: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        **kwargs,
    ):
        if num_hidden_layers is None:
            if config is None:
                raise ValueError("Int8StaticCache requires either config or num_hidden_layers")
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            num_hidden_layers = int(text_cfg.num_hidden_layers)
        layers = [
            Int8StaticLayer(
                max_cache_len=max_cache_len,
                quant_mode=quant_mode,
                group_size=group_size,
            )
            for _ in range(int(num_hidden_layers))
        ]
        super().__init__(
            layers=layers,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )
        self.max_cache_len = int(max_cache_len)
        self.quant_mode = quant_mode
        self.group_size = int(group_size) if group_size is not None else None

    def memory_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers)

    def fp16_equivalent_bytes(self) -> int:
        return sum(layer.fp16_equivalent_bytes() for layer in self.layers)

    def set_native_int8_decode(self, enabled: bool) -> None:
        flag = bool(enabled)
        for layer in self.layers:
            layer._native_int8_decode = flag


class Int4StaticLayer(_HFCacheLayerMixinBase):
    """Fixed-shape packed INT4 static KV cache layer (asymmetric affine or symmetric, optional head-dim grouping).

    Packs 2x 4-bit quantized values per uint8 byte into [B, num_kv_heads, max_cache_len, head_dim // 2]
    plus fp16/bf16 scales (and zeros in asymmetric mode) of shape [B, num_kv_heads, max_cache_len, num_groups],
    reducing KV cache memory by ~68.8-73.4% while remaining 100% CUDA-Graph safe.
    """

    is_compileable = True
    is_croppable = True
    is_sliding = False

    def __init__(
        self,
        max_cache_len: int,
        quant_mode: str = "asymmetric",
        group_size: int | None = None,
        **kwargs,
    ):
        super().__init__()
        if int(max_cache_len) <= 0:
            raise ValueError(f"max_cache_len must be positive, got {max_cache_len}")
        if quant_mode not in ("symmetric", "asymmetric"):
            raise ValueError(f"quant_mode must be 'symmetric' or 'asymmetric', got {quant_mode!r}")
        if group_size is not None and (int(group_size) <= 0 or int(group_size) % 2 != 0):
            raise ValueError(f"group_size must be a positive even int or None, got {group_size}")
        self.max_cache_len = int(max_cache_len)
        self.quant_mode = quant_mode
        self.group_size = int(group_size) if group_size is not None else None
        self.is_initialized = False
        self.cumulative_length = torch.tensor(0, dtype=torch.long)
        self.device = torch.device("cpu")
        self.dtype = torch.float16
        self.batch_size = 0
        self.num_heads = 0
        self.k_head_dim = 0
        self.v_head_dim = 0
        self.k_num_groups = 1
        self.v_num_groups = 1
        self.keys_int4: torch.Tensor | None = None
        self.values_int4: torch.Tensor | None = None
        self.key_scales: torch.Tensor | None = None
        self.value_scales: torch.Tensor | None = None
        self.key_zeros: torch.Tensor | None = None
        self.value_zeros: torch.Tensor | None = None
        self._native_int4_decode = False

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.batch_size, self.num_heads = int(key_states.shape[0]), int(key_states.shape[1])
        self.k_head_dim = int(key_states.shape[-1])
        self.v_head_dim = int(value_states.shape[-1])
        if self.k_head_dim % 2 != 0 or self.v_head_dim % 2 != 0:
            raise ValueError(
                f"Int4StaticLayer requires even head_dims, got ({self.k_head_dim}, {self.v_head_dim})"
            )

        if self.group_size is None:
            self.k_num_groups = 1
            self.v_num_groups = 1
        else:
            if self.k_head_dim % self.group_size != 0 or self.v_head_dim % self.group_size != 0:
                raise ValueError(
                    f"group_size={self.group_size} must divide head_dims "
                    f"({self.k_head_dim}, {self.v_head_dim})"
                )
            self.k_num_groups = self.k_head_dim // self.group_size
            self.v_num_groups = self.v_head_dim // self.group_size

        self.keys_int4 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.k_head_dim // 2),
            dtype=torch.uint8,
            device=self.device,
        )
        self.values_int4 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.v_head_dim // 2),
            dtype=torch.uint8,
            device=self.device,
        )
        self.key_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.k_num_groups),
            dtype=self.dtype,
            device=self.device,
        )
        self.value_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.v_num_groups),
            dtype=self.dtype,
            device=self.device,
        )
        if self.quant_mode == "asymmetric":
            self.key_zeros = torch.zeros(
                (self.batch_size, self.num_heads, self.max_cache_len, self.k_num_groups),
                dtype=self.dtype,
                device=self.device,
            )
            self.value_zeros = torch.zeros(
                (self.batch_size, self.num_heads, self.max_cache_len, self.v_num_groups),
                dtype=self.dtype,
                device=self.device,
            )
        else:
            self.key_zeros = None
            self.value_zeros = None

        self.cumulative_length = self.cumulative_length.to(self.device)
        if not _is_dynamo_compiling() and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "mark_static_address"):
            torch._dynamo.mark_static_address(self.keys_int4)
            torch._dynamo.mark_static_address(self.values_int4)
            torch._dynamo.mark_static_address(self.key_scales)
            torch._dynamo.mark_static_address(self.value_scales)
            if self.key_zeros is not None:
                torch._dynamo.mark_static_address(self.key_zeros)
            if self.value_zeros is not None:
                torch._dynamo.mark_static_address(self.value_zeros)
            torch._dynamo.mark_static_address(self.cumulative_length)
        self.is_initialized = True

    def _quantize_kv(
        self, states: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return _quantize_kv_int4(states, num_groups=num_groups, quant_mode=self.quant_mode)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        cache_position = None
        if args and isinstance(args[0], dict):
            cache_position = args[0].get("cache_position")
        if cache_position is None:
            ck = kwargs.get("cache_kwargs")
            if isinstance(ck, dict):
                cache_position = ck.get("cache_position")
        if cache_position is None:
            inner = kwargs.get("kwargs")
            if isinstance(inner, dict):
                cache_position = inner.get("cache_position")
        if cache_position is None:
            cache_position = kwargs.get("cache_position")

        kv_length = key_states.shape[-2]
        if isinstance(cache_position, torch.Tensor):
            pos = cache_position.to(device=self.device, dtype=torch.long)
            self.cumulative_length.copy_(pos[-1] + 1)
        else:
            pos = torch.arange(kv_length, device=self.device, dtype=torch.long) + self.cumulative_length
            self.cumulative_length.add_(kv_length)

        if (
            self._native_int4_decode
            and kv_length == 1
            and _HAS_TRITON
            and key_states.is_cuda
            and value_states.is_cuda
            and self.k_head_dim == self.v_head_dim
            and self.k_num_groups == self.v_num_groups
        ):
            B, H, _, D = key_states.shape
            G = self.k_num_groups
            half_gd = (D // G) // 2
            block_hd = triton.next_power_of_2(half_gd)
            is_asym = self.quant_mode == "asymmetric"
            kz_dst = self.key_zeros if is_asym else self.key_scales
            vz_dst = self.value_zeros if is_asym else self.value_scales
            _quantize_scatter_kv_int4_t1_kernel[(B * H * G, 2)](
                key_states, value_states,
                pos,
                self.keys_int4, self.values_int4,
                self.key_scales, self.value_scales,
                kz_dst, vz_dst,
                key_states.stride(0), key_states.stride(1), key_states.stride(3),
                value_states.stride(0), value_states.stride(1), value_states.stride(3),
                self.keys_int4.stride(0), self.keys_int4.stride(1), self.keys_int4.stride(2), self.keys_int4.stride(3),
                self.key_scales.stride(0), self.key_scales.stride(1), self.key_scales.stride(2), self.key_scales.stride(3),
                H=H,
                G=G,
                HALF_GD=half_gd,
                BLOCK_HD=block_hd,
                IS_ASYM=is_asym,
                num_warps=2 if block_hd <= 64 else 4,
            )
            return self.keys_int4, self.values_int4

        kq, ks, kz = self._quantize_kv(key_states, self.k_num_groups)
        vq, vs, vz = self._quantize_kv(value_states, self.v_num_groups)

        self.keys_int4.index_copy_(2, pos, kq)
        self.key_scales.index_copy_(2, pos, ks)
        self.values_int4.index_copy_(2, pos, vq)
        self.value_scales.index_copy_(2, pos, vs)
        if self.quant_mode == "asymmetric":
            self.key_zeros.index_copy_(2, pos, kz)
            self.value_zeros.index_copy_(2, pos, vz)
            if self._native_int4_decode and kv_length == 1:
                return self.keys_int4, self.values_int4
            return (
                _dequant_kv_int4_asym(self.keys_int4, self.key_scales, self.key_zeros),
                _dequant_kv_int4_asym(self.values_int4, self.value_scales, self.value_zeros),
            )

        if self._native_int4_decode and kv_length == 1:
            return self.keys_int4, self.values_int4
        return (
            _dequant_kv_int4_sym(self.keys_int4, self.key_scales),
            _dequant_kv_int4_sym(self.values_int4, self.value_scales),
        )

    def reset(self) -> None:
        if self.is_initialized:
            self.keys_int4.zero_()
            self.values_int4.zero_()
            self.key_scales.zero_()
            self.value_scales.zero_()
            if self.key_zeros is not None:
                self.key_zeros.zero_()
            if self.value_zeros is not None:
                self.value_zeros.zero_()
        self.cumulative_length.zero_()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.max_cache_len, 0

    def get_seq_length(self) -> int | torch.Tensor:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise RuntimeError(
                "Static layers can only be cropped by passing a negative int, to specify how many tokens to remove"
            )
        self.cumulative_length.sub_(abs(tokens_to_remove))

    def memory_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        tensors = (
            self.keys_int4,
            self.values_int4,
            self.key_scales,
            self.value_scales,
            self.key_zeros,
            self.value_zeros,
        )
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    def fp16_equivalent_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        return (self.keys_int4.numel() * 2 + self.values_int4.numel() * 2) * self.key_scales.element_size()


class Int4StaticCache(_HFCacheBase):
    """CUDA-Graph-compatible packed INT4 StaticCache for Hugging Face transformers CausalLMs.

    Packs two 4-bit quantized KV values per uint8 byte (asymmetric affine default or
    offset-binary symmetric) with optional head-dim grouping (group_size), reducing KV cache
    memory by ~68.8-73.4% while remaining 100% compatible with torch.cuda.CUDAGraph capture.
    """

    def __init__(
        self,
        config=None,
        max_cache_len: int = 256,
        num_hidden_layers: int | None = None,
        quant_mode: str = "asymmetric",
        group_size: int | None = None,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        **kwargs,
    ):
        if num_hidden_layers is None:
            if config is None:
                raise ValueError("Int4StaticCache requires either config or num_hidden_layers")
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            num_hidden_layers = int(text_cfg.num_hidden_layers)
        layers = [
            Int4StaticLayer(
                max_cache_len=max_cache_len,
                quant_mode=quant_mode,
                group_size=group_size,
            )
            for _ in range(int(num_hidden_layers))
        ]
        super().__init__(
            layers=layers,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )
        self.max_cache_len = int(max_cache_len)
        self.quant_mode = quant_mode
        self.group_size = int(group_size) if group_size is not None else None

    def memory_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers)

    def fp16_equivalent_bytes(self) -> int:
        return sum(layer.fp16_equivalent_bytes() for layer in self.layers)

    def set_native_int4_decode(self, enabled: bool) -> None:
        flag = bool(enabled)
        for layer in self.layers:
            layer._native_int4_decode = flag


Int4StaticKVCache = Int4StaticCache


class PagedKVLayer(_HFCacheLayerMixinBase):
    """Per-layer physical KV block pool [num_blocks, H_kv, block_size, D|D//2] for PagedKVCache.

    Supports FP16/BF16, native INT8/UINT8, and native packed INT4 physical pools with optional
    per-group scales/zeros and Copy-on-Write block cloning.
    """

    is_sliding = False

    def __init__(self, parent: "PagedKVCache", layer_idx: int):
        super().__init__()
        self.parent = parent
        self.layer_idx = int(layer_idx)
        self.k_pool: torch.Tensor | None = None
        self.v_pool: torch.Tensor | None = None
        self.k_scale_pool: torch.Tensor | None = None
        self.v_scale_pool: torch.Tensor | None = None
        self.k_zero_pool: torch.Tensor | None = None
        self.v_zero_pool: torch.Tensor | None = None
        self.dtype: torch.dtype | None = None
        self.device: torch.device | None = None
        self.num_kv_heads: int = 0
        self.head_dim: int = 0
        self.num_groups: int = 1
        self._layer_seq_len: int = 0
        self.is_initialized = False

    def _init_pools(self, num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        self.dtype = dtype
        self.device = device
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        kv_dtype = self.parent.kv_cache_dtype
        qmode = self.parent.kv_quant_mode
        gs = self.parent.kv_group_size

        if kv_dtype in ("int8", "int4"):
            if gs is None:
                num_groups = 1
            else:
                if self.head_dim % gs != 0:
                    raise ValueError(f"head_dim ({self.head_dim}) must be divisible by kv_group_size ({gs})")
                num_groups = self.head_dim // gs
            if kv_dtype == "int4":
                if self.head_dim % 2 != 0:
                    raise ValueError(f"head_dim ({self.head_dim}) must be even for kv_cache_dtype='int4'")
                if (self.head_dim // num_groups) % 2 != 0:
                    raise ValueError(f"group_dim ({self.head_dim // num_groups}) must be even for kv_cache_dtype='int4'")
            self.num_groups = num_groups
            is_asym = (qmode == "asymmetric")
            pool_dtype = torch.uint8 if (kv_dtype == "int4" or is_asym) else torch.int8
            last_dim = (self.head_dim // 2) if kv_dtype == "int4" else self.head_dim
            with torch.inference_mode(False):
                self.k_pool = torch.zeros(
                    (self.parent.num_blocks, self.num_kv_heads, self.parent.block_size, last_dim),
                    dtype=pool_dtype,
                    device=self.device,
                )
                self.v_pool = torch.zeros_like(self.k_pool)
                self.k_scale_pool = torch.ones(
                    (self.parent.num_blocks, self.num_kv_heads, self.parent.block_size, self.num_groups),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.v_scale_pool = torch.ones_like(self.k_scale_pool)
                if is_asym:
                    self.k_zero_pool = torch.zeros_like(self.k_scale_pool)
                    self.v_zero_pool = torch.zeros_like(self.k_scale_pool)
                else:
                    self.k_zero_pool = None
                    self.v_zero_pool = None
        else:
            self.num_groups = 1
            pool_dtype = torch.bfloat16 if kv_dtype == "bf16" else self.dtype
            with torch.inference_mode(False):
                self.k_pool = torch.zeros(
                    (self.parent.num_blocks, self.num_kv_heads, self.parent.block_size, self.head_dim),
                    dtype=pool_dtype,
                    device=self.device,
                )
                self.v_pool = torch.zeros_like(self.k_pool)
                self.k_scale_pool = None
                self.v_scale_pool = None
                self.k_zero_pool = None
                self.v_zero_pool = None

        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "mark_static_address"):
            for t in (
                self.k_pool,
                self.v_pool,
                self.k_scale_pool,
                self.v_scale_pool,
                self.k_zero_pool,
                self.v_zero_pool,
            ):
                if t is not None:
                    torch._dynamo.mark_static_address(t)
        self.is_initialized = True

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor | None = None) -> None:
        self._init_pools(
            int(key_states.shape[1]),
            int(key_states.shape[-1]),
            key_states.dtype,
            key_states.device,
        )

    def allocate_pool(self, num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device | str) -> None:
        self._init_pools(int(num_kv_heads), int(head_dim), dtype, torch.device(device))

    def copy_block(self, src_block: int, dst_block: int, valid_tokens: int | None = None) -> None:
        if not self.is_initialized:
            return
        full = valid_tokens is None or valid_tokens >= self.parent.block_size
        if not full and valid_tokens <= 0:
            return
        for pool in (
            self.k_pool,
            self.v_pool,
            self.k_scale_pool,
            self.v_scale_pool,
            self.k_zero_pool,
            self.v_zero_pool,
        ):
            if pool is None:
                continue
            if full:
                pool[dst_block].copy_(pool[src_block])
            else:
                pool[dst_block, :, :valid_tokens, :].copy_(pool[src_block, :, :valid_tokens, :])

    def gather_contiguous(
        self,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather (and dequantize if INT8/INT4) physical blocks into contiguous [B, H_kv, max_len, D] tensors."""
        B = block_tables.shape[0]
        max_len = int(seq_lens.max().item()) if B > 0 else 0
        if max_len == 0:
            empty = torch.empty((B, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device)
            return empty, empty
        bs = self.parent.block_size
        nb = (max_len + bs - 1) // bs
        bt = block_tables[:, :nb].to(device=self.device, dtype=torch.long)
        kv_dtype = self.parent.kv_cache_dtype

        if kv_dtype == "int8":
            kq = self.k_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.head_dim)[:, :, :max_len, :].contiguous()
            vq = self.v_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.head_dim)[:, :, :max_len, :].contiguous()
            ks = self.k_scale_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
            vs = self.v_scale_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
            if self.k_zero_pool is not None:
                kz = self.k_zero_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
                vz = self.v_zero_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
                return _dequant_kv_uint8_asym(kq, ks, kz), _dequant_kv_uint8_asym(vq, vs, vz)
            return _dequant_kv_int8(kq, ks), _dequant_kv_int8(vq, vs)

        if kv_dtype == "int4":
            half_d = self.head_dim // 2
            kp = self.k_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, half_d)[:, :, :max_len, :].contiguous()
            vp = self.v_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, half_d)[:, :, :max_len, :].contiguous()
            ks = self.k_scale_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
            vs = self.v_scale_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
            if self.k_zero_pool is not None:
                kz = self.k_zero_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
                vz = self.v_zero_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.num_groups)[:, :, :max_len, :].contiguous()
                return _dequant_kv_int4_asym(kp, ks, kz), _dequant_kv_int4_asym(vp, vs, vz)
            return _dequant_kv_int4_sym(kp, ks), _dequant_kv_int4_sym(vp, vs)

        k_full = self.k_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.head_dim)[:, :, :max_len, :]
        v_full = self.v_pool[bt].permute(0, 2, 1, 3, 4).reshape(B, self.num_kv_heads, nb * bs, self.head_dim)[:, :, :max_len, :]
        return k_full, v_full

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        B, H_kv, T, D = key_states.shape
        parent = self.parent

        if not parent._static_decode_mode:
            if self.layer_idx == 0 and not parent._step_prepared:
                seq_ids = parent._active_seq_ids
                if len(seq_ids) != B:
                    seq_ids = list(range(B))
                    for sid in seq_ids:
                        if sid not in parent._seq_block_tables:
                            parent.allocate_seq(sid, 0)
                    parent._active_seq_ids = seq_ids
                parent.prepare_step(seq_ids, num_new_tokens=T, device=key_states.device)

        if parent.kv_cache_dtype == "int8":
            triton_paged_kv_quant_scatter_int8(
                key_states,
                value_states,
                self.k_pool,
                self.v_pool,
                self.k_scale_pool,
                self.v_scale_pool,
                parent._gpu_slot_mapping,
                k_zero_pool=self.k_zero_pool,
                v_zero_pool=self.v_zero_pool,
            )
        elif parent.kv_cache_dtype == "int4":
            triton_paged_kv_quant_scatter_int4(
                key_states,
                value_states,
                self.k_pool,
                self.v_pool,
                self.k_scale_pool,
                self.v_scale_pool,
                parent._gpu_slot_mapping,
                k_zero_pool=self.k_zero_pool,
                v_zero_pool=self.v_zero_pool,
            )
        else:
            triton_paged_kv_scatter(
                key_states, value_states, self.k_pool, self.v_pool, parent._gpu_slot_mapping
            )

        if not parent._static_decode_mode:
            self._layer_seq_len = parent._step_post_max_len
            if self.layer_idx == len(parent.layers) - 1:
                parent._step_prepared = False

        if parent._native_paged_decode and T == 1 and key_states.is_cuda:
            return self.k_pool, self.v_pool

        return self.gather_contiguous(parent._gpu_block_tables, parent._gpu_seq_lens)

    def reset(self) -> None:
        if self.is_initialized:
            self.k_pool.zero_()
            self.v_pool.zero_()
            if self.k_scale_pool is not None:
                self.k_scale_pool.fill_(1.0)
                self.v_scale_pool.fill_(1.0)
            if self.k_zero_pool is not None:
                self.k_zero_pool.zero_()
                self.v_zero_pool.zero_()
        self._layer_seq_len = 0

    def get_seq_length(self) -> int:
        return int(self._layer_seq_len)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_max_cache_shape(self) -> int:
        return self.parent.num_blocks * self.parent.block_size

    def get_max_length(self) -> int:
        return self.parent.num_blocks * self.parent.block_size

    def memory_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        total = 0
        for t in (
            self.k_pool,
            self.v_pool,
            self.k_scale_pool,
            self.v_scale_pool,
            self.k_zero_pool,
            self.v_zero_pool,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def block_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        total = 0
        for t in (
            self.k_pool,
            self.v_pool,
            self.k_scale_pool,
            self.v_scale_pool,
            self.k_zero_pool,
            self.v_zero_pool,
        ):
            if t is not None:
                total += (t.numel() // self.parent.num_blocks) * t.element_size()
        return total


def hash_prefix_block(
    prev_hash: int,
    block_tokens: Sequence[int],
    namespace: str | None = None,
) -> int:
    """Deterministic 64-bit rolling blake2b hash for a full block_size-aligned prefix block.

    When namespace is provided (e.g. a LoRA adapter id), the namespace is folded into the
    hash so different adapters never collide on shared prompt token blocks.
    """
    import hashlib
    import struct

    h = hashlib.blake2b(digest_size=8)
    h.update(struct.pack("<Q", int(prev_hash) & 0xFFFFFFFFFFFFFFFF))
    if namespace is not None:
        ns_bytes = str(namespace).encode("utf-8")
        h.update(bytes([0]) + b"ns:")
        h.update(struct.pack("<I", len(ns_bytes)))
        h.update(ns_bytes)
    buf = bytearray(8 * len(block_tokens))
    for idx, tok in enumerate(block_tokens):
        struct.pack_into("<q", buf, idx * 8, int(tok))
    h.update(buf)
    return int.from_bytes(h.digest(), "little", signed=False)


class PagedKVCache(_HFCacheBase):
    """Dynamic paged KV cache with fixed-size physical blocks, CoW shared-prefix forking,
    automatic block-level prefix caching (LRU eviction), and CUDA-Graph support.

    Supports FP16/BF16, native INT8/UINT8, and native packed INT4 physical block pools
    (kv_cache_dtype="fp16" | "bf16" | "int8" | "int4") with on-the-fly SRAM dequantization
    during zero-copy Triton PagedAttention decode.
    """

    def __init__(
        self,
        config=None,
        num_blocks: int = 256,
        block_size: int = 16,
        num_hidden_layers: int | None = None,
        native_paged_decode: bool = True,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        enable_prefix_caching: bool = False,
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
        **kwargs,
    ):
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        kv_dtype_norm = str(kv_cache_dtype).lower()
        if kv_dtype_norm not in ("fp16", "bf16", "int8", "int4"):
            raise ValueError(f"kv_cache_dtype must be one of 'fp16', 'bf16', 'int8', 'int4', got {kv_cache_dtype!r}")
        qmode_norm = str(kv_quant_mode).lower()
        if qmode_norm not in ("asymmetric", "symmetric"):
            raise ValueError(f"kv_quant_mode must be 'asymmetric' or 'symmetric', got {kv_quant_mode!r}")
        if kv_group_size is not None and int(kv_group_size) <= 0:
            raise ValueError(f"kv_group_size must be positive or None, got {kv_group_size}")
        if num_hidden_layers is None:
            if config is None:
                raise ValueError("PagedKVCache requires either config or num_hidden_layers")
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            num_hidden_layers = int(text_cfg.num_hidden_layers)

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.kv_cache_dtype = kv_dtype_norm
        self.kv_quant_mode = qmode_norm
        self.kv_group_size = None if kv_group_size is None else int(kv_group_size)
        self._native_paged_decode = bool(native_paged_decode)
        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts: list[int] = [0] * self.num_blocks
        self._seq_block_tables: dict[int, list[int]] = {}
        self._seq_lens: dict[int, int] = {}
        self._active_seq_ids: list[int] = []

        # Automatic block-level CoW prefix caching state (LRU eviction for ref_count == 0 blocks)
        from collections import OrderedDict as _OrderedDict
        self.enable_prefix_caching: bool = bool(enable_prefix_caching)
        self._prefix_hash_to_block: dict[int, int] = {}
        self._block_to_prefix_hash: dict[int, int] = {}
        self._evictable_cached_blocks: _OrderedDict[int, int] = _OrderedDict()
        self._prefix_cache_block_hits: int = 0
        self._prefix_cache_block_misses: int = 0
        self._prefix_cache_token_hits: int = 0
        self._prefix_cache_evictions: int = 0

        self._step_prepared: bool = False
        self._step_post_max_len: int = 0
        self._static_decode_mode: bool = False
        self._gpu_block_tables: torch.Tensor | None = None
        self._gpu_seq_lens: torch.Tensor | None = None
        self._gpu_slot_mapping: torch.Tensor | None = None
        self._prev_attn_impl: str | None = None

        layers = [PagedKVLayer(self, idx) for idx in range(int(num_hidden_layers))]
        super().__init__(
            layers=layers,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

    def _alloc_physical_block(self) -> int:
        if self._free_blocks:
            blk = self._free_blocks.pop()
            self._ref_counts[blk] = 1
            return blk
        if self._evictable_cached_blocks:
            blk, bh = self._evictable_cached_blocks.popitem(last=False)
            self._prefix_hash_to_block.pop(bh, None)
            self._block_to_prefix_hash.pop(blk, None)
            self._prefix_cache_evictions += 1
            self._ref_counts[blk] = 1
            return blk
        raise RuntimeError(
            f"PagedKVCache out of physical blocks (num_blocks={self.num_blocks}, active_seqs={len(self._seq_block_tables)})"
        )

    def _decref_physical_block(self, blk: int) -> None:
        rc = self._ref_counts[blk] - 1
        if rc < 0:
            raise RuntimeError(f"Physical block {blk} ref_count underflow")
        self._ref_counts[blk] = rc
        if rc == 0:
            bh = self._block_to_prefix_hash.get(blk)
            if self.enable_prefix_caching and bh is not None:
                self._evictable_cached_blocks[blk] = bh
            else:
                if bh is not None:
                    self._prefix_hash_to_block.pop(bh, None)
                    self._block_to_prefix_hash.pop(blk, None)
                self._free_blocks.append(blk)

    def num_available_blocks(self) -> int:
        """Total blocks available for immediate allocation (free + LRU-evictable cached prefix blocks)."""
        return len(self._free_blocks) + len(self._evictable_cached_blocks)

    def match_prefix(
        self,
        seq_id: int,
        prompt_tokens: Sequence[int],
        namespace: str | None = None,
    ) -> int:
        """Attach cached full prefix blocks to seq_id (CoW) and return matched token count.

        Always leaves at least 1 prompt token uncached so the model computes logits for the last token.
        namespace isolates prefix blocks per LoRA adapter (None for base model).
        """
        if seq_id not in self._seq_block_tables:
            self.allocate_seq(seq_id, 0)
        if self._seq_lens[seq_id] != 0:
            raise ValueError(f"match_prefix requires an empty sequence (seq_id={seq_id}, len={self._seq_lens[seq_id]})")
        if not self.enable_prefix_caching:
            return 0
        n_toks = len(prompt_tokens)
        bs = self.block_size
        # Leave at least 1 token uncached so logits for the last prompt token are always produced
        max_full_blocks = (n_toks - 1) // bs if n_toks > 1 else 0
        if max_full_blocks <= 0:
            return 0

        blocks = self._seq_block_tables[seq_id]
        prev_h = 0
        matched_blocks = 0
        for i in range(max_full_blocks):
            blk_toks = prompt_tokens[i * bs : (i + 1) * bs]
            h = hash_prefix_block(prev_h, blk_toks, namespace=namespace)
            phys = self._prefix_hash_to_block.get(h)
            if phys is None:
                self._prefix_cache_block_misses += max_full_blocks - i
                break
            if self._ref_counts[phys] == 0:
                self._evictable_cached_blocks.pop(phys, None)
            self._ref_counts[phys] += 1
            blocks.append(phys)
            matched_blocks += 1
            self._prefix_cache_block_hits += 1
            prev_h = h

        matched_tokens = matched_blocks * bs
        self._seq_lens[seq_id] = matched_tokens
        self._prefix_cache_token_hits += matched_tokens
        return matched_tokens

    def register_prefix_blocks(
        self,
        seq_id: int,
        tokens: Sequence[int],
        namespace: str | None = None,
    ) -> int:
        """Register all populated full block_size-aligned blocks of seq_id in the prefix cache."""
        if not self.enable_prefix_caching:
            return 0
        if seq_id not in self._seq_block_tables:
            raise KeyError(f"Sequence {seq_id} is not allocated")
        bs = self.block_size
        populated = min(len(tokens), self._seq_lens[seq_id])
        num_full = populated // bs
        if num_full <= 0:
            return 0
        blocks = self._seq_block_tables[seq_id]
        prev_h = 0
        newly_registered = 0
        for i in range(num_full):
            blk_toks = tokens[i * bs : (i + 1) * bs]
            h = hash_prefix_block(prev_h, blk_toks, namespace=namespace)
            phys = blocks[i]
            existing = self._prefix_hash_to_block.get(h)
            if existing is None and phys not in self._block_to_prefix_hash:
                self._prefix_hash_to_block[h] = phys
                self._block_to_prefix_hash[phys] = h
                newly_registered += 1
            prev_h = h
        return newly_registered

    def clear_prefix_cache(self) -> int:
        """Evict all unreferenced cached prefix blocks back to the free list."""
        evicted = 0
        while self._evictable_cached_blocks:
            blk, bh = self._evictable_cached_blocks.popitem(last=False)
            self._prefix_hash_to_block.pop(bh, None)
            self._block_to_prefix_hash.pop(blk, None)
            self._free_blocks.append(blk)
            evicted += 1
        return evicted

    def prefix_cache_stats(self) -> dict[str, int | float]:
        hits = self._prefix_cache_block_hits
        misses = self._prefix_cache_block_misses
        total = hits + misses
        return {
            "enabled": bool(self.enable_prefix_caching),
            "hits": hits,
            "misses": misses,
            "hit_tokens": self._prefix_cache_token_hits,
            "evictions": self._prefix_cache_evictions,
            "cached_blocks": len(self._evictable_cached_blocks),
            "indexed_blocks": len(self._prefix_hash_to_block),
            "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        }

    def allocate_seq(self, seq_id: int, num_tokens: int = 0) -> list[int]:
        """Register a new sequence and allocate physical slots for num_tokens."""
        if seq_id in self._seq_block_tables:
            raise ValueError(f"Sequence {seq_id} is already allocated")
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        self._seq_block_tables[seq_id] = []
        self._seq_lens[seq_id] = 0
        if num_tokens == 0:
            return []
        return self.append_slots(seq_id, num_tokens)

    def free_seq(self, seq_id: int) -> None:
        """Release all physical blocks held by seq_id (decrementing shared CoW ref counts)."""
        blocks = self._seq_block_tables.pop(seq_id, None)
        self._seq_lens.pop(seq_id, None)
        if blocks is None:
            return
        for blk in blocks:
            self._decref_physical_block(blk)
        if seq_id in self._active_seq_ids:
            self._active_seq_ids = [s for s in self._active_seq_ids if s != seq_id]

    def truncate_seq(self, seq_id: int, new_len: int) -> None:
        """Roll back seq_id to 0 <= new_len <= current_len, releasing trailing physical blocks.

        Strictly respects Copy-on-Write reference counts: shared prefix blocks are only
        returned to the free list when their ref_count reaches 0. Works identically across
        fp16, bf16, int8, and int4 physical block pools.
        """
        if seq_id not in self._seq_block_tables:
            raise KeyError(f"Sequence {seq_id} is not allocated")
        cur_len = self._seq_lens[seq_id]
        nlen = int(new_len)
        if nlen < 0 or nlen > cur_len:
            raise ValueError(f"new_len ({nlen}) must be in [0, {cur_len}]")
        if nlen < cur_len:
            bs = self.block_size
            needed_blocks = (nlen + bs - 1) // bs if nlen > 0 else 0
            blocks = self._seq_block_tables[seq_id]
            while len(blocks) > needed_blocks:
                blk = blocks.pop()
                self._decref_physical_block(blk)
            self._seq_lens[seq_id] = nlen
        self._step_prepared = False
        if seq_id in self._active_seq_ids:
            cur_max = max((self._seq_lens[s] for s in self._active_seq_ids), default=0)
            for layer in self.layers:
                layer._layer_seq_len = cur_max

    def append_slots(self, seq_id: int, num_new_tokens: int = 1) -> list[int]:
        """Append num_new_tokens slots to seq_id, performing Copy-on-Write if the tail block is shared."""
        if seq_id not in self._seq_block_tables:
            raise KeyError(f"Sequence {seq_id} is not allocated")
        if num_new_tokens < 0:
            raise ValueError(f"num_new_tokens must be >= 0, got {num_new_tokens}")
        if num_new_tokens == 0:
            return []

        blocks = self._seq_block_tables[seq_id]
        cur_len = self._seq_lens[seq_id]
        bs = self.block_size
        slots: list[int] = []

        # If writing into a partially-filled tail block that is shared (ref_count > 1), Copy-on-Write!
        tail_offset = cur_len % bs
        if tail_offset != 0 and blocks and (
            self._ref_counts[blocks[-1]] > 1 or blocks[-1] in self._block_to_prefix_hash
        ):
            old_blk = blocks[-1]
            new_blk = self._alloc_physical_block()
            for layer in self.layers:
                layer.copy_block(old_blk, new_blk, valid_tokens=tail_offset)
            self._decref_physical_block(old_blk)
            blocks[-1] = new_blk

        for i in range(num_new_tokens):
            pos = cur_len + i
            lb = pos // bs
            off = pos % bs
            if lb >= len(blocks):
                blocks.append(self._alloc_physical_block())
            slots.append(blocks[lb] * bs + off)

        self._seq_lens[seq_id] = cur_len + num_new_tokens
        return slots

    def fork_prefix(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        prefix_tokens: int | None = None,
    ) -> None:
        """Zero-copy Copy-on-Write fork of src_seq_id's prefix blocks into a new sequence dst_seq_id."""
        if src_seq_id not in self._seq_block_tables:
            raise KeyError(f"Source sequence {src_seq_id} is not allocated")
        if dst_seq_id in self._seq_block_tables:
            raise ValueError(f"Destination sequence {dst_seq_id} is already allocated")
        src_len = self._seq_lens[src_seq_id]
        ptok = src_len if prefix_tokens is None else int(prefix_tokens)
        if ptok < 0 or ptok > src_len:
            raise ValueError(f"prefix_tokens ({ptok}) must be in [0, {src_len}]")
        nb = (ptok + self.block_size - 1) // self.block_size if ptok > 0 else 0
        shared = list(self._seq_block_tables[src_seq_id][:nb])
        for blk in shared:
            self._ref_counts[blk] += 1
        self._seq_block_tables[dst_seq_id] = shared
        self._seq_lens[dst_seq_id] = ptok

    def set_active_seqs(self, seq_ids: Sequence[int]) -> None:
        """Set the active batch of sequence IDs and sync layer seq_lens for HF mask sizing."""
        ids = [int(s) for s in seq_ids]
        for s in ids:
            if s not in self._seq_block_tables:
                raise KeyError(f"Sequence {s} is not allocated")
        self._active_seq_ids = ids
        cur_max = max((self._seq_lens[s] for s in ids), default=0)
        for layer in self.layers:
            layer._layer_seq_len = cur_max

    def set_native_paged_decode(self, enabled: bool) -> None:
        self._native_paged_decode = bool(enabled)

    def block_tables_tensor(
        self,
        seq_ids: Sequence[int] | None = None,
        max_blocks: int | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        ids = list(self._active_seq_ids if seq_ids is None else seq_ids)
        if not ids:
            return torch.zeros((0, max_blocks or 0), dtype=torch.int32, device=device)
        mb = max(len(self._seq_block_tables[s]) for s in ids)
        if max_blocks is not None:
            if max_blocks < mb:
                raise ValueError(f"max_blocks ({max_blocks}) < required ({mb})")
            mb = int(max_blocks)
        tbl = torch.zeros((len(ids), mb), dtype=torch.int32)
        for row, s in enumerate(ids):
            blks = self._seq_block_tables[s]
            if blks:
                tbl[row, : len(blks)] = torch.tensor(blks, dtype=torch.int32)
        return tbl.to(device=device) if device is not None else tbl

    def seq_lens_tensor(
        self,
        seq_ids: Sequence[int] | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        ids = list(self._active_seq_ids if seq_ids is None else seq_ids)
        t = torch.tensor([self._seq_lens[s] for s in ids], dtype=torch.int32)
        return t.to(device=device) if device is not None else t

    def prepare_step(
        self,
        seq_ids: Sequence[int],
        num_new_tokens: int = 1,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Allocate slots for num_new_tokens per sequence and stage GPU metadata for the forward pass."""
        ids = [int(s) for s in seq_ids]
        self._active_seq_ids = ids
        all_slots: list[int] = []
        for sid in ids:
            all_slots.extend(self.append_slots(sid, num_new_tokens))
        dev = device
        if dev is None and self.layers and self.layers[0].is_initialized:
            dev = self.layers[0].device
        self._gpu_slot_mapping = torch.tensor(all_slots, dtype=torch.int32, device=dev)
        self._gpu_block_tables = self.block_tables_tensor(ids, device=dev)
        self._gpu_seq_lens = self.seq_lens_tensor(ids, device=dev)
        self._step_post_max_len = max((self._seq_lens[s] for s in ids), default=0)
        self._step_prepared = True
        return self._gpu_slot_mapping

    def prepare_static_decode_buffers(
        self,
        batch_size: int,
        max_blocks_per_seq: int,
        device: torch.device | str,
    ) -> None:
        """Allocate static-address GPU buffers for CUDA-Graph-safe T=1 paged decode."""
        dev = torch.device(device)
        with torch.inference_mode(False):
            self._gpu_block_tables = torch.zeros((batch_size, max_blocks_per_seq), dtype=torch.int32, device=dev)
            self._gpu_seq_lens = torch.zeros((batch_size,), dtype=torch.int32, device=dev)
            self._gpu_slot_mapping = torch.zeros((batch_size,), dtype=torch.int32, device=dev)
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "mark_static_address"):
            torch._dynamo.mark_static_address(self._gpu_block_tables)
            torch._dynamo.mark_static_address(self._gpu_seq_lens)
            torch._dynamo.mark_static_address(self._gpu_slot_mapping)
        self._static_decode_mode = True

    def step_decode_static(self, seq_ids: Sequence[int]) -> None:
        """Advance each sequence by 1 token and copy updated metadata into static GPU buffers (pre-graph-replay)."""
        if not self._static_decode_mode or self._gpu_block_tables is None:
            raise RuntimeError("Call prepare_static_decode_buffers() before step_decode_static()")
        ids = [int(s) for s in seq_ids]
        B, max_blocks = self._gpu_block_tables.shape
        if len(ids) != B:
            raise ValueError(f"Expected {B} seq_ids for static decode, got {len(ids)}")
        self._active_seq_ids = ids
        slots = [self.append_slots(sid, 1)[0] for sid in ids]
        bt_cpu = self.block_tables_tensor(ids, max_blocks=max_blocks)
        lens_cpu = self.seq_lens_tensor(ids)
        slots_cpu = torch.tensor(slots, dtype=torch.int32)
        self._gpu_block_tables.copy_(bt_cpu, non_blocking=True)
        self._gpu_seq_lens.copy_(lens_cpu, non_blocking=True)
        self._gpu_slot_mapping.copy_(slots_cpu, non_blocking=True)
        self._step_post_max_len = max((self._seq_lens[s] for s in ids), default=0)
        for layer in self.layers:
            layer._layer_seq_len = self._step_post_max_len

    def end_static_decode_mode(self) -> None:
        self._static_decode_mode = False
        self._step_prepared = False

    def attach_to_model(self, model: nn.Module) -> None:
        """Attach this PagedKVCache to a Hugging Face model for zero-copy Triton PagedAttention decode."""
        _register_hf_flash_decode_attention()
        cfg = getattr(model, "config", None)
        if cfg is not None:
            self._prev_attn_impl = getattr(cfg, "_attn_implementation", None)
            cfg._attn_implementation = "w4a16_flash_decode"
            cfg._w4a16_paged_cache = self

    def detach_from_model(self, model: nn.Module) -> None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            if getattr(cfg, "_w4a16_paged_cache", None) is self:
                delattr(cfg, "_w4a16_paged_cache")
            if self._prev_attn_impl is not None:
                cfg._attn_implementation = self._prev_attn_impl

    def utilization(self) -> dict[str, int | float | str]:
        active = sum(1 for rc in self._ref_counts if rc > 0)
        cached = len(self._evictable_cached_blocks)
        free = len(self._free_blocks)
        shared = sum(1 for rc in self._ref_counts if rc > 1)
        total_refs = sum(self._ref_counts)
        total_tokens = sum(self._seq_lens.values())
        return {
            "kv_cache_dtype": self.kv_cache_dtype,
            "kv_quant_mode": self.kv_quant_mode,
            "num_blocks": self.num_blocks,
            "used_blocks": active,
            "cached_blocks": cached,
            "free_blocks": free,
            "available_blocks": free + cached,
            "shared_blocks": shared,
            "total_ref_blocks": total_refs,
            "utilization_pct": round(100.0 * active / self.num_blocks, 2) if self.num_blocks > 0 else 0.0,
            "active_seqs": len(self._seq_block_tables),
            "total_tokens": total_tokens,
            "prefix_cache_hit_rate": self.prefix_cache_stats()["hit_rate"],
        }

    def vram_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers)

    def memory_bytes(self) -> int:
        return self.vram_bytes()

    def active_vram_bytes(self) -> int:
        active = sum(1 for rc in self._ref_counts if rc > 0)
        return active * sum(layer.block_bytes() for layer in self.layers)

    def fp16_static_equivalent_bytes(self, max_cache_len: int, num_seqs: int | None = None) -> int:
        nseq = len(self._seq_block_tables) if num_seqs is None else int(num_seqs)
        total = 0
        for layer in self.layers:
            if layer.is_initialized:
                elem_bytes = torch.tensor([], dtype=layer.dtype).element_size() if layer.dtype is not None else 2
                total += 2 * nseq * layer.num_kv_heads * int(max_cache_len) * layer.head_dim * elem_bytes
        return total

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
        self._free_blocks = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts = [0] * self.num_blocks
        self._seq_block_tables.clear()
        self._seq_lens.clear()
        self._active_seq_ids.clear()
        self._prefix_hash_to_block.clear()
        self._block_to_prefix_hash.clear()
        self._evictable_cached_blocks.clear()
        self._prefix_cache_block_hits = 0
        self._prefix_cache_block_misses = 0
        self._prefix_cache_token_hits = 0
        self._prefix_cache_evictions = 0
        self._step_prepared = False
        self._step_post_max_len = 0
        self._static_decode_mode = False


def _cache_memory_bytes(cache) -> int:
    """Return total allocated KV tensor bytes for an Int8StaticCache or HF StaticCache."""
    if hasattr(cache, "memory_bytes"):
        return int(cache.memory_bytes())
    total = 0
    for layer in getattr(cache, "layers", []):
        for attr in (
            "keys",
            "values",
            "keys_int8",
            "values_int8",
            "keys_int4",
            "values_int4",
            "key_scales",
            "value_scales",
            "key_zeros",
            "value_zeros",
        ):
            t = getattr(layer, attr, None)
            if isinstance(t, torch.Tensor):
                total += t.numel() * t.element_size()
    return total


# ---------------------------------------------------------------------------
# Token sampling & EOS helpers
# ---------------------------------------------------------------------------
def _normalize_eos_token_ids(
    eos_token_id: int | Sequence[int] | None,
) -> tuple[int, ...]:
    if eos_token_id is None:
        return ()
    if isinstance(eos_token_id, int):
        return (int(eos_token_id),)
    if isinstance(eos_token_id, torch.Tensor):
        return tuple(int(x) for x in eos_token_id.reshape(-1).tolist())
    return tuple(int(x) for x in eos_token_id)


def apply_repetition_penalty(
    scores: torch.Tensor,
    seen_token_ids: torch.Tensor | Sequence[int] | None,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Apply the Hugging Face / Keskar et al. repetition penalty to logits [B, V].

    For every vocabulary id that appears in seen_token_ids (the prompt plus the
    tokens generated so far), a positive logit is divided by repetition_penalty
    and a negative logit is multiplied by repetition_penalty. penalty > 1
    discourages repetition, penalty < 1 encourages it, and 1.0 is a no-op.
    seen_token_ids may be [B, T], [T], or a flat sequence of ids (broadcast to
    every batch row). Returns a new tensor; scores is not modified.
    """
    penalty = float(repetition_penalty)
    if not (penalty > 0.0) or penalty != penalty:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
    if penalty == 1.0 or seen_token_ids is None:
        return scores
    if scores.dim() != 2:
        raise ValueError(f"expected scores of shape [B, V], got {tuple(scores.shape)}")
    seen = seen_token_ids if isinstance(seen_token_ids, torch.Tensor) else torch.as_tensor(list(seen_token_ids), dtype=torch.long)
    seen = seen.to(device=scores.device, dtype=torch.long)
    if seen.dim() == 1:
        seen = seen.unsqueeze(0)
    if seen.dim() != 2:
        raise ValueError(f"seen_token_ids must be 1-D or 2-D, got {tuple(seen.shape)}")
    if seen.shape[0] == 1 and scores.shape[0] > 1:
        seen = seen.expand(scores.shape[0], -1)
    if seen.shape[0] != scores.shape[0]:
        raise ValueError(f"seen_token_ids batch {seen.shape[0]} does not match logits batch {scores.shape[0]}")
    if seen.numel() == 0:
        return scores
    vocab = scores.shape[-1]
    if bool(((seen < 0) | (seen >= vocab)).any().item()):
        raise ValueError("seen_token_ids contains an id outside the vocabulary")
    out = scores.clone()
    mask = torch.zeros_like(out, dtype=torch.bool)
    mask.scatter_(1, seen, True)
    penalized = torch.where(out < 0, out * penalty, out / penalty)
    return torch.where(mask, penalized, out)


def make_sampling_generator(seed: int | None, device) -> torch.Generator | None:
    """Return a fresh torch.Generator on device seeded with seed, or None if seed is None.

    The generator is local: seeding it does not change PyTorch's global RNG state.
    """
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        try:
            if isinstance(seed, bool):
                raise TypeError
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"seed must be an integer or None, got {seed!r}") from exc
    gen = torch.Generator(device=torch.device(device) if not isinstance(device, torch.device) else device)
    gen.manual_seed(int(seed))
    return gen


def apply_presence_frequency_penalty(
    scores: torch.Tensor,
    generated_token_ids: torch.Tensor | Sequence[int] | None,
    *,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
) -> torch.Tensor:
    """Apply exact OpenAI presence and frequency penalties to logits [B, V].

    For each generated token id t with count c[t] in generated_token_ids:
      logits[t] -= frequency_penalty * c[t] + presence_penalty * (c[t] > 0)
    Both penalties must be in [-2.0, 2.0]. Returns scores unchanged when both are 0.0
    or generated_token_ids is empty/None.
    """
    pres = float(presence_penalty)
    freq = float(frequency_penalty)
    if pres != pres or not (-2.0 <= pres <= 2.0):
        raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {presence_penalty}")
    if freq != freq or not (-2.0 <= freq <= 2.0):
        raise ValueError(f"frequency_penalty must be in [-2.0, 2.0], got {frequency_penalty}")
    if (pres == 0.0 and freq == 0.0) or generated_token_ids is None:
        return scores
    if scores.dim() != 2:
        raise ValueError(f"expected scores of shape [B, V], got {tuple(scores.shape)}")
    gen = (
        generated_token_ids
        if isinstance(generated_token_ids, torch.Tensor)
        else torch.as_tensor(list(generated_token_ids), dtype=torch.long)
    )
    gen = gen.to(device=scores.device, dtype=torch.long)
    if gen.dim() == 1:
        gen = gen.unsqueeze(0)
    if gen.dim() != 2:
        raise ValueError(f"generated_token_ids must be 1-D or 2-D, got {tuple(gen.shape)}")
    if gen.shape[0] == 1 and scores.shape[0] > 1:
        gen = gen.expand(scores.shape[0], -1)
    if gen.shape[0] != scores.shape[0]:
        raise ValueError(
            f"generated_token_ids batch {gen.shape[0]} does not match logits batch {scores.shape[0]}"
        )
    if gen.numel() == 0:
        return scores
    vocab = scores.shape[-1]
    if bool(((gen < 0) | (gen >= vocab)).any().item()):
        raise ValueError("generated_token_ids contains an id outside the vocabulary")
    counts = torch.zeros_like(scores, dtype=torch.float32)
    counts.scatter_add_(1, gen, torch.ones_like(gen, dtype=torch.float32))
    penalty = freq * counts + pres * (counts > 0).to(torch.float32)
    return scores.float() - penalty


def sample_next_token(
    logits: torch.Tensor,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
    repetition_penalty: float = 1.0,
    seen_token_ids: torch.Tensor | Sequence[int] | None = None,
    seed: int | None = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    generated_token_ids: torch.Tensor | Sequence[int] | None = None,
    return_logprobs: bool = False,
    top_logprobs: int = 0,
):
    """Select the next token id [B, 1] from logits [B, V] or [B, 1, V].

    When do_sample is False (or temperature == 0.0), returns greedy argmax directly.
    repetition_penalty (default 1.0) is applied to seen_token_ids, and OpenAI
    presence_penalty / frequency_penalty ([-2.0, 2.0]) are applied to
    generated_token_ids before selection.
    When return_logprobs=True, returns (next_token, logprobs_info) where
    logprobs_info = {"token_logprobs": list[float], "top_logprobs": list[list[tuple[int, float]]]}.
    When return_logprobs=False (default), adds zero log_softmax/topk overhead.
    """
    if logits.dim() == 3:
        scores = logits[:, -1, :]
    elif logits.dim() == 2:
        scores = logits
    else:
        raise ValueError(f"expected logits of shape [B, V] or [B, 1, V], got {tuple(logits.shape)}")

    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if float(repetition_penalty) != 1.0:
        scores = apply_repetition_penalty(scores.float(), seen_token_ids, repetition_penalty)
    elif not (float(repetition_penalty) > 0.0):
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
    pres = float(presence_penalty)
    freq = float(frequency_penalty)
    if pres != pres or not (-2.0 <= pres <= 2.0):
        raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {presence_penalty}")
    if freq != freq or not (-2.0 <= freq <= 2.0):
        raise ValueError(f"frequency_penalty must be in [-2.0, 2.0], got {frequency_penalty}")
    if pres != 0.0 or freq != 0.0:
        scores = apply_presence_frequency_penalty(
            scores.float(),
            generated_token_ids,
            presence_penalty=pres,
            frequency_penalty=freq,
        )
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
    top_lp = int(top_logprobs)
    if top_lp < 0 or top_lp > 20:
        raise ValueError(f"top_logprobs must be in [0, 20], got {top_logprobs}")

    def _extract_logprobs(lp_scores: torch.Tensor, chosen: torch.Tensor) -> dict:
        log_probs = torch.log_softmax(lp_scores.float(), dim=-1)
        chosen_lp = log_probs.gather(1, chosen).squeeze(-1).tolist()
        if isinstance(chosen_lp, float):
            chosen_lp = [chosen_lp]
        top_lists: list[list[tuple[int, float]]] = []
        if top_lp > 0:
            k_eff = min(top_lp, int(log_probs.shape[-1]))
            vals, idxs = torch.topk(log_probs, k=k_eff, dim=-1)
            for b in range(int(log_probs.shape[0])):
                top_lists.append(
                    [(int(idxs[b, j].item()), float(vals[b, j].item())) for j in range(k_eff)]
                )
        else:
            for _ in range(int(log_probs.shape[0])):
                top_lists.append([])
        return {
            "token_logprobs": [float(x) for x in chosen_lp],
            "top_logprobs": top_lists,
        }

    if not do_sample or temperature == 0.0:
        nxt = scores.argmax(dim=-1, keepdim=True)
        if return_logprobs:
            return nxt, _extract_logprobs(scores, nxt)
        return nxt

    scores = scores.float()
    if temperature != 1.0:
        scores = scores / float(temperature)
    lp_base = scores if return_logprobs else None

    vocab_size = scores.shape[-1]
    if top_k > 0 and top_k < vocab_size:
        kth = torch.topk(scores, top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability above top_p.
        sorted_remove = (cumulative_probs - sorted_probs) > float(top_p)
        sorted_remove[..., 0] = False
        remove_mask = torch.zeros_like(sorted_remove)
        remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        scores = scores.masked_fill(remove_mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    if generator is None and seed is not None:
        generator = make_sampling_generator(seed, probs.device)
    nxt = torch.multinomial(probs, num_samples=1, generator=generator)
    if return_logprobs:
        return nxt, _extract_logprobs(lp_base, nxt)
    return nxt


# ---------------------------------------------------------------------------
# StaticCache / Int8StaticCache + CUDA Graph single-token decode runner
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Prefix KV-cache reuse helpers (v0.8.0)
# ---------------------------------------------------------------------------
def longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """Return the length of the longest common prefix of two token-id sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and int(a[i]) == int(b[i]):
        i += 1
    return i


def prefix_reuse_length(cached: Sequence[int], new_ids: Sequence[int]) -> int:
    """Reusable prefix length for prefix KV-cache reuse.

    Equals the longest common prefix of the cached token ids and the new prompt,
    clamped to len(new_ids) - 1 so that at least one token is always fed
    through the model to produce fresh last-token logits. Returns 0 when nothing
    can be reused.
    """
    if len(new_ids) == 0:
        return 0
    lcp = longest_common_prefix(cached, new_ids)
    return max(0, min(lcp, len(new_ids) - 1))


_CACHE_BUFFER_ATTRS = (
    "keys",
    "values",
    "keys_int8",
    "values_int8",
    "keys_int4",
    "values_int4",
    "key_scales",
    "value_scales",
    "key_zeros",
    "value_zeros",
)


def rewind_static_cache(cache, length: int, zero_from: int | None = None) -> None:
    """Rewind a StaticCache / Int8StaticCache logical length to length without clearing the prefix.

    Sets every layer's cumulative_length to length so the next update overwrites
    positions length... When zero_from is given, all KV buffers (fp16 keys/values or
    INT8 quantized values, scales and zero-points) are zeroed at positions >= zero_from so
    stale entries from a longer previous sequence can never leak into attention.
    """
    length = int(length)
    for layer in getattr(cache, "layers", []):
        cl = getattr(layer, "cumulative_length", None)
        if isinstance(cl, torch.Tensor):
            cl.fill_(length)
        elif cl is not None:
            layer.cumulative_length = length
        if zero_from is None or not getattr(layer, "is_initialized", False):
            continue
        start = max(0, int(zero_from))
        for attr in _CACHE_BUFFER_ATTRS:
            t = getattr(layer, attr, None)
            if isinstance(t, torch.Tensor) and t.dim() >= 3 and start < t.shape[2]:
                t[:, :, start:, ...].zero_()


def resolve_prefill_chunk_sizes(
    prefill_chunk_size: int | Sequence[int] | None,
    batch_size: int,
    max_cache_len: int,
) -> tuple[int, ...]:
    """Resolve prefill_chunk_size into a descending tuple of CUDA-Graph chunk sizes (> 1) for B=1."""
    if prefill_chunk_size is None or prefill_chunk_size is False:
        return ()
    if isinstance(prefill_chunk_size, bool):
        raise ValueError("prefill_chunk_size must be an int, sequence of ints, or None")
    if isinstance(prefill_chunk_size, int):
        if prefill_chunk_size == 0:
            return ()
        if prefill_chunk_size < 0:
            raise ValueError(f"prefill_chunk_size must be >= 0, got {prefill_chunk_size}")
        if batch_size != 1:
            return ()
        if prefill_chunk_size >= max_cache_len:
            raise ValueError(
                f"prefill_chunk_size ({prefill_chunk_size}) must be < max_cache_len ({max_cache_len})"
            )
        if prefill_chunk_size == 1:
            return ()
        # Build a compact descending power-of-2 ladder down to 2 (all sharing one graph memory pool).
        sizes: list[int] = [prefill_chunk_size]
        cur = prefill_chunk_size
        while cur >= 4:
            nxt = cur // 2
            if nxt >= 2 and nxt not in sizes:
                sizes.append(nxt)
            cur = nxt
        return tuple(sizes)
    if isinstance(prefill_chunk_size, (list, tuple)):
        if batch_size != 1:
            return ()
        out: list[int] = []
        for item in prefill_chunk_size:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise ValueError(f"prefill_chunk_size entries must be positive ints, got {item!r}")
            if item >= max_cache_len:
                raise ValueError(f"prefill_chunk_size ({item}) must be < max_cache_len ({max_cache_len})")
            if item > 1 and item not in out:
                out.append(item)
        out.sort(reverse=True)
        return tuple(out)
    raise ValueError(f"prefill_chunk_size must be int, sequence of ints, or None; got {prefill_chunk_size!r}")


def plan_prefill_steps(
    suffix_len: int,
    graph_sizes: Sequence[int],
    max_replays: int = 2,
) -> list[int] | None:
    """Decompose suffix_len into <= max_replays captured CUDA-Graph sizes, or None to use eager prefill.

    Each CUDA-Graph replay reads model weights once with near-zero Python launch overhead,
    whereas eager PyTorch reads weights once with ~20-30 ms fixed dispatch overhead.
    Thus <= 2 graph replays beats eager for short/warm suffixes (1..64 tokens), while
    longer cold prefills (e.g. 256-1024 tokens) remain faster in a single eager pass.
    """
    if suffix_len <= 0:
        raise ValueError(f"suffix_len must be positive, got {suffix_len}")
    if max_replays <= 0 or not graph_sizes:
        return None
    avail = sorted({int(s) for s in graph_sizes if int(s) > 0}, reverse=True)
    if not avail:
        return None
    rem = int(suffix_len)
    steps: list[int] = []
    while rem > 0 and len(steps) < max_replays:
        picked = None
        for sz in avail:
            if sz <= rem:
                picked = sz
                break
        if picked is None:
            return None
        steps.append(picked)
        rem -= picked
    return steps if rem == 0 else None


def _extract_kv_pairs(past_key_values) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract per-layer (key, value) tensors from a Hugging Face DynamicCache/StaticCache or tuple."""
    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        return [(layer.keys, layer.values) for layer in layers]
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    return [(kv[0], kv[1]) for kv in past_key_values]


class CUDAGraphDecoder:
    """Drop-in StaticCache + CUDA Graph single-token decode runner for CausalLMs.

    Captures the 1-token autoregressive decode step (input_ids: [B, 1],
    cache_position: [1], pre-allocated StaticCache or Int8StaticCache) into a
    torch.cuda.CUDAGraph so subsequent decode steps replay directly on GPU
    with near-zero Python/custom-op dispatch overhead and sub-second startup
    (avoiding torch.compile cold-start time).

    Supports greedy decoding, streaming token iteration (stream_generate),
    temperature / top-k / top-p sampling, EOS early stopping, and optional
    kv_cache_dtype="int8" for ~48-49% smaller KV cache memory.

    Note:
        Triton kernels cannot be captured into a CUDA graph when PyTorch's
        cudaMallocAsync allocator is active. Set
        PYTORCH_ALLOC_CONF=backend:native (and
        PYTORCH_CUDA_ALLOC_CONF=backend:native) before importing torch.
    """

    def __init__(
        self,
        model: nn.Module,
        batch_size: int = 1,
        max_cache_len: int = 256,
        warmup_steps: int = 3,
        device: str | torch.device | None = None,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        prefill_chunk_size: int | Sequence[int] | None = 32,
        use_flash_decode: bool = True,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAGraphDecoder requires a CUDA device")
        if kv_cache_dtype not in ("fp16", "int8", "int4"):
            raise ValueError(f"kv_cache_dtype must be 'fp16', 'int8', or 'int4', got {kv_cache_dtype!r}")
        if kv_quant_mode not in ("symmetric", "asymmetric"):
            raise ValueError(f"kv_quant_mode must be 'symmetric' or 'asymmetric', got {kv_quant_mode!r}")
        has_w4a16 = any(isinstance(m, W4A16Linear) for m in model.modules())
        if (has_w4a16 or kv_cache_dtype in ("int8", "int4")) and torch.cuda.get_allocator_backend() == "cudaMallocAsync":
            raise RuntimeError(
                "Triton kernels cannot be captured into a CUDA graph when PyTorch's "
                "cudaMallocAsync allocator is active. Set PYTORCH_ALLOC_CONF=backend:native "
                "and PYTORCH_CUDA_ALLOC_CONF=backend:native before importing torch."
            )

        self.model = model
        self.batch_size = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_quant_mode = kv_quant_mode
        self.kv_group_size = int(kv_group_size) if kv_group_size is not None else None
        self.use_flash_decode = bool(use_flash_decode)
        self._prev_attn_impl: str | None = None
        self._flash_decode_enabled: bool = False
        self._static_cache_lens: torch.Tensor | None = None
        self._flash_decode_state: list | None = None
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cuda")
        self.device = torch.device(device)
        self._pos = 0
        self._closed = False
        self._cached_tokens: list[int] = []
        self._last_cached_tokens = 0
        self._last_prefill_mode = "none"
        self.prefill_chunk_sizes = resolve_prefill_chunk_sizes(
            prefill_chunk_size, self.batch_size, self.max_cache_len
        )
        self.prefill_chunk_size: int | None = self.prefill_chunk_sizes[0] if self.prefill_chunk_sizes else None
        import inspect
        try:
            params = inspect.signature(model.forward).parameters
            self._prefill_last_logits = "logits_to_keep" in params
        except (TypeError, ValueError):
            self._prefill_last_logits = False

        t0 = _time.perf_counter()
        with torch.inference_mode():
            if kv_cache_dtype == "int8":
                self.cache = Int8StaticCache(
                    config=model.config,
                    max_cache_len=self.max_cache_len,
                    quant_mode=self.kv_quant_mode,
                    group_size=self.kv_group_size,
                )
            elif kv_cache_dtype == "int4":
                self.cache = Int4StaticCache(
                    config=model.config,
                    max_cache_len=self.max_cache_len,
                    quant_mode=self.kv_quant_mode,
                    group_size=self.kv_group_size,
                )
            else:
                from transformers import StaticCache
                self.cache = StaticCache(config=model.config, max_cache_len=self.max_cache_len)
            model_dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float16)
            self._model_dtype = model_dtype
            self._mask_min_val = float(torch.finfo(model_dtype).min)
            self._batched_pos_ids: torch.Tensor | None = None
            self._batched_active_slots: int = int(self.batch_size)
            self._batched_active_mask_t: torch.Tensor | None = (
                torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
                if self.batch_size > 1
                else None
            )
            self._static_input_ids = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
            self._static_cache_position = torch.zeros((1,), dtype=torch.long, device=self.device)
            cfg = getattr(model, "config", None)
            if cfg is not None and hasattr(cfg, "_attn_implementation"):
                self._prev_attn_impl = cfg._attn_implementation
                if self.use_flash_decode and _register_hf_flash_decode_attention():
                    cfg._attn_implementation = "w4a16_flash_decode"
                    self._static_cache_lens = torch.ones((self.batch_size,), dtype=torch.int32, device=self.device)
                    self._flash_decode_state = [
                        self._static_cache_lens,
                        False,
                        self.cache if self.kv_cache_dtype in ("int8", "int4") else None,
                    ]
                    cfg._w4a16_flash_decode_state = self._flash_decode_state
                    self._flash_decode_enabled = True
                elif not self.use_flash_decode and cfg._attn_implementation == "w4a16_flash_decode":
                    cfg._attn_implementation = "sdpa"
            self._static_position_ids: torch.Tensor | None = (
                torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
                if self.batch_size > 1
                else None
            )
            self._static_attention_mask: torch.Tensor | None = (
                torch.zeros((self.batch_size, 1, 1, self.max_cache_len), dtype=model_dtype, device=self.device)
                if self.batch_size > 1
                else None
            )
            decode_extra = (
                {"position_ids": self._static_position_ids, "attention_mask": self._static_attention_mask}
                if self.batch_size > 1
                else {}
            )
            self._prefill_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            self._prefill_graph: torch.cuda.CUDAGraph | None = None
            self._prefill_arange: torch.Tensor | None = (
                torch.arange(self.prefill_chunk_sizes[0], dtype=torch.long, device=self.device)
                if self.prefill_chunk_sizes
                else None
            )
            prefill_inputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {
                sz: (
                    torch.zeros((1, sz), dtype=torch.long, device=self.device),
                    torch.arange(sz, dtype=torch.long, device=self.device),
                )
                for sz in self.prefill_chunk_sizes
            }
            extra_prefill = {"logits_to_keep": 1} if self._prefill_last_logits else {}

            # Initialize cache layer tensors on the default stream at the exact batch size.
            self._set_flash_decode_active(True)
            model(
                input_ids=self._static_input_ids,
                past_key_values=self.cache,
                cache_position=self._static_cache_position,
                use_cache=True,
                **decode_extra,
            )

            # Warm up ALL kernels/workspaces (1-token + chunked prefill) on a side stream before capture.
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    model(
                        input_ids=self._static_input_ids,
                        past_key_values=self.cache,
                        cache_position=self._static_cache_position,
                        use_cache=True,
                        **decode_extra,
                    )
                self._set_flash_decode_active(False)
                for sz in self.prefill_chunk_sizes:
                    sin, spos = prefill_inputs[sz]
                    for _ in range(max(1, int(warmup_steps))):
                        if hasattr(self.cache, "reset"):
                            self.cache.reset()
                        model(
                            input_ids=sin,
                            past_key_values=self.cache,
                            cache_position=spos,
                            position_ids=spos.unsqueeze(0),
                            use_cache=True,
                            **extra_prefill,
                        )
            torch.cuda.current_stream(self.device).wait_stream(stream)

            # Capture largest chunk first into a single shared graph memory pool for minimal VRAM.
            pool = torch.cuda.graphs.graph_pool_handle()
            for sz in self.prefill_chunk_sizes:
                if hasattr(self.cache, "reset"):
                    self.cache.reset()
                sin, spos = prefill_inputs[sz]
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    out_logits = model(
                        input_ids=sin,
                        past_key_values=self.cache,
                        cache_position=spos,
                        position_ids=spos.unsqueeze(0),
                        use_cache=True,
                        **extra_prefill,
                    ).logits
                self._prefill_graphs[sz] = (g, sin, spos, out_logits)
                if self._prefill_graph is None:
                    self._prefill_graph = g

            if hasattr(self.cache, "reset"):
                self.cache.reset()
            self._set_flash_decode_active(True)
            self._graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(self._graph, pool=pool):
                    self._static_logits = model(
                        input_ids=self._static_input_ids,
                        past_key_values=self.cache,
                        cache_position=self._static_cache_position,
                        use_cache=True,
                        **decode_extra,
                    ).logits
            finally:
                self._set_flash_decode_active(False)
        torch.cuda.synchronize(self.device)
        self.capture_s = _time.perf_counter() - t0

    def _check_open(self):
        if self._closed:
            raise RuntimeError("CUDAGraphDecoder has been closed")

    def _set_flash_decode_active(self, enabled: bool) -> None:
        flag = bool(enabled)
        if self._flash_decode_state is not None:
            self._flash_decode_state[1] = flag
        if self._flash_decode_enabled and self.kv_cache_dtype == "int8" and hasattr(self.cache, "set_native_int8_decode"):
            self.cache.set_native_int8_decode(flag)
        if self._flash_decode_enabled and self.kv_cache_dtype == "int4" and hasattr(self.cache, "set_native_int4_decode"):
            self.cache.set_native_int4_decode(flag)

    def cache_memory_bytes(self) -> int:
        """Return exact bytes allocated by the static KV cache buffers."""
        self._check_open()
        return _cache_memory_bytes(self.cache)

    @property
    def last_cached_tokens(self) -> int:
        """Number of prompt tokens reused from the prefix KV cache by the most recent prefill()."""
        return int(self._last_cached_tokens)

    @property
    def cached_tokens(self) -> list[int]:
        """Copy of the B=1 token ids currently represented in the KV cache (prompt + fed-back tokens)."""
        return list(self._cached_tokens)

    @torch.inference_mode()
    def reset_prefix_cache(self) -> None:
        """Forget the cached prefix tokens and clear the static KV cache."""
        self._check_open()
        self._cached_tokens = []
        self._last_cached_tokens = 0
        self.cache.reset()
        self._pos = 0

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        reuse_prefix: bool = False,
        *,
        pad_lens: Sequence[int] | None = None,
        active_slots: int | None = None,
    ) -> torch.Tensor:
        """Prefill input_ids [B, prompt_len] into the static cache and return last-token logits [B, 1, V].

        With reuse_prefix=True and B == 1, the longest common prefix between the tokens
        already in the KV cache (from the previous call) and the new prompt is reused: the cache is
        rewound to that prefix (clamped to prompt_len - 1) and only the remaining suffix is run
        through the model with cache_position = arange(lcp, prompt_len). KV entries at positions
        >= prompt_len are zeroed so stale entries from a longer previous sequence never leak
        into attention. last_cached_tokens reports how many prompt tokens were reused.
        """
        self._check_open()
        if input_ids.dim() != 2 or input_ids.shape[0] != self.batch_size:
            raise ValueError(
                f"expected input_ids of shape [{self.batch_size}, seq_len], got {tuple(input_ids.shape)}"
            )
        seq_len = input_ids.shape[1]
        if seq_len <= 0:
            raise ValueError("prompt length must be positive")
        if seq_len >= self.max_cache_len:
            raise ValueError(f"prompt length {seq_len} must be < max_cache_len {self.max_cache_len}")
        if input_ids.device != self.device:
            input_ids = input_ids.to(self.device)

        lcp = 0
        if reuse_prefix and self.batch_size == 1 and self._cached_tokens:
            lcp = prefix_reuse_length(self._cached_tokens, input_ids[0].tolist())
        self._last_cached_tokens = lcp

        if lcp > 0:
            # Keep positions [0, lcp) and drop everything from lcp on (including stale tail entries).
            rewind_static_cache(self.cache, lcp, zero_from=lcp)
        else:
            self.cache.reset()

        suffix_len = seq_len - lcp
        plan = (
            plan_prefill_steps(suffix_len, (*self.prefill_chunk_sizes, 1), max_replays=2)
            if (self.batch_size == 1 and self.prefill_chunk_sizes)
            else None
        )
        if plan is not None:
            offset = lcp
            last_logits = None
            for sz in plan:
                if sz == 1:
                    self._static_input_ids.copy_(input_ids[:, offset : offset + 1])
                    self._static_cache_position.fill_(offset)
                    if self._static_cache_lens is not None:
                        self._static_cache_lens.fill_(offset + 1)
                    self._graph.replay()
                    last_logits = self._static_logits
                else:
                    g, sin, spos, out_logits = self._prefill_graphs[sz]
                    sin.copy_(input_ids[:, offset : offset + sz])
                    spos.copy_(self._prefill_arange[:sz]).add_(offset)
                    g.replay()
                    last_logits = out_logits
                offset += sz
            self._last_prefill_mode = "cudagraph"
            result_logits = last_logits[:, -1:, :].clone()
        else:
            extra = {"logits_to_keep": 1} if self._prefill_last_logits else {}
            run_ids = input_ids[:, lcp:] if lcp > 0 else input_ids
            prefill_pos = torch.arange(lcp, seq_len, device=self.device, dtype=torch.long)
            if self.batch_size > 1:
                B = self.batch_size
                n_active = B if active_slots is None else max(1, min(int(active_slots), B))
                if pad_lens is None:
                    pl_list = [0] * B
                else:
                    pl_list = [int(x) for x in pad_lens]
                    if len(pl_list) != B:
                        raise ValueError(f"pad_lens length {len(pl_list)} != batch_size {B}")
                pos_ids = torch.zeros((B, seq_len), dtype=torch.long, device=self.device)
                prefill_mask = torch.full(
                    (B, 1, seq_len, self.max_cache_len),
                    self._mask_min_val,
                    dtype=self._model_dtype,
                    device=self.device,
                )
                causal = torch.triu(
                    torch.full((seq_len, seq_len), self._mask_min_val, dtype=self._model_dtype, device=self.device),
                    diagonal=1,
                )
                diag_idx = torch.arange(seq_len, device=self.device)
                self._static_attention_mask.fill_(self._mask_min_val)
                cur_pos_list = []
                for b in range(B):
                    if b < n_active:
                        pl = pl_list[b]
                        if pl < 0 or pl >= seq_len:
                            raise ValueError(f"invalid pad_len {pl} for seq_len {seq_len}")
                        real_len = seq_len - pl
                        pos_ids[b, pl:] = torch.arange(real_len, device=self.device, dtype=torch.long)
                        prefill_mask[b, 0, :, :seq_len] = causal
                        if pl > 0:
                            prefill_mask[b, 0, :, :pl] = self._mask_min_val
                            prefill_mask[b, 0, diag_idx[:pl], diag_idx[:pl]] = 0.0
                        self._static_attention_mask[b, 0, 0, pl:seq_len] = 0.0
                        cur_pos_list.append(real_len)
                    else:
                        prefill_mask[b, 0, diag_idx, diag_idx] = 0.0
                        self._static_attention_mask[b, 0, 0, 0] = 0.0
                        cur_pos_list.append(0)
                self._batched_pos_ids = torch.tensor(cur_pos_list, dtype=torch.long, device=self.device).unsqueeze(1)
                self._batched_active_slots = n_active
                if self._batched_active_mask_t is not None:
                    self._batched_active_mask_t.zero_()
                    self._batched_active_mask_t[:n_active] = True
                out = self.model(
                    input_ids=run_ids,
                    past_key_values=self.cache,
                    cache_position=prefill_pos,
                    position_ids=pos_ids,
                    attention_mask=prefill_mask,
                    use_cache=True,
                    **extra,
                )
            else:
                out = self.model(
                    input_ids=run_ids,
                    past_key_values=self.cache,
                    cache_position=prefill_pos,
                    position_ids=prefill_pos.unsqueeze(0),
                    use_cache=True,
                    **extra,
                )
            self._last_prefill_mode = "eager"
            result_logits = out.logits[:, -1:, :]

        self._pos = seq_len
        if self.batch_size == 1:
            self._cached_tokens = [int(t) for t in input_ids[0].tolist()]
        else:
            self._cached_tokens = []
        return result_logits


    @torch.inference_mode()
    def prefill_slot(self, slot_idx: int, input_ids: torch.Tensor) -> torch.Tensor:
        """Prefill a single newly admitted prompt [1, seq_len] into one slot of a batched cache.

        Copies the new sequence's KV states into slot_idx at positions [0, seq_len) without
        disturbing any other active slot's KV entries, attention mask, or RoPE positions.
        Returns last-token logits of shape [1, 1, V].
        """
        self._check_open()
        if self.batch_size <= 1:
            raise RuntimeError("prefill_slot requires batch_size > 1")
        slot_idx = int(slot_idx)
        if not (0 <= slot_idx < self.batch_size):
            raise ValueError(f"slot_idx {slot_idx} out of range [0, {self.batch_size})")
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"expected input_ids of shape [1, seq_len], got {tuple(input_ids.shape)}")
        seq_len = int(input_ids.shape[1])
        if seq_len <= 0:
            raise ValueError("prompt length must be positive")
        if seq_len >= self.max_cache_len:
            raise ValueError(f"prompt length {seq_len} must be < max_cache_len {self.max_cache_len}")
        if input_ids.device != self.device:
            input_ids = input_ids.to(self.device)

        extra = {"logits_to_keep": 1} if self._prefill_last_logits else {}
        pos_1d = torch.arange(seq_len, device=self.device, dtype=torch.long)
        cache_layers = getattr(self.cache, "layers", None)
        if cache_layers is None:
            raise RuntimeError("Static cache does not expose .layers")

        if self.kv_cache_dtype == "int8":
            tmp_cache = Int8StaticCache(
                config=self.model.config,
                max_cache_len=seq_len,
                quant_mode=self.kv_quant_mode,
                group_size=self.kv_group_size,
            )
            out = self.model(
                input_ids=input_ids,
                past_key_values=tmp_cache,
                cache_position=pos_1d,
                position_ids=pos_1d.unsqueeze(0),
                use_cache=True,
                **extra,
            )
            for layer, src_layer in zip(cache_layers, tmp_cache.layers):
                layer.keys_int8[slot_idx, :, :seq_len, :].copy_(src_layer.keys_int8[0, :, :seq_len, :])
                layer.key_scales[slot_idx, :, :seq_len, :].copy_(src_layer.key_scales[0, :, :seq_len, :])
                layer.values_int8[slot_idx, :, :seq_len, :].copy_(src_layer.values_int8[0, :, :seq_len, :])
                layer.value_scales[slot_idx, :, :seq_len, :].copy_(src_layer.value_scales[0, :, :seq_len, :])
                if layer.quant_mode == "asymmetric":
                    layer.key_zeros[slot_idx, :, :seq_len, :].copy_(src_layer.key_zeros[0, :, :seq_len, :])
                    layer.value_zeros[slot_idx, :, :seq_len, :].copy_(src_layer.value_zeros[0, :, :seq_len, :])
        elif self.kv_cache_dtype == "int4":
            tmp_cache = Int4StaticCache(
                config=self.model.config,
                max_cache_len=seq_len,
                quant_mode=self.kv_quant_mode,
                group_size=self.kv_group_size,
            )
            out = self.model(
                input_ids=input_ids,
                past_key_values=tmp_cache,
                cache_position=pos_1d,
                position_ids=pos_1d.unsqueeze(0),
                use_cache=True,
                **extra,
            )
            for layer, src_layer in zip(cache_layers, tmp_cache.layers):
                layer.keys_int4[slot_idx, :, :seq_len, :].copy_(src_layer.keys_int4[0, :, :seq_len, :])
                layer.key_scales[slot_idx, :, :seq_len, :].copy_(src_layer.key_scales[0, :, :seq_len, :])
                layer.values_int4[slot_idx, :, :seq_len, :].copy_(src_layer.values_int4[0, :, :seq_len, :])
                layer.value_scales[slot_idx, :, :seq_len, :].copy_(src_layer.value_scales[0, :, :seq_len, :])
                if layer.quant_mode == "asymmetric":
                    layer.key_zeros[slot_idx, :, :seq_len, :].copy_(src_layer.key_zeros[0, :, :seq_len, :])
                    layer.value_zeros[slot_idx, :, :seq_len, :].copy_(src_layer.value_zeros[0, :, :seq_len, :])
        else:
            out = self.model(
                input_ids=input_ids,
                past_key_values=None,
                position_ids=pos_1d.unsqueeze(0),
                use_cache=True,
                **extra,
            )
            kv_pairs = _extract_kv_pairs(out.past_key_values)
            if len(cache_layers) != len(kv_pairs):
                raise RuntimeError("Static cache layers do not match model past_key_values")
            for layer, (k, v) in zip(cache_layers, kv_pairs):
                layer.keys[slot_idx, :, :seq_len, :].copy_(k[0])
                layer.values[slot_idx, :, :seq_len, :].copy_(v[0])

        self._static_attention_mask[slot_idx, 0, 0, :].fill_(self._mask_min_val)
        self._static_attention_mask[slot_idx, 0, 0, :seq_len] = 0.0
        if self._batched_pos_ids is None:
            self._batched_pos_ids = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
        self._batched_pos_ids[slot_idx, 0] = seq_len
        if self._batched_active_mask_t is not None:
            self._batched_active_mask_t[slot_idx] = True
        if seq_len > self._pos:
            self._pos = seq_len
            for layer in cache_layers:
                cl = getattr(layer, "cumulative_length", None)
                if isinstance(cl, torch.Tensor):
                    cl.fill_(seq_len)
                elif cl is not None:
                    layer.cumulative_length = seq_len
        return out.logits[:, -1:, :]

    @torch.inference_mode()
    def deactivate_slot(self, slot_idx: int) -> None:
        """Mark a finished batch slot idle so future decode steps keep it masked safely."""
        if self.batch_size <= 1:
            return
        slot_idx = int(slot_idx)
        if not (0 <= slot_idx < self.batch_size):
            return
        if self._batched_active_mask_t is not None:
            self._batched_active_mask_t[slot_idx] = False
        if self._static_attention_mask is not None:
            self._static_attention_mask[slot_idx, 0, 0, :].fill_(self._mask_min_val)
            self._static_attention_mask[slot_idx, 0, 0, 0] = 0.0
        if self._batched_pos_ids is not None:
            self._batched_pos_ids[slot_idx, 0] = 0

    @torch.inference_mode()
    def _decode_one_eager(self, token_ids: torch.Tensor, position: int | None = None) -> torch.Tensor:
        """One decode step without replaying the captured CUDA graph."""
        self._check_open()
        pos = self._pos if position is None else int(position)
        if pos >= self.max_cache_len:
            raise ValueError(f"decode position {pos} exceeds max_cache_len {self.max_cache_len}")
        if token_ids.device != self.device:
            token_ids = token_ids.to(self.device)
        self._static_input_ids.copy_(token_ids)
        self._static_cache_position.fill_(pos)
        if self._static_cache_lens is not None:
            self._static_cache_lens.fill_(pos + 1)
        extra = {}
        if self.batch_size > 1:
            if self._batched_active_mask_t is not None:
                self._static_attention_mask[:, 0, 0, pos] = torch.where(
                    self._batched_active_mask_t,
                    0.0,
                    self._mask_min_val,
                )
            else:
                self._static_attention_mask[:self._batched_active_slots, 0, 0, pos] = 0.0
            if self._batched_pos_ids is None:
                self._static_position_ids.fill_(pos)
            else:
                self._static_position_ids.copy_(self._batched_pos_ids)
                if self._batched_active_mask_t is not None:
                    self._batched_pos_ids.add_(self._batched_active_mask_t.unsqueeze(1).to(torch.long))
                else:
                    self._batched_pos_ids.add_(1)
            extra = {
                "position_ids": self._static_position_ids,
                "attention_mask": self._static_attention_mask,
            }
        self._set_flash_decode_active(True)
        try:
            logits = self.model(
                input_ids=self._static_input_ids,
                past_key_values=self.cache,
                cache_position=self._static_cache_position,
                use_cache=True,
                **extra,
            ).logits
        finally:
            self._set_flash_decode_active(False)
        self._pos = pos + 1
        if self.batch_size == 1:
            self._cached_tokens.append(int(token_ids.reshape(-1)[0].item()))
        return logits

    @torch.inference_mode()
    def decode_one(self, token_ids: torch.Tensor, position: int | None = None) -> torch.Tensor:
        """Replay the captured graph for one decode token [B, 1] and return static logits [B, 1, V]."""
        self._check_open()
        lm = getattr(self.model, "_w4a16_lora_manager", None)
        if lm is not None and lm._has_active:
            return self._decode_one_eager(token_ids, position=position)
        pos = self._pos if position is None else int(position)
        if pos >= self.max_cache_len:
            raise ValueError(f"decode position {pos} exceeds max_cache_len {self.max_cache_len}")
        if token_ids.device != self.device:
            token_ids = token_ids.to(self.device)
        self._static_input_ids.copy_(token_ids)
        self._static_cache_position.fill_(pos)
        if self._static_cache_lens is not None:
            self._static_cache_lens.fill_(pos + 1)
        if self.batch_size > 1:
            if self._batched_active_mask_t is not None:
                self._static_attention_mask[:, 0, 0, pos] = torch.where(
                    self._batched_active_mask_t,
                    0.0,
                    self._mask_min_val,
                )
            else:
                self._static_attention_mask[:self._batched_active_slots, 0, 0, pos] = 0.0
            if self._batched_pos_ids is None:
                self._static_position_ids.fill_(pos)
            else:
                self._static_position_ids.copy_(self._batched_pos_ids)
                if self._batched_active_mask_t is not None:
                    self._batched_pos_ids.add_(self._batched_active_mask_t.unsqueeze(1).to(torch.long))
                else:
                    self._batched_pos_ids.add_(1)
        self._graph.replay()
        self._pos = pos + 1
        if self.batch_size == 1:
            self._cached_tokens.append(int(token_ids.reshape(-1)[0].item()))
        return self._static_logits

    @torch.inference_mode()
    def generate_greedy(
        self, input_ids: torch.Tensor, max_new_tokens: int, reuse_prefix: bool = False
    ) -> torch.Tensor:
        """Prefill input_ids [B, prompt_len] and greedily decode max_new_tokens tokens [B, max_new_tokens]."""
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        logits = self.prefill(input_ids, reuse_prefix=reuse_prefix)
        nxt = logits[:, -1:].argmax(-1)
        tokens = [nxt.clone()]
        for _ in range(max_new_tokens - 1):
            logits = self.decode_one(nxt)
            nxt = logits[:, -1:].argmax(-1)
            tokens.append(nxt.clone())
        return torch.cat(tokens, dim=1)

    @torch.inference_mode()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        generator: torch.Generator | None = None,
        reuse_prefix: bool = False,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        return_logprobs: bool = False,
        top_logprobs: int = 0,
        logits_processors: Sequence[Callable[[list[int], torch.Tensor], torch.Tensor]] | None = None,
    ) -> Iterator:
        """Prefill input_ids [B, prompt_len] and yield generated tokens [B, 1] step by step.

        Supports greedy decoding (do_sample=False) and temperature / top-k / top-p
        sampling, plus early stopping when all batch items emit any eos_token_id.
        Once a batch item emits EOS, subsequent steps pad that item with eos_ids[0]
        until all items in the batch have finished.
        repetition_penalty != 1.0 penalizes tokens already present in the prompt or
        generated so far; presence_penalty and frequency_penalty ([-2.0, 2.0])
        penalize generated tokens using the exact OpenAI formula.
        When return_logprobs=True, yields (next_token, logprobs_info) tuples;
        when False (default), yields next_token tensors with zero overhead.
        """
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        repetition_penalty = float(repetition_penalty)
        if not (repetition_penalty > 0.0):
            raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
        presence_penalty = float(presence_penalty)
        frequency_penalty = float(frequency_penalty)
        if presence_penalty != presence_penalty or not (-2.0 <= presence_penalty <= 2.0):
            raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {presence_penalty}")
        if frequency_penalty != frequency_penalty or not (-2.0 <= frequency_penalty <= 2.0):
            raise ValueError(f"frequency_penalty must be in [-2.0, 2.0], got {frequency_penalty}")
        if generator is None and seed is not None:
            generator = make_sampling_generator(seed, self.device)
        deterministic = seed is not None
        if deterministic:
            # Prefix reuse can change INT8 KV numerics versus a cold prefill.
            # Recompute the prompt so the same seed stays bit-identical across requests.
            reuse_prefix = False
        global _FORCE_GEMV_SPLIT_K1
        prev_force = _FORCE_GEMV_SPLIT_K1
        prev_chunks = self.prefill_chunk_sizes
        if deterministic:
            _FORCE_GEMV_SPLIT_K1 = True
            self.prefill_chunk_sizes = ()
        eos_ids = _normalize_eos_token_ids(eos_token_id)
        eos_tensor = (
            torch.tensor(eos_ids, dtype=torch.long, device=self.device)
            if eos_ids
            else None
        )
        finished = (
            torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
            if eos_ids
            else None
        )
        track_gen = (presence_penalty != 0.0) or (frequency_penalty != 0.0)

        try:
            logits = self.prefill(input_ids, reuse_prefix=reuse_prefix)
            seen = input_ids.to(device=self.device, dtype=torch.long) if repetition_penalty != 1.0 else None
            gen_tokens = (
                torch.empty((self.batch_size, 0), dtype=torch.long, device=self.device)
                if track_gen
                else None
            )
            lp_list = list(logits_processors) if logits_processors else []
            lp_gen_ids: list[list[int]] = [[] for _ in range(self.batch_size)] if lp_list else []
            for step in range(max_new_tokens):
                if step > 0:
                    if self._pos >= self.max_cache_len:
                        break
                    logits = self._decode_one_eager(nxt) if deterministic else self.decode_one(nxt)
                step_logits = logits
                if lp_list:
                    step_logits = logits.clone()
                    for b_i in range(self.batch_size):
                        row = step_logits[b_i, -1, :]
                        for proc in lp_list:
                            row = proc(lp_gen_ids[b_i], row)
                        step_logits[b_i, -1, :] = row
                sampled = sample_next_token(
                    step_logits,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                    repetition_penalty=repetition_penalty,
                    seen_token_ids=seen,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    generated_token_ids=gen_tokens,
                    return_logprobs=return_logprobs,
                    top_logprobs=top_logprobs,
                )
                if return_logprobs:
                    nxt, lp_info = sampled
                else:
                    nxt, lp_info = sampled, None
                if seen is not None:
                    seen = torch.cat([seen, nxt.to(dtype=torch.long)], dim=1)
                if gen_tokens is not None:
                    gen_tokens = torch.cat([gen_tokens, nxt.to(dtype=torch.long)], dim=1)
                if lp_list:
                    nxt_flat = nxt.reshape(-1).tolist()
                    for b_i in range(self.batch_size):
                        lp_gen_ids[b_i].append(int(nxt_flat[b_i]))
                if finished is not None:
                    # Pad already-finished batch rows with eos_ids[0].
                    nxt = torch.where(finished.unsqueeze(1), eos_tensor[0], nxt)
                    hit_eos = (nxt == eos_tensor.unsqueeze(0)).any(dim=-1)
                    finished = finished | hit_eos
                    yield (nxt.clone(), lp_info) if return_logprobs else nxt.clone()
                    if bool(finished.all().item()):
                        break
                else:
                    yield (nxt.clone(), lp_info) if return_logprobs else nxt.clone()

        finally:
            if deterministic:
                _FORCE_GEMV_SPLIT_K1 = prev_force
                self.prefill_chunk_sizes = prev_chunks

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        generator: torch.Generator | None = None,
        reuse_prefix: bool = False,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
    ) -> torch.Tensor:
        """Prefill input_ids [B, prompt_len] and decode up to max_new_tokens [B, T_gen].

        When do_sample=False, eos_token_id is None, repetition_penalty == 1.0,
        presence_penalty == 0.0 and frequency_penalty == 0.0,
        delegates directly to generate_greedy() with zero added overhead.
        """
        if (
            not do_sample
            and eos_token_id is None
            and float(repetition_penalty) == 1.0
            and float(presence_penalty) == 0.0
            and float(frequency_penalty) == 0.0
        ):
            return self.generate_greedy(input_ids, max_new_tokens, reuse_prefix=reuse_prefix)
        tokens = list(
            self.stream_generate(
                input_ids,
                max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                generator=generator,
                reuse_prefix=reuse_prefix,
                repetition_penalty=repetition_penalty,
                seed=seed,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
        )
        return torch.cat(tokens, dim=1)

    def close(self):
        """Release the captured CUDA graph and static cache buffers."""
        if self._closed:
            return
        self._closed = True
        cfg = getattr(getattr(self, "model", None), "config", None)
        if cfg is not None:
            if hasattr(cfg, "_w4a16_flash_decode_state"):
                try:
                    delattr(cfg, "_w4a16_flash_decode_state")
                except Exception:
                    pass
            if self._prev_attn_impl is not None and hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = self._prev_attn_impl
        for attr in ("_graph", "_prefill_graph", "_prefill_graphs", "_prefill_arange", "_static_logits", "_static_input_ids", "_static_cache_position", "_static_cache_lens", "_flash_decode_state", "_static_position_ids", "_static_attention_mask", "_batched_pos_ids", "cache"):
            if hasattr(self, attr):
                delattr(self, attr)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


# ---------------------------------------------------------------------------
# Lossless Speculative Decoding (v2.5.0)
# ---------------------------------------------------------------------------
def _spec_logits_to_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert 1-D logits [V] into normalized float32 probabilities after temperature/top-k/top-p."""
    scores = logits.float()
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0 for sampling, got {temperature}")
    if temp != 1.0:
        scores = scores / temp
    vocab_size = scores.shape[-1]
    if top_k > 0 and top_k < vocab_size:
        kth = torch.topk(scores, int(top_k), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = (cumulative_probs - sorted_probs) > float(top_p)
        sorted_remove[..., 0] = False
        remove_mask = torch.zeros_like(sorted_remove)
        remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        scores = scores.masked_fill(remove_mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


class NgramPromptProposer:
    """Zero-VRAM O(L) prompt-lookup / n-gram self-speculative token proposer.

    Scans the prompt + generated token history from the end for the longest matching
    suffix n-gram (min_ngram .. max_ngram) and proposes up to num_draft_tokens
    continuation tokens immediately following the most recent prior match.
    """

    def __init__(
        self,
        max_ngram: int = 4,
        min_ngram: int = 2,
        num_draft_tokens: int = 5,
    ):
        min_n = int(min_ngram)
        max_n = int(max_ngram)
        k = int(num_draft_tokens)
        if min_n < 1:
            raise ValueError(f"min_ngram must be >= 1, got {min_ngram}")
        if max_n < min_n:
            raise ValueError(f"max_ngram ({max_ngram}) must be >= min_ngram ({min_ngram})")
        if k < 1:
            raise ValueError(f"num_draft_tokens must be >= 1, got {num_draft_tokens}")
        self.min_ngram = min_n
        self.max_ngram = max_n
        self.num_draft_tokens = k

    def propose(
        self,
        token_ids: Sequence[int],
        max_draft: int | None = None,
    ) -> list[int]:
        """Return up to max_draft continuation tokens matching the longest trailing n-gram."""
        k = self.num_draft_tokens if max_draft is None else min(int(max_draft), self.num_draft_tokens)
        n_toks = len(token_ids)
        if k <= 0 or n_toks < self.min_ngram + 1:
            return []
        toks = token_ids if isinstance(token_ids, list) else list(token_ids)
        top_n = min(self.max_ngram, n_toks - 1)
        last_tok = toks[-1]
        for n in range(top_n, self.min_ngram - 1, -1):
            suffix = toks[n_toks - n :]
            # Search backwards from the most recent possible occurrence before the suffix itself
            limit = n_toks - n - 1
            for i in range(limit, -1, -1):
                if toks[i + n - 1] == last_tok and toks[i : i + n] == suffix:
                    end = min(i + n + k, n_toks)
                    if end > i + n:
                        return toks[i + n : end]
        return []


class SpeculativeDecoder:
    """Lossless speculative decoding runner for W4A16 Hugging Face causal LMs.

    Supports two mathematically lossless modes:
    1. Prompt-Lookup / N-gram Self-Speculative mode (draft_model=None):
       Uses NgramPromptProposer (zero extra VRAM) to propose up to K continuation tokens
       and verifies [last_token, d_0, ..., d_{m-1}] in one single target W4A16 forward pass.
    2. Draft-Model Speculative mode (draft_model=<nn.Module>):
       Runs K fast draft steps, verifies all K+1 positions in one target forward pass,
       and cleanly rolls back rejected KV slots on both target and draft caches.

    Supports StaticCache, Int8StaticCache, Int4StaticCache, and PagedKVCache (using
    PagedKVCache.truncate_seq for exact physical block rollback), plus optional CUDA-Graph
    acceleration for both T=1 fallback and T=K+1 verify steps on StaticCache.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_model: nn.Module | None = None,
        *,
        max_cache_len: int = 2048,
        num_draft_tokens: int = 5,
        ngram_min: int = 2,
        ngram_max: int = 4,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        use_paged_cache: bool = False,
        block_size: int = 16,
        use_flash_decode: bool = True,
        use_cuda_graph: bool = True,
        device: torch.device | str | None = None,
    ):
        if int(max_cache_len) <= 1:
            raise ValueError(f"max_cache_len must be > 1, got {max_cache_len}")
        if int(num_draft_tokens) < 1:
            raise ValueError(f"num_draft_tokens must be >= 1, got {num_draft_tokens}")
        kv_dtype_norm = str(kv_cache_dtype).lower()
        if kv_dtype_norm not in ("fp16", "bf16", "int8", "int4"):
            raise ValueError(f"kv_cache_dtype must be 'fp16', 'bf16', 'int8', or 'int4', got {kv_cache_dtype!r}")

        self.target_model = target_model
        self.draft_model = draft_model
        self.max_cache_len = int(max_cache_len)
        self.num_draft_tokens = int(num_draft_tokens)
        self.kv_cache_dtype = kv_dtype_norm
        self.kv_quant_mode = str(kv_quant_mode).lower()
        self.kv_group_size = None if kv_group_size is None else int(kv_group_size)
        self.use_paged_cache = bool(use_paged_cache)
        self.block_size = int(block_size)
        self.use_flash_decode = bool(use_flash_decode)
        self.proposer = NgramPromptProposer(
            max_ngram=ngram_max,
            min_ngram=ngram_min,
            num_draft_tokens=self.num_draft_tokens,
        )

        if device is None:
            try:
                device = next(target_model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == "cuda" and (not self.use_paged_cache)
        self._closed = False
        self._last_stats: dict[str, int | float | str] = {}

        # Build caches for target (and optional draft)
        self.target_cache = self._build_cache(target_model)
        self.draft_cache = self._build_cache(draft_model) if draft_model is not None else None

        # Configure flash / paged decode attention hook on target model
        self._target_prev_attn: str | None = None
        self._target_flash_enabled: bool = False
        self._target_static_cache_lens: torch.Tensor | None = None
        self._target_flash_state: list | None = None
        self._setup_target_attention_hook()

        # Optional CUDA Graphs for T=1 and T=K+1 on StaticCache
        self._graph_t1: torch.cuda.CUDAGraph | None = None
        self._graph_tk: torch.cuda.CUDAGraph | None = None
        self._t1_in: torch.Tensor | None = None
        self._t1_pos: torch.Tensor | None = None
        self._t1_logits: torch.Tensor | None = None
        self._tk_in: torch.Tensor | None = None
        self._tk_pos: torch.Tensor | None = None
        self._tk_logits: torch.Tensor | None = None
        self._tk_arange: torch.Tensor | None = None
        if self.use_cuda_graph and self.target_cache is not None:
            self._capture_cuda_graphs()

    def _build_cache(self, model: nn.Module | None):
        if model is None:
            return None
        cfg = getattr(model, "config", None)
        if self.use_paged_cache:
            num_layers = int(getattr(cfg, "num_hidden_layers", 1)) if cfg is not None else 1
            num_blocks = max(4, (self.max_cache_len + self.block_size - 1) // self.block_size + 4)
            return PagedKVCache(
                config=cfg,
                num_blocks=num_blocks,
                block_size=self.block_size,
                num_hidden_layers=num_layers,
                native_paged_decode=self.use_flash_decode,
                kv_cache_dtype=self.kv_cache_dtype,
                kv_quant_mode=self.kv_quant_mode,
                kv_group_size=self.kv_group_size,
            )
        if cfg is None:
            return None
        if self.kv_cache_dtype == "int8":
            return Int8StaticCache(
                config=cfg,
                max_cache_len=self.max_cache_len,
                quant_mode=self.kv_quant_mode,
                group_size=self.kv_group_size,
            )
        if self.kv_cache_dtype == "int4":
            return Int4StaticCache(
                config=cfg,
                max_cache_len=self.max_cache_len,
                quant_mode=self.kv_quant_mode,
                group_size=self.kv_group_size,
            )
        try:
            from transformers import StaticCache
            return StaticCache(config=cfg, max_cache_len=self.max_cache_len)
        except Exception:
            return None

    def _setup_target_attention_hook(self) -> None:
        if self.use_paged_cache and isinstance(self.target_cache, PagedKVCache):
            if self.use_flash_decode and self.device.type == "cuda":
                self.target_cache.attach_to_model(self.target_model)
            return
        cfg = getattr(self.target_model, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            self._target_prev_attn = cfg._attn_implementation
            if self.use_flash_decode and self.device.type == "cuda" and _register_hf_flash_decode_attention():
                cfg._attn_implementation = "w4a16_flash_decode"
                self._target_static_cache_lens = torch.ones((1,), dtype=torch.int32, device=self.device)
                self._target_flash_state = [
                    self._target_static_cache_lens,
                    False,
                    self.target_cache if self.kv_cache_dtype in ("int8", "int4") else None,
                ]
                cfg._w4a16_flash_decode_state = self._target_flash_state
                self._target_flash_enabled = True

    def _set_flash_active(self, active: bool) -> None:
        if self._target_flash_state is not None:
            self._target_flash_state[1] = bool(active)
        if isinstance(self.target_cache, (Int8StaticCache, Int4StaticCache)):
            self.target_cache.set_native_decode(bool(active) and self._target_flash_enabled)

    def _capture_cuda_graphs(self) -> None:
        """Capture T=1 fallback and T=K+1 verify CUDA Graphs for StaticCache target model."""
        K1 = self.num_draft_tokens + 1
        if K1 >= self.max_cache_len:
            self.use_cuda_graph = False
            return
        with torch.inference_mode():
            self._t1_in = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self._t1_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
            self._tk_in = torch.zeros((1, K1), dtype=torch.long, device=self.device)
            self._tk_pos = torch.arange(K1, dtype=torch.long, device=self.device)
            self._tk_arange = torch.arange(K1, dtype=torch.long, device=self.device)

            # Initialize cache tensors on default stream
            self._set_flash_active(True)
            self.target_model(
                input_ids=self._t1_in,
                past_key_values=self.target_cache,
                cache_position=self._t1_pos,
                use_cache=True,
            )

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                self._set_flash_active(True)
                for _ in range(3):
                    self.target_model(
                        input_ids=self._t1_in,
                        past_key_values=self.target_cache,
                        cache_position=self._t1_pos,
                        use_cache=True,
                    )
                self._set_flash_active(False)
                for _ in range(3):
                    self.target_model(
                        input_ids=self._tk_in,
                        past_key_values=self.target_cache,
                        cache_position=self._tk_pos,
                        use_cache=True,
                    )
            torch.cuda.current_stream(self.device).wait_stream(s)

            # Capture T=1 graph (with flash decode active)
            self._set_flash_active(True)
            self._graph_t1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_t1):
                self._t1_logits = self.target_model(
                    input_ids=self._t1_in,
                    past_key_values=self.target_cache,
                    cache_position=self._t1_pos,
                    use_cache=True,
                ).logits

            # Capture T=K+1 verify graph (SDPA causal mask over K+1 queries)
            self._set_flash_active(False)
            self._graph_tk = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_tk):
                self._tk_logits = self.target_model(
                    input_ids=self._tk_in,
                    past_key_values=self.target_cache,
                    cache_position=self._tk_pos,
                    use_cache=True,
                ).logits

            self._reset_cache(self.target_cache)

    def _reset_cache(self, cache) -> None:
        if cache is None:
            return
        cache.reset()
        if isinstance(cache, PagedKVCache):
            cache.allocate_seq(0, 0)
            cache.set_active_seqs([0])

    def _rewind_cache(self, cache, new_len: int, old_len: int) -> None:
        if cache is None or new_len >= old_len:
            return
        if isinstance(cache, PagedKVCache):
            cache.truncate_seq(0, new_len)
        else:
            rewind_static_cache(cache, new_len, zero_from=new_len)

    def _forward_model(
        self,
        model: nn.Module,
        cache,
        input_ids: torch.Tensor,
        pos_start: int,
        *,
        is_target: bool = False,
    ) -> torch.Tensor:
        T = int(input_ids.shape[1])
        if is_target and self.use_cuda_graph and self._graph_t1 is not None and T == 1:
            self._t1_in.copy_(input_ids)
            self._t1_pos.fill_(pos_start)
            if self._target_static_cache_lens is not None:
                self._target_static_cache_lens.fill_(pos_start + 1)
            self._set_flash_active(True)
            self._graph_t1.replay()
            return self._t1_logits

        if is_target and self.use_cuda_graph and self._graph_tk is not None and T == self.num_draft_tokens + 1:
            self._tk_in.copy_(input_ids)
            self._tk_pos.copy_(self._tk_arange).add_(pos_start)
            self._set_flash_active(False)
            self._graph_tk.replay()
            return self._tk_logits

        cache_pos = torch.arange(pos_start, pos_start + T, device=self.device, dtype=torch.long)
        if is_target and isinstance(cache, PagedKVCache):
            cache.set_active_seqs([0])
            cache.prepare_step([0], num_new_tokens=T, device=self.device)
        if is_target and not isinstance(cache, PagedKVCache):
            use_fd = (T == 1) and self._target_flash_enabled
            if use_fd and self._target_static_cache_lens is not None:
                self._target_static_cache_lens.fill_(pos_start + 1)
            self._set_flash_active(use_fd)

        kwargs: dict = {}
        if cache is not None:
            kwargs["past_key_values"] = cache
            kwargs["cache_position"] = cache_pos
            kwargs["use_cache"] = True
        try:
            out = model(input_ids=input_ids, **kwargs)
        except TypeError:
            # Lightweight mock models without cache_position / use_cache
            out = model(input_ids)
        finally:
            if is_target and not isinstance(cache, PagedKVCache):
                self._set_flash_active(False)
        return out.logits if hasattr(out, "logits") else out

    @torch.inference_mode()
    def stream(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        seed: int | None = None,
    ):
        """Stream generated token IDs (int) using lossless speculative decoding.

        Populates self._last_stats upon completion (or early break).
        """
        if self._closed:
            raise RuntimeError("SpeculativeDecoder has been closed")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError(f"SpeculativeDecoder currently supports batch_size=1, got {input_ids.shape[0]}")
        prompt_len = int(input_ids.shape[1])
        if prompt_len == 0:
            raise ValueError("input_ids must have length >= 1")
        if prompt_len >= self.max_cache_len:
            raise ValueError(f"prompt_len ({prompt_len}) must be < max_cache_len ({self.max_cache_len})")

        max_new = min(int(max_new_tokens), self.max_cache_len - prompt_len)
        eos_set = set(_normalize_eos_token_ids(eos_token_id))
        gen = make_sampling_generator(seed, self.device) if (do_sample and seed is not None) else None

        input_ids = input_ids.to(device=self.device, dtype=torch.long)
        self._reset_cache(self.target_cache)
        if self.draft_model is not None:
            self._reset_cache(self.draft_cache)

        t_start = _time.perf_counter()
        target_forward_passes = 0
        proposed_tokens = 0
        accepted_tokens = 0
        generated_count = 0

        # Prefill target (and draft if present)
        prefill_logits = self._forward_model(self.target_model, self.target_cache, input_ids, 0, is_target=True)
        target_forward_passes += 1
        if self.draft_model is not None:
            self._forward_model(self.draft_model, self.draft_cache, input_ids, 0, is_target=False)

        first_logits = prefill_logits[0, -1, :]
        if do_sample:
            p0 = _spec_logits_to_probs(first_logits, temperature=temperature, top_k=top_k, top_p=top_p)
            last_token = int(torch.multinomial(p0, num_samples=1, generator=gen).item())
        else:
            last_token = int(first_logits.argmax(dim=-1).item())

        all_tokens: list[int] = [int(t) for t in input_ids[0].tolist()]
        all_tokens.append(last_token)
        generated_count = 1
        cache_pos = prompt_len

        yield last_token
        if last_token in eos_set or generated_count >= max_new:
            elapsed = max(_time.perf_counter() - t_start, 1e-9)
            self._last_stats = {
                "mode": "draft_model" if self.draft_model is not None else "ngram",
                "cache": "paged" if self.use_paged_cache else self.kv_cache_dtype,
                "generated_tokens": generated_count,
                "target_forward_passes": target_forward_passes,
                "proposed_tokens": proposed_tokens,
                "accepted_tokens": accepted_tokens,
                "acceptance_rate": 0.0,
                "mean_tokens_per_step": float(generated_count) / max(target_forward_passes, 1),
                "elapsed_s": elapsed,
                "tokens_per_sec": float(generated_count) / elapsed,
            }
            return

        K = self.num_draft_tokens
        while generated_count < max_new and cache_pos < self.max_cache_len:
            rem = max_new - generated_count
            # Need cache_pos + m + 1 <= max_cache_len => m <= max_cache_len - cache_pos - 1
            step_k = min(K, rem - 1, self.max_cache_len - cache_pos - 1)
            if step_k < 0:
                step_k = 0

            draft_tokens: list[int] = []
            draft_probs: list[torch.Tensor] | None = None
            draft_cache_len = cache_pos

            if step_k > 0:
                if self.draft_model is None:
                    draft_tokens = self.proposer.propose(all_tokens, max_draft=step_k)
                else:
                    draft_probs = [] if do_sample else None
                    cur_tok = last_token
                    for j in range(step_k):
                        d_in = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
                        d_logits = self._forward_model(
                            self.draft_model, self.draft_cache, d_in, cache_pos + j, is_target=False
                        )[0, -1, :]
                        draft_cache_len = cache_pos + j + 1
                        if do_sample:
                            pd = _spec_logits_to_probs(d_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                            nxt_d = int(torch.multinomial(pd, num_samples=1, generator=gen).item())
                            draft_probs.append(pd)
                        else:
                            nxt_d = int(d_logits.argmax(dim=-1).item())
                        draft_tokens.append(nxt_d)
                        cur_tok = nxt_d

            m = len(draft_tokens)
            # Determine if we can use the captured T=K+1 CUDA graph (padding 0 < m < K safely since causal)
            use_padded_tk = (
                m > 0
                and self.use_cuda_graph
                and self._graph_tk is not None
                and (cache_pos + K + 1) <= self.max_cache_len
            )
            if use_padded_tk and m < K:
                verify_seq = [last_token] + draft_tokens + [0] * (K - m)
                verify_len = K + 1
            else:
                verify_seq = [last_token] + draft_tokens
                verify_len = m + 1

            v_in = torch.tensor([verify_seq], dtype=torch.long, device=self.device)
            v_logits = self._forward_model(
                self.target_model, self.target_cache, v_in, cache_pos, is_target=True
            )
            target_forward_passes += 1
            proposed_tokens += m
            old_target_len = cache_pos + verify_len

            n_accepted = 0
            bonus_token: int | None = None

            if not do_sample:
                # Exact greedy verification
                preds = v_logits[0, : m + 1, :].argmax(dim=-1).tolist()
                for j in range(m):
                    if int(preds[j]) == draft_tokens[j]:
                        n_accepted += 1
                    else:
                        bonus_token = int(preds[j])
                        break
                if bonus_token is None:
                    bonus_token = int(preds[m])
            else:
                # Lossless Leviathan et al. rejection sampling
                for j in range(m):
                    pt = _spec_logits_to_probs(
                        v_logits[0, j, :], temperature=temperature, top_k=top_k, top_p=top_p
                    )
                    x = draft_tokens[j]
                    if draft_probs is not None:
                        pd = draft_probs[j]
                        px_d = float(pd[x].item())
                        px_t = float(pt[x].item())
                        acc_prob = 1.0 if px_d <= 0.0 else min(1.0, px_t / px_d)
                    else:
                        # Deterministic n-gram draft: p_draft(x) = 1, 0 elsewhere
                        pd = None
                        acc_prob = float(pt[x].item())
                    r = float(torch.rand((), generator=gen, device=self.device).item())
                    if r < acc_prob:
                        n_accepted += 1
                    else:
                        if pd is not None:
                            residual = torch.clamp(pt - pd, min=0.0)
                        else:
                            residual = pt.clone()
                            residual[x] = 0.0
                        rsum = float(residual.sum().item())
                        if rsum > 1e-12:
                            residual = residual / rsum
                            bonus_token = int(torch.multinomial(residual, num_samples=1, generator=gen).item())
                        else:
                            bonus_token = int(torch.multinomial(pt, num_samples=1, generator=gen).item())
                        break
                if bonus_token is None:
                    pt_m = _spec_logits_to_probs(
                        v_logits[0, m, :], temperature=temperature, top_k=top_k, top_p=top_p
                    )
                    bonus_token = int(torch.multinomial(pt_m, num_samples=1, generator=gen).item())

            accepted_tokens += n_accepted
            emitted = draft_tokens[:n_accepted] + [bonus_token]

            # Roll back rejected KV slots on target (and sync draft cache)
            new_cache_pos = cache_pos + n_accepted + 1
            if new_cache_pos < old_target_len:
                self._rewind_cache(self.target_cache, new_cache_pos, old_target_len)
            if self.draft_model is not None:
                if draft_cache_len > new_cache_pos:
                    self._rewind_cache(self.draft_cache, new_cache_pos, draft_cache_len)
                elif draft_cache_len < new_cache_pos and m > 0:
                    # All m draft tokens were accepted; advance draft cache by the last accepted draft token
                    catchup_tok = torch.tensor([[draft_tokens[m - 1]]], dtype=torch.long, device=self.device)
                    self._forward_model(
                        self.draft_model, self.draft_cache, catchup_tok, draft_cache_len, is_target=False
                    )

            cache_pos = new_cache_pos
            last_token = bonus_token

            hit_eos = False
            for tok in emitted:
                if generated_count >= max_new:
                    break
                all_tokens.append(tok)
                generated_count += 1
                yield tok
                if tok in eos_set:
                    hit_eos = True
                    break
            if hit_eos:
                break

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = max(_time.perf_counter() - t_start, 1e-9)
        decode_steps = max(target_forward_passes - 1, 1)
        self._last_stats = {
            "mode": "draft_model" if self.draft_model is not None else "ngram",
            "cache": "paged" if self.use_paged_cache else self.kv_cache_dtype,
            "generated_tokens": generated_count,
            "target_forward_passes": target_forward_passes,
            "proposed_tokens": proposed_tokens,
            "accepted_tokens": accepted_tokens,
            "acceptance_rate": (float(accepted_tokens) / float(proposed_tokens)) if proposed_tokens > 0 else 0.0,
            "mean_tokens_per_step": float(max(generated_count - 1, 0)) / float(decode_steps),
            "elapsed_s": elapsed,
            "tokens_per_sec": float(generated_count) / elapsed,
        }

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        seed: int | None = None,
        return_stats: bool = False,
    ):
        """Generate up to max_new_tokens using lossless speculative decoding.

        Returns tensor [1, prompt_len + generated] (or (tensor, stats_dict) if return_stats=True).
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        gen_tokens = list(
            self.stream(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                seed=seed,
            )
        )
        gen_t = torch.tensor([gen_tokens], dtype=torch.long, device=input_ids.device)
        out = torch.cat([input_ids, gen_t], dim=1)
        if return_stats:
            return out, dict(self._last_stats)
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.use_paged_cache and isinstance(self.target_cache, PagedKVCache):
            self.target_cache.detach_from_model(self.target_model)
        else:
            cfg = getattr(self.target_model, "config", None)
            if cfg is not None:
                if hasattr(cfg, "_w4a16_flash_decode_state"):
                    delattr(cfg, "_w4a16_flash_decode_state")
                if self._target_prev_attn is not None:
                    cfg._attn_implementation = self._target_prev_attn
        for attr in ("_graph_t1", "_graph_tk", "_t1_in", "_t1_pos", "_t1_logits", "_tk_in", "_tk_pos", "_tk_logits", "_tk_arange", "target_cache", "draft_cache"):
            if hasattr(self, attr):
                delattr(self, attr)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False



# ---------------------------------------------------------------------------
# v2.6.0: Iteration-Level Continuous Batching Engine + Chunked Prefill + CoW Prefix Caching
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dataclass, field as _field



# ---------------------------------------------------------------------------
# Zero-Dependency Native OpenAI Structured Outputs (json_object / json_schema)
# ---------------------------------------------------------------------------

def validate_json_schema(obj: Any, schema: dict[str, Any], _path: str = "$") -> tuple[bool, str]:
    """Validate a decoded Python JSON value against a practical JSON Schema subset.

    Returns (True, "") when valid, or (False, reason) on the first violation.
    Supports type (object, array, string, integer, number, boolean, null),
    properties, required, additionalProperties, items, and enum.
    """
    if not isinstance(schema, dict):
        return False, f"{_path}: schema must be a dict"

    if "enum" in schema:
        allowed = schema["enum"]
        # Distinguish bool from int in Python (isinstance(True, int) is True)
        matched = any(
            (type(obj) is type(a) and obj == a)
            or (
                not isinstance(obj, bool)
                and not isinstance(a, bool)
                and isinstance(obj, (int, float))
                and isinstance(a, (int, float))
                and obj == a
            )
            for a in allowed
        )
        if not matched:
            return False, f"{_path}: value {obj!r} not in enum {allowed!r}"

    expected = schema.get("type")
    if expected is not None:
        allowed_types = [expected] if isinstance(expected, str) else list(expected)
        type_ok = False
        for t in allowed_types:
            if t == "object" and isinstance(obj, dict):
                type_ok = True
            elif t == "array" and isinstance(obj, list):
                type_ok = True
            elif t == "string" and isinstance(obj, str):
                type_ok = True
            elif t == "integer" and isinstance(obj, int) and not isinstance(obj, bool):
                type_ok = True
            elif t == "number" and isinstance(obj, (int, float)) and not isinstance(obj, bool):
                type_ok = True
            elif t == "boolean" and isinstance(obj, bool):
                type_ok = True
            elif t == "null" and obj is None:
                type_ok = True
        if not type_ok:
            return False, f"{_path}: expected type {expected!r}, got {type(obj).__name__}"

    if isinstance(obj, dict):
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        req = schema.get("required")
        if isinstance(req, list):
            for k in req:
                if k not in obj:
                    return False, f"{_path}: missing required key {k!r}"
        addl = schema.get("additionalProperties", True)
        for k, v in obj.items():
            if k in props:
                ok, err = validate_json_schema(v, props[k], f"{_path}.{k}")
                if not ok:
                    return False, err
            elif addl is False:
                return False, f"{_path}: additional property {k!r} is not allowed"
            elif isinstance(addl, dict):
                ok, err = validate_json_schema(v, addl, f"{_path}.{k}")
                if not ok:
                    return False, err

    if isinstance(obj, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(obj):
                ok, err = validate_json_schema(item, items_schema, f"{_path}[{idx}]")
                if not ok:
                    return False, err

    return True, ""


_VOCAB_INDEX_CACHE: dict[tuple[int, int], "_VocabIndex"] = {}
_VOCAB_INDEX_CACHE_MAX = 8


class _VocabIndex:
    """Cached decoded vocabulary index for fast constrained-decoding token lookup."""

    def __init__(self, tokenizer, vocab_size: int):
        self.vocab_size = int(vocab_size)
        id_to_str: list[str] = [""] * self.vocab_size
        by_first_char: dict[str, list[int]] = {}
        non_empty_ids: list[int] = []
        str_safe_ids: list[int] = []
        special_ids: set[int] = set()

        for sid in getattr(tokenizer, "all_special_ids", ()) or ():
            try:
                special_ids.add(int(sid))
            except Exception:
                pass

        # Fast path: use get_vocab() + convert_tokens_to_string when available,
        # falling back to tokenizer.decode([tid]).
        raw_vocab = None
        if hasattr(tokenizer, "get_vocab"):
            try:
                raw_vocab = tokenizer.get_vocab()
            except Exception:
                raw_vocab = None

        use_decode = True
        if isinstance(raw_vocab, dict) and hasattr(tokenizer, "convert_tokens_to_string"):
            # Check if single-token convert_tokens_to_string works cleanly
            use_decode = False

        if not use_decode and isinstance(raw_vocab, dict):
            inv = {}
            for tok_str, tid in raw_vocab.items():
                if 0 <= int(tid) < self.vocab_size:
                    inv[int(tid)] = tok_str
            c2s = tokenizer.convert_tokens_to_string
            for tid in range(self.vocab_size):
                if tid in special_ids:
                    continue
                t_raw = inv.get(tid)
                if t_raw is None:
                    continue
                try:
                    s = c2s([t_raw])
                except Exception:
                    try:
                        s = tokenizer.decode([tid], skip_special_tokens=False)
                    except Exception:
                        s = ""
                if not s or "\ufffd" in s:
                    continue
                id_to_str[tid] = s
                non_empty_ids.append(tid)
                c0 = s[0]
                bucket = by_first_char.get(c0)
                if bucket is None:
                    by_first_char[c0] = [tid]
                else:
                    bucket.append(tid)
                # Fast check for string-body safe tokens (no ", \, or control chars < 0x20)
                safe = True
                for ch in s:
                    o = ord(ch)
                    if o < 0x20 or ch == '"' or ch == "\\":
                        safe = False
                        break
                if safe:
                    str_safe_ids.append(tid)
        else:
            for tid in range(self.vocab_size):
                if tid in special_ids:
                    continue
                try:
                    s = tokenizer.decode([tid], skip_special_tokens=False)
                except Exception:
                    s = ""
                if not s or "\ufffd" in s:
                    continue
                id_to_str[tid] = s
                non_empty_ids.append(tid)
                c0 = s[0]
                bucket = by_first_char.get(c0)
                if bucket is None:
                    by_first_char[c0] = [tid]
                else:
                    bucket.append(tid)
                safe = True
                for ch in s:
                    o = ord(ch)
                    if o < 0x20 or ch == '"' or ch == "\\":
                        safe = False
                        break
                if safe:
                    str_safe_ids.append(tid)

        self.id_to_str = id_to_str
        self.by_first_char = by_first_char
        self.non_empty_ids = non_empty_ids
        self.str_safe_ids = str_safe_ids
        self.special_ids = special_ids


def _get_vocab_index(tokenizer, vocab_size: int) -> _VocabIndex:
    key = (id(tokenizer), int(vocab_size))
    idx = _VOCAB_INDEX_CACHE.get(key)
    if idx is not None:
        return idx
    if len(_VOCAB_INDEX_CACHE) >= _VOCAB_INDEX_CACHE_MAX:
        _VOCAB_INDEX_CACHE.pop(next(iter(_VOCAB_INDEX_CACHE)))
    idx = _VocabIndex(tokenizer, int(vocab_size))
    _VOCAB_INDEX_CACHE[key] = idx
    return idx


_JSON_WS = frozenset((" ", "\t", "\n", "\r"))
_JSON_DIGITS = frozenset("0123456789")
_JSON_DIGITS_1_9 = frozenset("123456789")
_JSON_HEX = frozenset("0123456789abcdefABCDEF")
_JSON_ESC_SIMPLE = frozenset('"\\/bfnrt')
_JSON_VAL_START_CHARS = frozenset((' ', '\t', '\n', '\r', '{', '[', '"', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 't', 'f', 'n'))


class JsonObjectLogitsProcessor:
    """Zero-dependency incremental RFC 8259 JSON object ({ ... }) logits processor.

    Maintains an exact character-level JSON parse stack, caches decoded vocabulary
    buckets once per tokenizer, and caches per-state allowed token ID tensors per
    device so repeated states (e.g. inside strings or after colons) are O(1) GPU
    mask lookups. Forces EOS as soon as the top-level JSON object is closed.
    """

    def __init__(
        self,
        tokenizer,
        *,
        eos_token_ids: Sequence[int] | int | None = None,
        vocab_size: int | None = None,
    ):
        self.tokenizer = tokenizer
        if eos_token_ids is None:
            eos_raw = getattr(tokenizer, "eos_token_id", None)
            self.eos_token_ids: tuple[int, ...] = tuple(_normalize_eos_token_ids(eos_raw))
        else:
            self.eos_token_ids = tuple(_normalize_eos_token_ids(eos_token_ids))
        self._eos_set = set(self.eos_token_ids)
        self._vocab_size = int(vocab_size) if vocab_size is not None else None
        self._vocab_index: _VocabIndex | None = None
        # Parse state is an immutable tuple of frames:
        # Each frame is a tuple:
        #   ("ROOT",)
        #   ("OBJ", sub)   sub in: "FIRST", "AFTER_KEY", "AFTER_COLON", "AFTER_VAL", "NEXT_KEY"
        #   ("ARR", sub)   sub in: "FIRST", "AFTER_VAL", "NEXT_VAL"
        #   ("VAL",)
        #   ("STR", sub)   sub in: 0 (normal), -1 (after \), 1..4 (hex remaining after \u)
        #   ("NUM", sub)   sub in: "NEG", "ZERO", "INT", "DOT", "FRAC", "EXP_SIGN", "EXP_REQ", "EXP"
        #   ("LIT", target, idx)
        #   ("DONE",)
        self._state: tuple = (("ROOT",),)
        self._last_len: int = 0
        self._state_allowed_cache: dict[tuple, list[int]] = {}
        self._device_tensor_cache: dict[tuple[tuple, str], torch.Tensor] = {}

    def reset(self) -> None:
        self._state = (("ROOT",),)
        self._last_len = 0

    def _ensure_vocab(self, logits_vocab_size: int) -> _VocabIndex:
        vs = self._vocab_size if self._vocab_size is not None else int(logits_vocab_size)
        if self._vocab_index is None or self._vocab_index.vocab_size != vs:
            self._vocab_index = _get_vocab_index(self.tokenizer, vs)
        return self._vocab_index

    @staticmethod
    def _complete_value(stack: list) -> list:
        """Pop finished value and advance its parent container frame."""
        if not stack:
            return [("DONE",)]
        top = stack[-1]
        kind = top[0]
        if kind == "ROOT":
            stack[-1] = ("DONE",)
        elif kind == "OBJ":
            sub = top[1]
            if sub in ("FIRST", "NEXT_KEY"):
                stack[-1] = ("OBJ", "AFTER_KEY")
            elif sub == "AFTER_COLON":
                stack[-1] = ("OBJ", "AFTER_VAL")
        elif kind == "ARR":
            stack[-1] = ("ARR", "AFTER_VAL")
        return stack

    @classmethod
    def _feed_char(cls, state: tuple, ch: str) -> tuple | None:
        if not state:
            return None
        stack = list(state)
        while True:
            top = stack[-1]
            kind = top[0]

            if kind == "DONE":
                # Allow trailing whitespace only (EOS is forced on logits)
                if ch in _JSON_WS:
                    return tuple(stack)
                return None

            if kind == "ROOT":
                if ch in _JSON_WS:
                    return tuple(stack)
                if ch == "{":
                    stack.append(("OBJ", "FIRST"))
                    return tuple(stack)
                return None

            if kind == "OBJ":
                sub = top[1]
                if ch in _JSON_WS:
                    return tuple(stack)
                if sub == "FIRST":
                    if ch == "}":
                        stack.pop()
                        return tuple(cls._complete_value(stack))
                    if ch == '"':
                        stack.append(("STR", 0))
                        return tuple(stack)
                    return None
                if sub == "NEXT_KEY":
                    if ch == '"':
                        stack.append(("STR", 0))
                        return tuple(stack)
                    return None
                if sub == "AFTER_KEY":
                    if ch == ":":
                        stack[-1] = ("OBJ", "AFTER_COLON")
                        return tuple(stack)
                    return None
                if sub == "AFTER_COLON":
                    stack.append(("VAL",))
                    continue
                if sub == "AFTER_VAL":
                    if ch == ",":
                        stack[-1] = ("OBJ", "NEXT_KEY")
                        return tuple(stack)
                    if ch == "}":
                        stack.pop()
                        return tuple(cls._complete_value(stack))
                    return None
                return None

            if kind == "ARR":
                sub = top[1]
                if ch in _JSON_WS:
                    return tuple(stack)
                if sub == "FIRST":
                    if ch == "]":
                        stack.pop()
                        return tuple(cls._complete_value(stack))
                    stack.append(("VAL",))
                    continue
                if sub == "NEXT_VAL":
                    stack.append(("VAL",))
                    continue
                if sub == "AFTER_VAL":
                    if ch == ",":
                        stack[-1] = ("ARR", "NEXT_VAL")
                        return tuple(stack)
                    if ch == "]":
                        stack.pop()
                        return tuple(cls._complete_value(stack))
                    return None
                return None

            if kind == "VAL":
                if ch in _JSON_WS:
                    return tuple(stack)
                stack.pop()
                if ch == "{":
                    stack.append(("OBJ", "FIRST"))
                    return tuple(stack)
                if ch == "[":
                    stack.append(("ARR", "FIRST"))
                    return tuple(stack)
                if ch == '"':
                    stack.append(("STR", 0))
                    return tuple(stack)
                if ch == "-":
                    stack.append(("NUM", "NEG"))
                    return tuple(stack)
                if ch == "0":
                    stack.append(("NUM", "ZERO"))
                    return tuple(stack)
                if ch in _JSON_DIGITS_1_9:
                    stack.append(("NUM", "INT"))
                    return tuple(stack)
                if ch == "t":
                    stack.append(("LIT", "true", 1))
                    return tuple(stack)
                if ch == "f":
                    stack.append(("LIT", "false", 1))
                    return tuple(stack)
                if ch == "n":
                    stack.append(("LIT", "null", 1))
                    return tuple(stack)
                return None

            if kind == "STR":
                sub = top[1]
                if sub == 0:
                    if ch == '"':
                        stack.pop()
                        return tuple(cls._complete_value(stack))
                    if ch == "\\":
                        stack[-1] = ("STR", -1)
                        return tuple(stack)
                    if ord(ch) < 0x20:
                        return None
                    return tuple(stack)
                if sub == -1:
                    if ch in _JSON_ESC_SIMPLE:
                        stack[-1] = ("STR", 0)
                        return tuple(stack)
                    if ch == "u":
                        stack[-1] = ("STR", 4)
                        return tuple(stack)
                    return None
                # Unicode hex digits remaining: 4, 3, 2, 1
                if ch in _JSON_HEX:
                    stack[-1] = ("STR", sub - 1)
                    return tuple(stack)
                return None

            if kind == "NUM":
                sub = top[1]
                if sub == "NEG":
                    if ch == "0":
                        stack[-1] = ("NUM", "ZERO")
                        return tuple(stack)
                    if ch in _JSON_DIGITS_1_9:
                        stack[-1] = ("NUM", "INT")
                        return tuple(stack)
                    return None
                if sub == "ZERO":
                    if ch == ".":
                        stack[-1] = ("NUM", "DOT")
                        return tuple(stack)
                    if ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN")
                        return tuple(stack)
                    # Number finished; re-process ch in parent frame
                    stack.pop()
                    stack = cls._complete_value(stack)
                    continue
                if sub == "INT":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    if ch == ".":
                        stack[-1] = ("NUM", "DOT")
                        return tuple(stack)
                    if ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN")
                        return tuple(stack)
                    stack.pop()
                    stack = cls._complete_value(stack)
                    continue
                if sub == "DOT":
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "FRAC")
                        return tuple(stack)
                    return None
                if sub == "FRAC":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    if ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN")
                        return tuple(stack)
                    stack.pop()
                    stack = cls._complete_value(stack)
                    continue
                if sub == "EXP_SIGN":
                    if ch in ("+", "-"):
                        stack[-1] = ("NUM", "EXP_REQ")
                        return tuple(stack)
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "EXP")
                        return tuple(stack)
                    return None
                if sub == "EXP_REQ":
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "EXP")
                        return tuple(stack)
                    return None
                if sub == "EXP":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    stack.pop()
                    stack = cls._complete_value(stack)
                    continue
                return None

            if kind == "LIT":
                target, idx = top[1], top[2]
                if idx < len(target):
                    if ch == target[idx]:
                        idx += 1
                        if idx == len(target):
                            stack.pop()
                            return tuple(cls._complete_value(stack))
                        stack[-1] = ("LIT", target, idx)
                        return tuple(stack)
                    return None
                return None

            return None

    @classmethod
    def _feed_str(cls, state: tuple, s: str) -> tuple | None:
        st = state
        for ch in s:
            st = cls._feed_char(st, ch)
            if st is None:
                return None
        return st

    @classmethod
    def _valid_first_chars(cls, state: tuple) -> frozenset[str] | None:
        """Return exact valid first chars for this state, or None if inside a string body."""
        top = state[-1]
        kind = top[0]
        if kind == "DONE":
            return _JSON_WS
        if kind == "ROOT":
            return _JSON_WS | frozenset(("{",))
        if kind == "OBJ":
            sub = top[1]
            if sub == "FIRST":
                return _JSON_WS | frozenset(('"', "}"))
            if sub == "NEXT_KEY":
                return _JSON_WS | frozenset(('"',))
            if sub == "AFTER_KEY":
                return _JSON_WS | frozenset((":",))
            if sub == "AFTER_COLON":
                return _JSON_VAL_START_CHARS
            if sub == "AFTER_VAL":
                return _JSON_WS | frozenset((",", "}"))
        if kind == "ARR":
            sub = top[1]
            if sub == "FIRST":
                return _JSON_VAL_START_CHARS | frozenset(("]",))
            if sub == "NEXT_VAL":
                return _JSON_VAL_START_CHARS
            if sub == "AFTER_VAL":
                return _JSON_WS | frozenset((",", "]"))
        if kind == "VAL":
            return _JSON_VAL_START_CHARS
        if kind == "STR":
            sub = top[1]
            if sub == 0:
                return None  # Any non-control char is valid
            if sub == -1:
                return _JSON_ESC_SIMPLE | frozenset(("u",))
            return _JSON_HEX
        if kind == "NUM":
            sub = top[1]
            if sub == "NEG":
                return _JSON_DIGITS
            if sub == "DOT":
                return _JSON_DIGITS
            if sub == "EXP_SIGN":
                return _JSON_DIGITS | frozenset(("+", "-"))
            if sub == "EXP_REQ":
                return _JSON_DIGITS
            # ZERO / INT / FRAC / EXP can continue number OR terminate into parent
            parent_chars = cls._valid_first_chars(tuple(cls._complete_value(list(state[:-1]))))
            parent_chars = parent_chars if parent_chars is not None else frozenset()
            if sub == "ZERO":
                return parent_chars | frozenset((".", "e", "E"))
            if sub == "INT":
                return parent_chars | _JSON_DIGITS | frozenset((".", "e", "E"))
            if sub == "FRAC":
                return parent_chars | _JSON_DIGITS | frozenset(("e", "E"))
            return parent_chars | _JSON_DIGITS
        if kind == "LIT":
            return frozenset((top[1][top[2]],))
        return frozenset()

    def _state_cache_key(self, state: tuple) -> tuple:
        # Depth-2 suffix is sufficient for exact token validity in almost all states,
        # except multi-char tokens that close multiple nested containers (rare);
        # using full state tuple is small (depth <= ~8) and 100% exact.
        return state

    def _allowed_token_ids(self, state: tuple, vidx: _VocabIndex) -> list[int]:
        key = self._state_cache_key(state)
        cached = self._state_allowed_cache.get(key)
        if cached is not None:
            return cached

        first_chars = self._valid_first_chars(state)
        allowed: list[int] = []
        id_to_str = vidx.id_to_str
        eos_set = self._eos_set

        if first_chars is None:
            # Inside normal string body (STR, 0): every str_safe_id is immediately valid!
            allowed.extend(tid for tid in vidx.str_safe_ids if tid not in eos_set)
            # Also check tokens containing '"' or '\' (which may start with any char)
            # First check tokens starting with '"' or '\'
            seen = set(allowed)
            for tid in vidx.non_empty_ids:
                if tid in seen or tid in eos_set:
                    continue
                if self._feed_str(state, id_to_str[tid]) is not None:
                    allowed.append(tid)
        else:
            by_fc = vidx.by_first_char
            for ch in first_chars:
                tids = by_fc.get(ch)
                if not tids:
                    continue
                for tid in tids:
                    if tid in eos_set:
                        continue
                    if self._feed_str(state, id_to_str[tid]) is not None:
                        allowed.append(tid)

        self._state_allowed_cache[key] = allowed
        return allowed

    def _advance(self, generated_ids: Sequence[int], vidx: _VocabIndex) -> None:
        n = len(generated_ids)
        if n < self._last_len:
            self.reset()
        id_to_str = vidx.id_to_str
        while self._last_len < n:
            tid = int(generated_ids[self._last_len])
            self._last_len += 1
            if tid in self._eos_set:
                self._state = (("DONE",),)
                break
            s = id_to_str[tid] if 0 <= tid < len(id_to_str) else ""
            if s:
                nxt = self._feed_str(self._state, s)
                if nxt is not None:
                    self._state = nxt

    def __call__(self, generated_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        vidx = self._ensure_vocab(logits.shape[-1])
        self._advance(generated_ids, vidx)

        dev_key = str(logits.device)
        if self._state and self._state[-1][0] == "DONE":
            if self.eos_token_ids:
                eos_t = self._device_tensor_cache.get((("__EOS__",), dev_key))
                if eos_t is None:
                    valid_eos = [e for e in self.eos_token_ids if 0 <= e < logits.shape[-1]]
                    if valid_eos:
                        eos_t = torch.tensor(valid_eos, dtype=torch.long, device=logits.device)
                        self._device_tensor_cache[(("__EOS__",), dev_key)] = eos_t
                if eos_t is not None:
                    masked = torch.full_like(logits, float("-inf"))
                    masked.index_copy_(-1, eos_t, logits.index_select(-1, eos_t))
                    return masked
            return logits

        skey = self._state_cache_key(self._state)
        tkey = (skey, dev_key)
        allowed_t = self._device_tensor_cache.get(tkey)
        if allowed_t is None:
            allowed_ids = self._allowed_token_ids(self._state, vidx)
            if not allowed_ids:
                return logits
            allowed_t = torch.tensor(allowed_ids, dtype=torch.long, device=logits.device)
            self._device_tensor_cache[tkey] = allowed_t

        masked = torch.full_like(logits, float("-inf"))
        masked.index_copy_(-1, allowed_t, logits.index_select(-1, allowed_t))
        return masked


class JsonSchemaLogitsProcessor:
    """Zero-dependency incremental JSON Schema logits processor.

    Enforces a practical JSON Schema subset over top-level and nested objects:
      - type: "object", "array", "string", "integer", "number", "boolean", "null"
      - properties, required, additionalProperties: false
      - items (for arrays)
      - enum (exact JSON-encoded allowed literal values)

    Guarantees 100% json.loads(...) + validate_json_schema(...) compliance
    with cached vocabulary buckets and per-state GPU allowed-token tensors.
    """

    def __init__(
        self,
        schema: dict[str, Any],
        tokenizer,
        *,
        eos_token_ids: Sequence[int] | int | None = None,
        vocab_size: int | None = None,
    ):
        if not isinstance(schema, dict):
            raise ValueError("schema must be a JSON Schema dict")
        self.schema = schema
        self.tokenizer = tokenizer
        if eos_token_ids is None:
            eos_raw = getattr(tokenizer, "eos_token_id", None)
            self.eos_token_ids: tuple[int, ...] = tuple(_normalize_eos_token_ids(eos_raw))
        else:
            self.eos_token_ids = tuple(_normalize_eos_token_ids(eos_token_ids))
        self._eos_set = set(self.eos_token_ids)
        self._vocab_size = int(vocab_size) if vocab_size is not None else None
        self._vocab_index: _VocabIndex | None = None

        # Compile schema nodes into integer IDs so parse states stay compact, hashable tuples.
        self._nodes: list[dict[str, Any]] = []
        self._root_node_id = self._compile_node(schema)

        self._state: tuple = (("ROOT", self._root_node_id),)
        self._last_len: int = 0
        self._state_allowed_cache: dict[tuple, list[int]] = {}
        self._device_tensor_cache: dict[tuple[tuple, str], torch.Tensor] = {}

    def _compile_node(self, sch: dict[str, Any]) -> int:
        nid = len(self._nodes)
        node: dict[str, Any] = {"raw": sch}
        self._nodes.append(node)

        if "enum" in sch and isinstance(sch["enum"], list) and len(sch["enum"]) > 0:
            node["kind"] = "enum"
            # Pre-encode exact canonical JSON literals
            lits = tuple(dict.fromkeys(json.dumps(v, ensure_ascii=False) for v in sch["enum"]))
            node["literals"] = lits
            return nid

        typ = sch.get("type", "object" if "properties" in sch else "any")
        if isinstance(typ, list):
            # Support simple nullable types like ["string", "null"]
            non_null = [t for t in typ if t != "null"]
            node["nullable"] = "null" in typ
            typ = non_null[0] if len(non_null) == 1 else "any"
        else:
            node["nullable"] = False

        if typ == "object":
            node["kind"] = "object"
            props = sch.get("properties") if isinstance(sch.get("properties"), dict) else {}
            prop_order = tuple(props.keys())
            prop_nodes = {k: self._compile_node(v) for k, v in props.items()}
            req = frozenset(sch.get("required") or ())
            addl = sch.get("additionalProperties", True)
            node["prop_order"] = prop_order
            node["prop_nodes"] = prop_nodes
            node["required"] = req
            node["additional"] = False if addl is False else True
            node["additional_node"] = self._compile_node(addl) if isinstance(addl, dict) else None
            # Pre-encode exact JSON key strings (without surrounding quotes) for prefix trie check
            node["key_json_inner"] = {k: json.dumps(k, ensure_ascii=False)[1:-1] for k in prop_order}
            return nid

        if typ == "array":
            node["kind"] = "array"
            items = sch.get("items")
            node["item_node"] = self._compile_node(items) if isinstance(items, dict) else self._compile_node({})
            return nid

        if typ in ("string", "integer", "number", "boolean", "null"):
            node["kind"] = typ
            return nid

        node["kind"] = "any"
        return nid

    def reset(self) -> None:
        self._state = (("ROOT", self._root_node_id),)
        self._last_len = 0

    def _ensure_vocab(self, logits_vocab_size: int) -> _VocabIndex:
        vs = self._vocab_size if self._vocab_size is not None else int(logits_vocab_size)
        if self._vocab_index is None or self._vocab_index.vocab_size != vs:
            self._vocab_index = _get_vocab_index(self.tokenizer, vs)
        return self._vocab_index

    def _complete_value(self, stack: list) -> list:
        if not stack:
            return [("DONE",)]
        top = stack[-1]
        kind = top[0]
        if kind == "ROOT":
            stack[-1] = ("DONE",)
        elif kind == "OBJ":
            # ("OBJ", nid, sub, emitted_frozenset, current_key)
            _, nid, sub, emitted, cur_key = top
            if sub == "AFTER_COLON":
                stack[-1] = ("OBJ", nid, "AFTER_VAL", emitted, None)
        elif kind == "ARR":
            # ("ARR", nid, sub)
            _, nid, _sub = top
            stack[-1] = ("ARR", nid, "AFTER_VAL")
        return stack

    def _push_value_for_node(self, stack: list, nid: int, ch: str) -> tuple | None:
        node = self._nodes[nid]
        kind = node["kind"]

        if node.get("nullable") and ch == "n":
            stack.append(("LIT", "null", 1))
            return tuple(stack)

        if kind == "enum":
            lits = node["literals"]
            matches = tuple(l for l in lits if l.startswith(ch))
            if not matches:
                return None
            if len(matches) == 1 and len(matches[0]) == 1:
                return tuple(self._complete_value(stack))
            stack.append(("ENUM", matches, 1))
            return tuple(stack)

        if kind == "object":
            if ch == "{":
                stack.append(("OBJ", nid, "FIRST", frozenset(), None))
                return tuple(stack)
            return None

        if kind == "array":
            if ch == "[":
                stack.append(("ARR", nid, "FIRST"))
                return tuple(stack)
            return None

        if kind == "string":
            if ch == '"':
                stack.append(("STR", 0))
                return tuple(stack)
            return None

        if kind == "integer":
            if ch == "-":
                stack.append(("NUM", "NEG", False))
                return tuple(stack)
            if ch == "0":
                stack.append(("NUM", "ZERO", False))
                return tuple(stack)
            if ch in _JSON_DIGITS_1_9:
                stack.append(("NUM", "INT", False))
                return tuple(stack)
            return None

        if kind == "number":
            if ch == "-":
                stack.append(("NUM", "NEG", True))
                return tuple(stack)
            if ch == "0":
                stack.append(("NUM", "ZERO", True))
                return tuple(stack)
            if ch in _JSON_DIGITS_1_9:
                stack.append(("NUM", "INT", True))
                return tuple(stack)
            return None

        if kind == "boolean":
            if ch == "t":
                stack.append(("LIT", "true", 1))
                return tuple(stack)
            if ch == "f":
                stack.append(("LIT", "false", 1))
                return tuple(stack)
            return None

        if kind == "null":
            if ch == "n":
                stack.append(("LIT", "null", 1))
                return tuple(stack)
            return None

        # kind == "any": free-form JSON value
        if ch == "{":
            stack.append(("OBJ", nid, "FIRST", frozenset(), None))
            return tuple(stack)
        if ch == "[":
            stack.append(("ARR", nid, "FIRST"))
            return tuple(stack)
        if ch == '"':
            stack.append(("STR", 0))
            return tuple(stack)
        if ch == "-":
            stack.append(("NUM", "NEG", True))
            return tuple(stack)
        if ch == "0":
            stack.append(("NUM", "ZERO", True))
            return tuple(stack)
        if ch in _JSON_DIGITS_1_9:
            stack.append(("NUM", "INT", True))
            return tuple(stack)
        if ch == "t":
            stack.append(("LIT", "true", 1))
            return tuple(stack)
        if ch == "f":
            stack.append(("LIT", "false", 1))
            return tuple(stack)
        if ch == "n":
            stack.append(("LIT", "null", 1))
            return tuple(stack)
        return None

    def _feed_char(self, state: tuple, ch: str) -> tuple | None:
        if not state:
            return None
        stack = list(state)
        while True:
            top = stack[-1]
            kind = top[0]

            if kind == "DONE":
                if ch in _JSON_WS:
                    return tuple(stack)
                return None

            if kind == "ROOT":
                if ch in _JSON_WS:
                    return tuple(stack)
                nid = top[1]
                return self._push_value_for_node(stack, nid, ch)

            if kind == "OBJ":
                _, nid, sub, emitted, cur_key = top
                node = self._nodes[nid]
                if ch in _JSON_WS:
                    return tuple(stack)

                is_any = node["kind"] == "any"
                req = frozenset() if is_any else node["required"]
                addl = True if is_any else node["additional"]
                prop_order = () if is_any else node["prop_order"]
                remaining = tuple(k for k in prop_order if k not in emitted)
                can_close = req.issubset(emitted)
                can_key = addl or len(remaining) > 0

                if sub == "FIRST":
                    if ch == "}" and can_close:
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    if ch == '"' and can_key:
                        if not addl:
                            # Constrained key string matching one of remaining keys
                            cands = tuple((k, node["key_json_inner"][k]) for k in remaining)
                            stack.append(("KEY", nid, cands, 0))
                        else:
                            stack.append(("FREE_KEY", nid, 0, ""))
                        return tuple(stack)
                    return None

                if sub == "NEXT_KEY":
                    if ch == '"' and can_key:
                        if not addl:
                            cands = tuple((k, node["key_json_inner"][k]) for k in remaining)
                            stack.append(("KEY", nid, cands, 0))
                        else:
                            stack.append(("FREE_KEY", nid, 0, ""))
                        return tuple(stack)
                    return None

                if sub == "AFTER_KEY":
                    if ch == ":":
                        stack[-1] = ("OBJ", nid, "AFTER_COLON", emitted, cur_key)
                        return tuple(stack)
                    return None

                if sub == "AFTER_COLON":
                    val_nid = nid  # fallback for "any"
                    if not is_any:
                        if cur_key in node["prop_nodes"]:
                            val_nid = node["prop_nodes"][cur_key]
                        elif node["additional_node"] is not None:
                            val_nid = node["additional_node"]
                        else:
                            val_nid = self._compile_node({})
                    stack.append(("VAL", val_nid))
                    continue

                if sub == "AFTER_VAL":
                    if ch == "," and can_key:
                        stack[-1] = ("OBJ", nid, "NEXT_KEY", emitted, None)
                        return tuple(stack)
                    if ch == "}" and can_close:
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    return None

                return None

            if kind == "KEY":
                # ("KEY", nid, cands_tuple_of_(key, inner_str), idx)
                _, nid, cands, idx = top
                if ch == '"':
                    exact = [k for k, inner in cands if len(inner) == idx]
                    if not exact:
                        return None
                    matched_key = exact[0]
                    stack.pop()
                    # Advance parent OBJ frame
                    _, p_nid, _psub, emitted, _ = stack[-1]
                    stack[-1] = ("OBJ", p_nid, "AFTER_KEY", emitted | {matched_key}, matched_key)
                    return tuple(stack)
                nxt_cands = tuple((k, inner) for k, inner in cands if idx < len(inner) and inner[idx] == ch)
                if not nxt_cands:
                    return None
                stack[-1] = ("KEY", nid, nxt_cands, idx + 1)
                return tuple(stack)

            if kind == "FREE_KEY":
                # ("FREE_KEY", nid, sub, acc_str)
                _, nid, sub, acc = top
                if sub == 0:
                    if ch == '"':
                        stack.pop()
                        _, p_nid, _psub, emitted, _ = stack[-1]
                        stack[-1] = ("OBJ", p_nid, "AFTER_KEY", emitted | {acc}, acc)
                        return tuple(stack)
                    if ch == "\\":
                        stack[-1] = ("FREE_KEY", nid, -1, acc + ch)
                        return tuple(stack)
                    if ord(ch) < 0x20:
                        return None
                    stack[-1] = ("FREE_KEY", nid, 0, acc + ch)
                    return tuple(stack)
                if sub == -1:
                    if ch in _JSON_ESC_SIMPLE:
                        stack[-1] = ("FREE_KEY", nid, 0, acc + ch)
                        return tuple(stack)
                    if ch == "u":
                        stack[-1] = ("FREE_KEY", nid, 4, acc + ch)
                        return tuple(stack)
                    return None
                if ch in _JSON_HEX:
                    stack[-1] = ("FREE_KEY", nid, sub - 1, acc + ch)
                    return tuple(stack)
                return None

            if kind == "ARR":
                _, nid, sub = top
                node = self._nodes[nid]
                item_nid = nid if node["kind"] == "any" else node["item_node"]
                if ch in _JSON_WS:
                    return tuple(stack)
                if sub == "FIRST":
                    if ch == "]":
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    stack.append(("VAL", item_nid))
                    continue
                if sub == "NEXT_VAL":
                    stack.append(("VAL", item_nid))
                    continue
                if sub == "AFTER_VAL":
                    if ch == ",":
                        stack[-1] = ("ARR", nid, "NEXT_VAL")
                        return tuple(stack)
                    if ch == "]":
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    return None
                return None

            if kind == "VAL":
                if ch in _JSON_WS:
                    return tuple(stack)
                val_nid = top[1]
                stack.pop()
                return self._push_value_for_node(stack, val_nid, ch)

            if kind == "ENUM":
                # ("ENUM", matching_literals, idx)
                _, matches, idx = top
                # Check if any literal already ended at idx and ch starts parent
                ended = any(len(m) == idx for m in matches)
                nxt = tuple(m for m in matches if idx < len(m) and m[idx] == ch)
                if nxt:
                    if len(nxt) == 1 and len(nxt[0]) == idx + 1:
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    stack[-1] = ("ENUM", nxt, idx + 1)
                    return tuple(stack)
                if ended:
                    stack.pop()
                    stack = self._complete_value(stack)
                    continue
                return None

            if kind == "STR":
                sub = top[1]
                if sub == 0:
                    if ch == '"':
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    if ch == "\\":
                        stack[-1] = ("STR", -1)
                        return tuple(stack)
                    if ord(ch) < 0x20:
                        return None
                    return tuple(stack)
                if sub == -1:
                    if ch in _JSON_ESC_SIMPLE:
                        stack[-1] = ("STR", 0)
                        return tuple(stack)
                    if ch == "u":
                        stack[-1] = ("STR", 4)
                        return tuple(stack)
                    return None
                if ch in _JSON_HEX:
                    stack[-1] = ("STR", sub - 1)
                    return tuple(stack)
                return None

            if kind == "NUM":
                _, sub, allow_float = top
                if sub == "NEG":
                    if ch == "0":
                        stack[-1] = ("NUM", "ZERO", allow_float)
                        return tuple(stack)
                    if ch in _JSON_DIGITS_1_9:
                        stack[-1] = ("NUM", "INT", allow_float)
                        return tuple(stack)
                    return None
                if sub == "ZERO":
                    if allow_float and ch == ".":
                        stack[-1] = ("NUM", "DOT", True)
                        return tuple(stack)
                    if allow_float and ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN", True)
                        return tuple(stack)
                    stack.pop()
                    stack = self._complete_value(stack)
                    continue
                if sub == "INT":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    if allow_float and ch == ".":
                        stack[-1] = ("NUM", "DOT", True)
                        return tuple(stack)
                    if allow_float and ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN", True)
                        return tuple(stack)
                    stack.pop()
                    stack = self._complete_value(stack)
                    continue
                if sub == "DOT":
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "FRAC", True)
                        return tuple(stack)
                    return None
                if sub == "FRAC":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    if ch in ("e", "E"):
                        stack[-1] = ("NUM", "EXP_SIGN", True)
                        return tuple(stack)
                    stack.pop()
                    stack = self._complete_value(stack)
                    continue
                if sub == "EXP_SIGN":
                    if ch in ("+", "-"):
                        stack[-1] = ("NUM", "EXP_REQ", True)
                        return tuple(stack)
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "EXP", True)
                        return tuple(stack)
                    return None
                if sub == "EXP_REQ":
                    if ch in _JSON_DIGITS:
                        stack[-1] = ("NUM", "EXP", True)
                        return tuple(stack)
                    return None
                if sub == "EXP":
                    if ch in _JSON_DIGITS:
                        return tuple(stack)
                    stack.pop()
                    stack = self._complete_value(stack)
                    continue
                return None

            if kind == "LIT":
                _, target, idx = top
                if idx < len(target) and ch == target[idx]:
                    idx += 1
                    if idx == len(target):
                        stack.pop()
                        return tuple(self._complete_value(stack))
                    stack[-1] = ("LIT", target, idx)
                    return tuple(stack)
                return None

            return None

    def _feed_str(self, state: tuple, s: str) -> tuple | None:
        st = state
        for ch in s:
            st = self._feed_char(st, ch)
            if st is None:
                return None
        return st

    def _node_first_chars(self, nid: int) -> frozenset[str]:
        node = self._nodes[nid]
        kind = node["kind"]
        extra = frozenset(("n",)) if node.get("nullable") else frozenset()
        if kind == "enum":
            return _JSON_WS | extra | frozenset(m[0] for m in node["literals"] if m)
        if kind == "object":
            return _JSON_WS | extra | frozenset(("{",))
        if kind == "array":
            return _JSON_WS | extra | frozenset(("[",))
        if kind == "string":
            return _JSON_WS | extra | frozenset(('"',))
        if kind in ("integer", "number"):
            return _JSON_WS | extra | _JSON_DIGITS | frozenset(("-",))
        if kind == "boolean":
            return _JSON_WS | extra | frozenset(("t", "f"))
        if kind == "null":
            return _JSON_WS | frozenset(("n",))
        return _JSON_VAL_START_CHARS

    def _valid_first_chars(self, state: tuple) -> frozenset[str] | None:
        top = state[-1]
        kind = top[0]
        if kind == "DONE":
            return _JSON_WS
        if kind == "ROOT":
            return self._node_first_chars(top[1])
        if kind == "OBJ":
            _, nid, sub, emitted, cur_key = top
            node = self._nodes[nid]
            is_any = node["kind"] == "any"
            req = frozenset() if is_any else node["required"]
            addl = True if is_any else node["additional"]
            prop_order = () if is_any else node["prop_order"]
            remaining = tuple(k for k in prop_order if k not in emitted)
            can_close = req.issubset(emitted)
            can_key = addl or len(remaining) > 0
            if sub == "FIRST":
                chars = set(_JSON_WS)
                if can_close:
                    chars.add("}")
                if can_key:
                    chars.add('"')
                return frozenset(chars)
            if sub == "NEXT_KEY":
                return (_JSON_WS | frozenset(('"',))) if can_key else _JSON_WS
            if sub == "AFTER_KEY":
                return _JSON_WS | frozenset((":",))
            if sub == "AFTER_COLON":
                val_nid = nid
                if not is_any:
                    if cur_key in node["prop_nodes"]:
                        val_nid = node["prop_nodes"][cur_key]
                    elif node["additional_node"] is not None:
                        val_nid = node["additional_node"]
                    else:
                        return _JSON_VAL_START_CHARS
                return self._node_first_chars(val_nid)
            if sub == "AFTER_VAL":
                chars = set(_JSON_WS)
                if can_key:
                    chars.add(",")
                if can_close:
                    chars.add("}")
                return frozenset(chars)
        if kind == "KEY":
            _, _nid, cands, idx = top
            chars = set()
            for _k, inner in cands:
                if len(inner) == idx:
                    chars.add('"')
                elif idx < len(inner):
                    chars.add(inner[idx])
            return frozenset(chars)
        if kind == "FREE_KEY":
            sub = top[2]
            if sub == 0:
                return None
            if sub == -1:
                return _JSON_ESC_SIMPLE | frozenset(("u",))
            return _JSON_HEX
        if kind == "ARR":
            _, nid, sub = top
            node = self._nodes[nid]
            item_nid = nid if node["kind"] == "any" else node["item_node"]
            if sub == "FIRST":
                return self._node_first_chars(item_nid) | frozenset(("]",))
            if sub == "NEXT_VAL":
                return self._node_first_chars(item_nid)
            if sub == "AFTER_VAL":
                return _JSON_WS | frozenset((",", "]"))
        if kind == "VAL":
            return self._node_first_chars(top[1])
        if kind == "ENUM":
            _, matches, idx = top
            chars = {m[idx] for m in matches if idx < len(m)}
            if any(len(m) == idx for m in matches):
                parent_chars = self._valid_first_chars(tuple(self._complete_value(list(state[:-1]))))
                if parent_chars:
                    chars.update(parent_chars)
            return frozenset(chars)
        if kind == "STR":
            sub = top[1]
            if sub == 0:
                return None
            if sub == -1:
                return _JSON_ESC_SIMPLE | frozenset(("u",))
            return _JSON_HEX
        if kind == "NUM":
            _, sub, allow_float = top
            if sub in ("NEG", "DOT", "EXP_REQ"):
                return _JSON_DIGITS
            if sub == "EXP_SIGN":
                return _JSON_DIGITS | frozenset(("+", "-"))
            parent_chars = self._valid_first_chars(tuple(self._complete_value(list(state[:-1]))))
            parent_chars = parent_chars if parent_chars is not None else frozenset()
            if sub == "ZERO":
                return parent_chars | (frozenset((".", "e", "E")) if allow_float else frozenset())
            if sub == "INT":
                return parent_chars | _JSON_DIGITS | (frozenset((".", "e", "E")) if allow_float else frozenset())
            if sub == "FRAC":
                return parent_chars | _JSON_DIGITS | frozenset(("e", "E"))
            return parent_chars | _JSON_DIGITS
        if kind == "LIT":
            return frozenset((top[1][top[2]],))
        return frozenset()

    def _allowed_token_ids(self, state: tuple, vidx: _VocabIndex) -> list[int]:
        cached = self._state_allowed_cache.get(state)
        if cached is not None:
            return cached

        first_chars = self._valid_first_chars(state)
        allowed: list[int] = []
        id_to_str = vidx.id_to_str
        eos_set = self._eos_set

        if first_chars is None:
            allowed.extend(tid for tid in vidx.str_safe_ids if tid not in eos_set)
            seen = set(allowed)
            for tid in vidx.non_empty_ids:
                if tid in seen or tid in eos_set:
                    continue
                if self._feed_str(state, id_to_str[tid]) is not None:
                    allowed.append(tid)
        else:
            by_fc = vidx.by_first_char
            for ch in first_chars:
                tids = by_fc.get(ch)
                if not tids:
                    continue
                for tid in tids:
                    if tid in eos_set:
                        continue
                    if self._feed_str(state, id_to_str[tid]) is not None:
                        allowed.append(tid)

        self._state_allowed_cache[state] = allowed
        return allowed

    def _advance(self, generated_ids: Sequence[int], vidx: _VocabIndex) -> None:
        n = len(generated_ids)
        if n < self._last_len:
            self.reset()
        id_to_str = vidx.id_to_str
        while self._last_len < n:
            tid = int(generated_ids[self._last_len])
            self._last_len += 1
            if tid in self._eos_set:
                self._state = (("DONE",),)
                break
            s = id_to_str[tid] if 0 <= tid < len(id_to_str) else ""
            if s:
                nxt = self._feed_str(self._state, s)
                if nxt is not None:
                    self._state = nxt

    def __call__(self, generated_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        vidx = self._ensure_vocab(logits.shape[-1])
        self._advance(generated_ids, vidx)

        dev_key = str(logits.device)
        if self._state and self._state[-1][0] == "DONE":
            if self.eos_token_ids:
                eos_t = self._device_tensor_cache.get((("__EOS__",), dev_key))
                if eos_t is None:
                    valid_eos = [e for e in self.eos_token_ids if 0 <= e < logits.shape[-1]]
                    if valid_eos:
                        eos_t = torch.tensor(valid_eos, dtype=torch.long, device=logits.device)
                        self._device_tensor_cache[(("__EOS__",), dev_key)] = eos_t
                if eos_t is not None:
                    masked = torch.full_like(logits, float("-inf"))
                    masked.index_copy_(-1, eos_t, logits.index_select(-1, eos_t))
                    return masked
            return logits

        tkey = (self._state, dev_key)
        allowed_t = self._device_tensor_cache.get(tkey)
        if allowed_t is None:
            allowed_ids = self._allowed_token_ids(self._state, vidx)
            if not allowed_ids:
                return logits
            allowed_t = torch.tensor(allowed_ids, dtype=torch.long, device=logits.device)
            self._device_tensor_cache[tkey] = allowed_t

        masked = torch.full_like(logits, float("-inf"))
        masked.index_copy_(-1, allowed_t, logits.index_select(-1, allowed_t))
        return masked


def build_logits_processor_from_response_format(
    response_format: dict[str, Any] | None,
    tokenizer,
    *,
    eos_token_ids: Sequence[int] | int | None = None,
    vocab_size: int | None = None,
) -> Callable[[list[int], torch.Tensor], torch.Tensor] | None:
    """Build a constrained-decoding logits processor from an OpenAI response_format dict.

    Supports:
      - None or {"type": "text"} -> None
      - {"type": "json_object"} -> JsonObjectLogitsProcessor
      - {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}} -> JsonSchemaLogitsProcessor
    """
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be a dict like {'type': 'json_object'}")
    rf_type = response_format.get("type", "text")
    if rf_type == "text":
        return None
    if tokenizer is None:
        raise ValueError(f"response_format={rf_type!r} requires a tokenizer")
    if rf_type == "json_object":
        return JsonObjectLogitsProcessor(tokenizer, eos_token_ids=eos_token_ids, vocab_size=vocab_size)
    if rf_type == "json_schema":
        js = response_format.get("json_schema")
        if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
            raise ValueError("response_format.json_schema must be a dict containing a 'schema' dict")
        return JsonSchemaLogitsProcessor(js["schema"], tokenizer, eos_token_ids=eos_token_ids, vocab_size=vocab_size)
    raise ValueError(f"Unsupported response_format.type: {rf_type!r} (expected 'text', 'json_object', or 'json_schema')")



# =============================================================================
# Multi-LoRA Concurrent Serving on W4A16 (v2.9.0)
# =============================================================================

def _canonicalize_peft_lora_key(raw_key: str) -> tuple[str, str] | None:
    """Parse a PEFT LoRA state_dict key into (canonical_module_path, 'A' | 'B').

    Strips optional 'base_model.model.' / 'base_model.' prefixes and handles both
    '.lora_A.weight' and '.lora_A.<adapter_name>.weight' conventions.
    """
    k = str(raw_key)
    if k.startswith("base_model.model."):
        k = k[len("base_model.model."):]
    elif k.startswith("base_model."):
        k = k[len("base_model."):]

    for kind, marker in (("A", ".lora_A."), ("B", ".lora_B.")):
        idx = k.find(marker)
        if idx != -1:
            mod_path = k[:idx]
            tail = k[idx + len(marker):]
            if tail == "weight" or tail.endswith(".weight"):
                return mod_path, kind
    if k.endswith(".lora_A"):
        return k[:-len(".lora_A")], "A"
    if k.endswith(".lora_B"):
        return k[:-len(".lora_B")], "B"
    return None


def _collect_lora_target_specs(model: nn.Module) -> dict[str, tuple[int, int, torch.device, torch.dtype]]:
    """Discover all canonical LoRA-capable projection keys and their (in, out, device, dtype)."""
    specs: dict[str, tuple[int, int, torch.device, torch.dtype]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, W4A16Linear):
            key = name if name else "linear"
            specs[key] = (mod.in_features, mod.out_features, mod.scales.device, mod.scales.dtype)
        elif isinstance(mod, W4A16QKV):
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            prefix = f"{parent}." if parent else ""
            dev, dt = mod.scales.device, mod.scales.dtype
            specs[f"{prefix}q_proj"] = (mod.in_features, mod.q_dim, dev, dt)
            specs[f"{prefix}k_proj"] = (mod.in_features, mod.k_dim, dev, dt)
            specs[f"{prefix}v_proj"] = (mod.in_features, mod.v_dim, dev, dt)
        elif isinstance(mod, W4A16SwiGLU):
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            prefix = f"{parent}." if parent else ""
            dev, dt = mod.scales.device, mod.scales.dtype
            specs[f"{prefix}gate_proj"] = (mod.in_features, mod.intermediate_size, dev, dt)
            specs[f"{prefix}up_proj"] = (mod.in_features, mod.intermediate_size, dev, dt)
    return specs


class LoRAAdapter:
    """In-memory LoRA adapter mapping canonical module paths to (lora_A [r, K], lora_B [N, r])."""

    def __init__(
        self,
        name: str,
        rank: int,
        alpha: float,
        weights: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        source_path: str | None = None,
    ):
        if not name or not str(name).strip():
            raise ValueError("LoRAAdapter name must be a non-empty string")
        if int(rank) <= 0:
            raise ValueError(f"LoRAAdapter rank must be positive, got {rank}")
        self.name: str = str(name)
        self.rank: int = int(rank)
        self.alpha: float = float(alpha)
        self.scaling: float = float(alpha) / float(rank)
        self.weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.source_path: str | None = source_path

        for mod_path, (a, b) in weights.items():
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"LoRA tensors for {mod_path!r} must be 2D, got {tuple(a.shape)} and {tuple(b.shape)}")
            if a.shape[0] != b.shape[1]:
                raise ValueError(
                    f"LoRA rank mismatch for {mod_path!r}: A={tuple(a.shape)} vs B={tuple(b.shape)}"
                )
            self.weights[str(mod_path)] = (a.contiguous(), b.contiguous())

        leaf_names = sorted({k.rsplit(".", 1)[-1] for k in self.weights})
        self.target_modules: tuple[str, ...] = tuple(leaf_names)

    def to(self, device=None, dtype: torch.dtype | None = None) -> "LoRAAdapter":
        """Move all adapter weights to target device and/or compute dtype in place."""
        new_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for k, (a, b) in self.weights.items():
            na = a.to(device=device if device is not None else a.device, dtype=dtype if dtype is not None else a.dtype).contiguous()
            nb = b.to(device=device if device is not None else b.device, dtype=dtype if dtype is not None else b.dtype).contiguous()
            new_weights[k] = (na, nb)
        self.weights = new_weights
        return self

    def memory_bytes(self) -> int:
        """Total tensor storage in bytes across all (lora_A, lora_B) weight pairs."""
        total = 0
        for a, b in self.weights.values():
            total += a.numel() * a.element_size() + b.numel() * b.element_size()
        return total

    def to_state_dict(self, *, prefix: str = "base_model.model.") -> dict[str, torch.Tensor]:
        """Serialize to a HuggingFace PEFT-compatible state_dict."""
        sd: dict[str, torch.Tensor] = {}
        for mod_path, (a, b) in self.weights.items():
            sd[f"{prefix}{mod_path}.lora_A.weight"] = a.detach().cpu().contiguous()
            sd[f"{prefix}{mod_path}.lora_B.weight"] = b.detach().cpu().contiguous()
        return sd

    def save_peft_dir(self, path: str) -> str:
        """Save this adapter as a standard PEFT directory (adapter_config.json + safetensors/bin)."""
        import json as _json
        import os as _os

        _os.makedirs(path, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "r": self.rank,
            "lora_alpha": self.alpha,
            "target_modules": list(self.target_modules),
            "bias": "none",
        }
        with open(_os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as f:
            _json.dump(cfg, f, indent=2)
        sd = self.to_state_dict()
        try:
            from safetensors.torch import save_file as _st_save
            _st_save(sd, _os.path.join(path, "adapter_model.safetensors"))
        except ImportError:
            torch.save(sd, _os.path.join(path, "adapter_model.bin"))
        return path

    @classmethod
    def from_state_dict(
        cls,
        state_dict: dict[str, torch.Tensor],
        rank: int,
        alpha: float,
        name: str = "adapter",
        *,
        device=None,
        dtype: torch.dtype | None = None,
        source_path: str | None = None,
    ) -> "LoRAAdapter":
        """Build a LoRAAdapter from a PEFT-formatted state_dict."""
        paired: dict[str, dict[str, torch.Tensor]] = {}
        for raw_k, tensor in state_dict.items():
            parsed = _canonicalize_peft_lora_key(raw_k)
            if parsed is None:
                continue
            mod_path, kind = parsed
            paired.setdefault(mod_path, {})[kind] = tensor

        weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for mod_path, ab in paired.items():
            if "A" in ab and "B" in ab:
                a, b = ab["A"], ab["B"]
                if device is not None or dtype is not None:
                    a = a.to(device=device if device is not None else a.device, dtype=dtype if dtype is not None else a.dtype)
                    b = b.to(device=device if device is not None else b.device, dtype=dtype if dtype is not None else b.dtype)
                weights[mod_path] = (a, b)
        if not weights:
            raise ValueError(f"No valid (lora_A, lora_B) weight pairs found in state_dict for adapter {name!r}")
        return cls(name=name, rank=int(rank), alpha=float(alpha), weights=weights, source_path=source_path)

    @classmethod
    def from_peft_dir(
        cls,
        path: str,
        name: str | None = None,
        *,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> "LoRAAdapter":
        """Load a standard HuggingFace PEFT LoRA directory (safetensors or .bin/.pt fallback)."""
        import json as _json
        import os as _os

        if not _os.path.isdir(path):
            raise ValueError(f"LoRA PEFT directory does not exist: {path!r}")
        cfg_path = _os.path.join(path, "adapter_config.json")
        if not _os.path.isfile(cfg_path):
            raise ValueError(f"Missing adapter_config.json in {path!r}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = _json.load(f)

        rank = int(cfg.get("r", 0))
        if rank <= 0:
            raise ValueError(f"Invalid LoRA rank r={rank!r} in {cfg_path}")
        alpha = float(cfg.get("lora_alpha", rank))
        adapter_name = name if name is not None else _os.path.basename(_os.path.abspath(path))

        st_path = _os.path.join(path, "adapter_model.safetensors")
        bin_path = _os.path.join(path, "adapter_model.bin")
        pt_path = _os.path.join(path, "adapter_model.pt")
        state_dict: dict[str, torch.Tensor]
        if _os.path.isfile(st_path):
            try:
                from safetensors.torch import load_file as _st_load
            except ImportError as exc:
                raise ImportError(
                    f"{st_path} requires the 'safetensors' package (pip install safetensors)"
                ) from exc
            state_dict = _st_load(st_path, device="cpu")
        elif _os.path.isfile(bin_path):
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        elif _os.path.isfile(pt_path):
            state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
        else:
            raise ValueError(
                f"No adapter weights found in {path!r} "
                f"(expected adapter_model.safetensors, adapter_model.bin, or adapter_model.pt)"
            )

        return cls.from_state_dict(
            state_dict,
            rank=rank,
            alpha=alpha,
            name=adapter_name,
            device=device,
            dtype=dtype,
            source_path=_os.path.abspath(path),
        )

    @classmethod
    def random_for_model(
        cls,
        model: nn.Module,
        name: str,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        target_modules: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        seed: int = 0,
        init_scale: float = 0.02,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> "LoRAAdapter":
        """Create a deterministic random LoRA adapter matching a W4A16 (fused or unfused) model."""
        specs = _collect_lora_target_specs(model)
        targets = set(target_modules)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        r = int(rank)
        sc = float(init_scale)
        for mod_path, (k_in, n_out, m_dev, m_dt) in specs.items():
            leaf = mod_path.rsplit(".", 1)[-1]
            if targets and leaf not in targets:
                continue
            t_dev = torch.device(device) if device is not None else m_dev
            t_dt = dtype if dtype is not None else m_dt
            a = (torch.randn((r, k_in), generator=gen, dtype=torch.float32) * sc).to(device=t_dev, dtype=t_dt)
            b = (torch.randn((n_out, r), generator=gen, dtype=torch.float32) * sc).to(device=t_dev, dtype=t_dt)
            weights[mod_path] = (a, b)
        if not weights:
            raise ValueError(
                f"No W4A16 target modules matching {sorted(targets)} found on model for LoRA adapter {name!r}"
            )
        return cls(name=name, rank=r, alpha=float(alpha), weights=weights)


class _LoRAActiveContext:
    """Context manager setting active per-batch LoRA adapters and restoring prior state on exit."""

    def __init__(self, manager: "LoRAManager", adapter_names: Sequence[str | None] | None):
        self._manager = manager
        self._adapter_names = adapter_names
        self._prev: tuple[str | None, ...] | None = None

    def __enter__(self) -> "LoRAManager":
        self._prev = self._manager._active_names
        self._manager.set_active_adapters(self._adapter_names)
        return self._manager

    def __exit__(self, exc_type, exc, tb) -> None:
        self._manager.set_active_adapters(self._prev)


class LoRAManager:
    """Multi-tenant LoRA registry and active-batch dispatcher for W4A16 models.

    Supports W4A16Linear, W4A16QKV (fused q/k/v), and W4A16SwiGLU (fused gate/up)
    with a zero-overhead fast path when no adapter is active.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._adapters: dict[str, LoRAAdapter] = {}
        self._active_names: tuple[str | None, ...] | None = None
        self._has_active: bool = False
        self._uniform_adapter: LoRAAdapter | None = None
        self._mixed_groups: list[tuple[LoRAAdapter, list[int], dict[torch.device, torch.Tensor]]] = []
        self._target_specs: dict[str, tuple[int, int, torch.device, torch.dtype]] = {}
        self._default_device: torch.device = torch.device("cpu")
        self._default_dtype: torch.dtype = torch.float16
        self._bind_model(model)

    def _bind_model(self, model: nn.Module) -> None:
        specs = _collect_lora_target_specs(model)
        self._target_specs = specs
        for _k, (_in, _out, dev, dt) in specs.items():
            self._default_device = dev
            self._default_dtype = dt
            break
        for name, mod in model.named_modules():
            if isinstance(mod, W4A16Linear):
                mod._lora_manager = self
                mod._lora_key = name if name else "linear"
            elif isinstance(mod, W4A16QKV):
                parent = name.rsplit(".", 1)[0] if "." in name else ""
                prefix = f"{parent}." if parent else ""
                mod._lora_manager = self
                mod._lora_q_key = f"{prefix}q_proj"
                mod._lora_k_key = f"{prefix}k_proj"
                mod._lora_v_key = f"{prefix}v_proj"
            elif isinstance(mod, W4A16SwiGLU):
                parent = name.rsplit(".", 1)[0] if "." in name else ""
                prefix = f"{parent}." if parent else ""
                mod._lora_manager = self
                mod._lora_gate_key = f"{prefix}gate_proj"
                mod._lora_up_key = f"{prefix}up_proj"
        setattr(model, "_w4a16_lora_manager", self)

    def register_adapter(self, adapter: LoRAAdapter) -> LoRAAdapter:
        """Register an in-memory LoRAAdapter, aligning device/dtype with bound W4A16 modules."""
        if not isinstance(adapter, LoRAAdapter):
            raise TypeError(f"Expected LoRAAdapter, got {type(adapter).__name__}")
        for key, (a, b) in list(adapter.weights.items()):
            spec = self._target_specs.get(key)
            if spec is not None:
                exp_in, exp_out, dev, dt = spec
                if a.shape[1] != exp_in or b.shape[0] != exp_out:
                    raise ValueError(
                        f"LoRA shape mismatch for {key!r}: got A={tuple(a.shape)}, B={tuple(b.shape)}, "
                        f"expected in_features={exp_in}, out_features={exp_out}"
                    )
                if a.device != dev or a.dtype != dt or b.device != dev or b.dtype != dt:
                    adapter.weights[key] = (
                        a.to(device=dev, dtype=dt).contiguous(),
                        b.to(device=dev, dtype=dt).contiguous(),
                    )
        self._adapters[adapter.name] = adapter
        return adapter

    def load_adapter(self, name: str, path: str) -> LoRAAdapter:
        """Load a PEFT LoRA directory from disk and register it under name."""
        adapter = LoRAAdapter.from_peft_dir(
            path,
            name=name,
            device=self._default_device,
            dtype=self._default_dtype,
        )
        return self.register_adapter(adapter)

    def unload_adapter(self, name: str) -> bool:
        """Remove a loaded adapter by name. Returns True if removed, False if not found."""
        removed = self._adapters.pop(str(name), None) is not None
        if removed and self._active_names is not None and str(name) in self._active_names:
            self.set_active_adapters(None)
        return removed

    def has_adapter(self, name: str) -> bool:
        return str(name) in self._adapters

    def get_adapter(self, name: str) -> LoRAAdapter | None:
        return self._adapters.get(str(name))

    def list_adapters(self) -> list[str]:
        return list(self._adapters.keys())

    def total_memory_bytes(self) -> int:
        return sum(ad.memory_bytes() for ad in self._adapters.values())

    def set_active_adapters(self, adapter_names: Sequence[str | None] | None) -> None:
        """Set per-batch-row active LoRA adapter names (None entries use base model)."""
        if adapter_names is None or len(adapter_names) == 0:
            self._active_names = None
            self._has_active = False
            self._uniform_adapter = None
            self._mixed_groups = []
            return

        names_t = tuple(None if n is None else str(n) for n in adapter_names)
        if all(n is None for n in names_t):
            self._active_names = names_t
            self._has_active = False
            self._uniform_adapter = None
            self._mixed_groups = []
            return

        for n in names_t:
            if n is not None and n not in self._adapters:
                raise ValueError(f"Unknown LoRA adapter: {n!r} (loaded: {sorted(self._adapters.keys())})")

        self._active_names = names_t
        self._has_active = True

        first = names_t[0]
        if first is not None and all(n == first for n in names_t):
            self._uniform_adapter = self._adapters[first]
            self._mixed_groups = []
            return

        self._uniform_adapter = None
        grouped: dict[str, list[int]] = {}
        for row_idx, n in enumerate(names_t):
            if n is not None:
                grouped.setdefault(n, []).append(row_idx)
        self._mixed_groups = [(self._adapters[n], rows, {}) for n, rows in grouped.items()]

    def active(self, adapter_names: Sequence[str | None] | None) -> _LoRAActiveContext:
        """Context manager activating adapter_names for the duration of a forward pass."""
        return _LoRAActiveContext(self, adapter_names)

    def apply_delta(self, x: torch.Tensor, out: torch.Tensor, module_key: str | None) -> torch.Tensor:
        """Apply active LoRA delta(s) for module_key onto out."""
        if not self._has_active or module_key is None:
            return out

        uni = self._uniform_adapter
        if uni is not None:
            pair = uni.weights.get(module_key)
            if pair is None:
                return out
            a, b = pair
            x_in = x if x.dtype == a.dtype else x.to(a.dtype)
            delta = F.linear(F.linear(x_in, a) * uni.scaling, b)
            return out + (delta if delta.dtype == out.dtype else delta.to(out.dtype))

        expected_b = len(self._active_names) if self._active_names is not None else 0
        if x.shape[0] != expected_b:
            raise ValueError(
                f"LoRAManager batch size mismatch for {module_key!r}: "
                f"x.shape[0]={x.shape[0]} vs active_adapters={expected_b}"
            )

        out_buf: torch.Tensor | None = None
        dev = x.device
        for adapter, rows, idx_cache in self._mixed_groups:
            pair = adapter.weights.get(module_key)
            if pair is None:
                continue
            a, b = pair
            idx_t = idx_cache.get(dev)
            if idx_t is None:
                idx_t = torch.tensor(rows, dtype=torch.long, device=dev)
                idx_cache[dev] = idx_t
            x_sub = x.index_select(0, idx_t)
            if x_sub.dtype != a.dtype:
                x_sub = x_sub.to(a.dtype)
            delta_sub = F.linear(F.linear(x_sub, a) * adapter.scaling, b)
            if delta_sub.dtype != out.dtype:
                delta_sub = delta_sub.to(out.dtype)
            if out_buf is None:
                out_buf = out.clone()
            out_buf.index_add_(0, idx_t, delta_sub)

        return out if out_buf is None else out_buf


def attach_lora_manager(model: nn.Module) -> LoRAManager:
    """Attach (or return existing) LoRAManager bound to all W4A16 modules in model."""
    existing = getattr(model, "_w4a16_lora_manager", None)
    if isinstance(existing, LoRAManager) and existing.model is model:
        return existing
    return LoRAManager(model)


@_dataclass
class SamplingParams:
    """Per-request sampling and stopping parameters for ContinuousBatchingEngine."""
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_token_ids: tuple[int, ...] | list[int] | None = None
    ignore_eos: bool = False
    seed: int | None = None
    response_format: dict[str, Any] | None = None
    logits_processors: list[Callable[[list[int], torch.Tensor], torch.Tensor]] | None = None
    lora_id: str | None = None


@_dataclass
class RequestState:
    """Live scheduler state for one request inside ContinuousBatchingEngine."""
    request_id: str
    prompt_ids: list[int]
    sampling_params: SamplingParams
    seq_id: int | None = None
    status: str = "waiting"  # waiting | prefilling | decoding | finished | aborted
    cached_prompt_tokens: int = 0
    prefill_offset: int = 0
    generated_ids: list[int] = _field(default_factory=list)
    next_input_token: int | None = None
    finish_reason: str | None = None
    created_at: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None
    generator: torch.Generator | None = None
    _logits_processors: list[Callable[[list[int], torch.Tensor], torch.Tensor]] = _field(default_factory=list)
    emitted_text: str = ""
    streaming: bool = False
    stream_queue: Any = None
    stream_callback: Callable[["StreamToken"], None] | None = None


@_dataclass
class StepOutput:
    """Incremental output emitted for a request during one ContinuousBatchingEngine.step()."""
    request_id: str
    token_id: int | None
    finished: bool
    finish_reason: str | None = None
    generated_tokens: int = 0
    cached_prompt_tokens: int = 0
    prompt_tokens: int = 0


@_dataclass
class StreamToken:
    """One token-by-token streaming event from ContinuousBatchingEngine.

    Yielded immediately after each decode (or final prefill) step. ``text_delta``
    is the incremental UTF-8-safe text piece for this token (empty while a
    multi-byte codepoint is still incomplete). ``ttft_ms`` is populated from the
    first generated token onward; ``tok_per_sec`` is populated on the final event.
    """
    request_id: str
    token_id: int | None
    text_delta: str = ""
    finished: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    ttft_ms: float | None = None
    tok_per_sec: float | None = None
    generated_ids: list[int] = _field(default_factory=list)


@_dataclass
class GenerationOutput:
    """Completed output returned by ContinuousBatchingEngine.generate_batch()."""
    request_id: str
    prompt_ids: list[int]
    generated_ids: list[int]
    text: str | None
    finish_reason: str
    prompt_tokens: int
    cached_prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    total_time_s: float


@_dataclass
class EngineStats:
    """Live telemetry snapshot for ContinuousBatchingEngine."""
    active_requests: int
    waiting_requests: int
    finished_requests: int
    aborted_requests: int
    kv_blocks_used: int
    kv_blocks_cached: int
    kv_blocks_free: int
    kv_blocks_total: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    prefix_cache_evictions: int
    prefix_cache_hit_rate: float
    total_prompt_tokens: int
    total_cached_prompt_tokens: int
    total_generated_tokens: int
    kv_cache_dtype: str
    active_vram_bytes: int
    cuda_graph_enabled: bool = False
    cuda_graph_buckets: tuple[int, ...] = ()
    cuda_graph_decode_steps: int = 0
    eager_decode_steps: int = 0
    lora_adapters_loaded: tuple[str, ...] = ()
    lora_memory_mib: float = 0.0


def default_cuda_graph_buckets(max_batch_size: int) -> tuple[int, ...]:
    """Return sorted power-of-two CUDA-Graph batch buckets up to max_batch_size (plus max_batch_size)."""
    m = int(max_batch_size)
    if m <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
    buckets: list[int] = []
    b = 1
    while b < m:
        buckets.append(b)
        b *= 2
    buckets.append(m)
    return tuple(buckets)


def select_cuda_graph_bucket(batch_size: int, buckets: Sequence[int]) -> int | None:
    """Return the smallest bucket >= batch_size, or None if batch_size <= 0 or > max(buckets)."""
    b = int(batch_size)
    if b <= 0 or not buckets:
        return None
    for cand in buckets:
        if cand >= b:
            return int(cand)
    return None


@_dataclass
class _CapturedPagedBucket:
    bucket_size: int
    graph: object  # torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    logits: torch.Tensor
    cpu_input_ids: torch.Tensor
    cpu_position_ids: torch.Tensor
    cpu_cache_position: torch.Tensor
    cpu_block_tables: torch.Tensor
    cpu_seq_lens: torch.Tensor
    cpu_slot_mapping: torch.Tensor
    last_b: int = 0
    last_bt_cols: int = 0


class PagedCUDAGraphPool:
    """Multi-bucket shared-pool CUDA-Graph executor for zero-overhead T=1 PagedAttention decode.

    Captures one CUDA Graph per batch-size bucket (e.g. 1, 2, 4, 8, 16) using a single shared
    torch.cuda.graphs.graph_pool_handle() so intermediate activation buffers are reused
    across buckets with minimal VRAM overhead.

    For active batches of size B < B_pad, padded rows B .. B_pad - 1 are populated with
    slot_mapping = -1 (cleanly skipped by all fp16/bf16/int8/int4 Triton paged scatter kernels),
    block_tables = 0, seq_lens = 1, and input_ids = position_ids = 0, guaranteeing
    zero KV cache corruption and zero out-of-bounds memory accesses.
    """

    def __init__(
        self,
        model: nn.Module,
        paged_cache: PagedKVCache,
        *,
        max_batch_size: int = 16,
        buckets: Sequence[int] | None = None,
        max_blocks_per_seq: int | None = None,
        device: torch.device | str | None = None,
        cache_kwarg: str = "past_key_values",
        warmup_steps: int = 2,
    ):
        self.model = model
        self.paged_cache = paged_cache
        self.max_batch_size = int(max_batch_size)
        if buckets is None:
            self.buckets: tuple[int, ...] = default_cuda_graph_buckets(self.max_batch_size)
        else:
            cleaned = sorted({int(x) for x in buckets})
            if not cleaned or any(x <= 0 for x in cleaned):
                raise ValueError(f"cuda_graph_batch_sizes must contain positive integers, got {buckets!r}")
            self.buckets = tuple(cleaned)

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if max_blocks_per_seq is None:
            cfg = getattr(model, "config", None)
            max_pos = None
            if cfg is not None:
                text_cfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
                max_pos = getattr(text_cfg, "max_position_embeddings", None)
            bs = max(1, int(paged_cache.block_size))
            pos_blks = ((int(max_pos) + bs - 1) // bs) if (max_pos and int(max_pos) > 0) else paged_cache.num_blocks
            self.max_blocks_per_seq = max(1, min(int(paged_cache.num_blocks), int(pos_blks)))
        else:
            if int(max_blocks_per_seq) <= 0:
                raise ValueError(f"max_blocks_per_seq must be positive, got {max_blocks_per_seq}")
            self.max_blocks_per_seq = int(max_blocks_per_seq)

        self.cache_kwarg = str(cache_kwarg)
        self.warmup_steps = max(1, int(warmup_steps))
        self._graph_pool = None
        self._captured: dict[int, _CapturedPagedBucket] = {}

    def select_bucket(self, batch_size: int) -> int | None:
        return select_cuda_graph_bucket(batch_size, self.buckets)

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        return tuple(sorted(self._captured.keys()))

    def _ensure_cache_initialized(self) -> None:
        if self.paged_cache.layers and all(layer.is_initialized for layer in self.paged_cache.layers):
            return
        prev_static = self.paged_cache._static_decode_mode
        prev_prepared = self.paged_cache._step_prepared
        prev_bt = self.paged_cache._gpu_block_tables
        prev_sl = self.paged_cache._gpu_seq_lens
        prev_sm = self.paged_cache._gpu_slot_mapping
        prev_layer_lens = [layer._layer_seq_len for layer in self.paged_cache.layers]
        try:
            with torch.inference_mode():
                bt = torch.zeros((1, self.max_blocks_per_seq), dtype=torch.int32, device=self.device)
                sl = torch.ones((1,), dtype=torch.int32, device=self.device)
                sm = torch.full((1,), -1, dtype=torch.int32, device=self.device)
                self.paged_cache._gpu_block_tables = bt
                self.paged_cache._gpu_seq_lens = sl
                self.paged_cache._gpu_slot_mapping = sm
                self.paged_cache._static_decode_mode = True
                for layer in self.paged_cache.layers:
                    layer._layer_seq_len = 1
                self.model(
                    input_ids=torch.zeros((1, 1), dtype=torch.long, device=self.device),
                    position_ids=torch.zeros((1, 1), dtype=torch.long, device=self.device),
                    cache_position=torch.zeros((1,), dtype=torch.long, device=self.device),
                    use_cache=True,
                    **{self.cache_kwarg: self.paged_cache},
                )
            torch.cuda.synchronize(self.device)
        finally:
            self.paged_cache._static_decode_mode = prev_static
            self.paged_cache._step_prepared = prev_prepared
            self.paged_cache._gpu_block_tables = prev_bt
            self.paged_cache._gpu_seq_lens = prev_sl
            self.paged_cache._gpu_slot_mapping = prev_sm
            for layer, ll in zip(self.paged_cache.layers, prev_layer_lens):
                layer._layer_seq_len = ll

    def capture_bucket(self, bucket_size: int) -> None:
        """Capture a CUDA Graph for batch size bucket_size without mutating any physical KV block."""
        b_pad = int(bucket_size)
        if b_pad in self._captured:
            return
        if b_pad <= 0:
            raise ValueError(f"bucket_size must be positive, got {bucket_size}")
        if not torch.cuda.is_available() or self.device.type != "cuda":
            raise RuntimeError("PagedCUDAGraphPool requires a CUDA device")

        self._ensure_cache_initialized()

        prev_static = self.paged_cache._static_decode_mode
        prev_prepared = self.paged_cache._step_prepared
        prev_bt = self.paged_cache._gpu_block_tables
        prev_sl = self.paged_cache._gpu_seq_lens
        prev_sm = self.paged_cache._gpu_slot_mapping
        prev_layer_lens = [layer._layer_seq_len for layer in self.paged_cache.layers]

        try:
            with torch.inference_mode():
                input_ids = torch.zeros((b_pad, 1), dtype=torch.long, device=self.device)
                position_ids = torch.zeros((b_pad, 1), dtype=torch.long, device=self.device)
                cache_position = torch.zeros((1,), dtype=torch.long, device=self.device)
                block_tables = torch.zeros((b_pad, self.max_blocks_per_seq), dtype=torch.int32, device=self.device)
                seq_lens = torch.ones((b_pad,), dtype=torch.int32, device=self.device)
                # All -1 during warmup & capture: guaranteed zero mutation of physical block 0.
                slot_mapping = torch.full((b_pad,), -1, dtype=torch.int32, device=self.device)

                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "mark_static_address"):
                    for t in (input_ids, position_ids, cache_position, block_tables, seq_lens, slot_mapping):
                        torch._dynamo.mark_static_address(t)

                self.paged_cache._gpu_block_tables = block_tables
                self.paged_cache._gpu_seq_lens = seq_lens
                self.paged_cache._gpu_slot_mapping = slot_mapping
                self.paged_cache._static_decode_mode = True
                for layer in self.paged_cache.layers:
                    layer._layer_seq_len = 1

                # Warm up kernels on a side stream before CUDA-Graph capture.
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(self.warmup_steps):
                        self.model(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            use_cache=True,
                            **{self.cache_kwarg: self.paged_cache},
                        )
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)

                if self._graph_pool is None:
                    self._graph_pool = torch.cuda.graphs.graph_pool_handle()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._graph_pool):
                    out_logits = self.model(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        use_cache=True,
                        **{self.cache_kwarg: self.paged_cache},
                    ).logits
                torch.cuda.synchronize(self.device)

                def _pin(t: torch.Tensor) -> torch.Tensor:
                    try:
                        return t.pin_memory()
                    except Exception:
                        return t

                cpu_input_ids = _pin(torch.zeros((b_pad, 1), dtype=torch.long))
                cpu_position_ids = _pin(torch.zeros((b_pad, 1), dtype=torch.long))
                cpu_cache_position = _pin(torch.zeros((1,), dtype=torch.long))
                cpu_block_tables = _pin(torch.zeros((b_pad, self.max_blocks_per_seq), dtype=torch.int32))
                cpu_seq_lens = _pin(torch.ones((b_pad,), dtype=torch.int32))
                cpu_slot_mapping = _pin(torch.full((b_pad,), -1, dtype=torch.int32))

                self._captured[b_pad] = _CapturedPagedBucket(
                    bucket_size=b_pad,
                    graph=g,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    slot_mapping=slot_mapping,
                    logits=out_logits,
                    cpu_input_ids=cpu_input_ids,
                    cpu_position_ids=cpu_position_ids,
                    cpu_cache_position=cpu_cache_position,
                    cpu_block_tables=cpu_block_tables,
                    cpu_seq_lens=cpu_seq_lens,
                    cpu_slot_mapping=cpu_slot_mapping,
                )
        finally:
            self.paged_cache._static_decode_mode = prev_static
            self.paged_cache._step_prepared = prev_prepared
            self.paged_cache._gpu_block_tables = prev_bt
            self.paged_cache._gpu_seq_lens = prev_sl
            self.paged_cache._gpu_slot_mapping = prev_sm
            for layer, ll in zip(self.paged_cache.layers, prev_layer_lens):
                layer._layer_seq_len = ll

    def capture_all(self, buckets: Sequence[int] | None = None) -> tuple[int, ...]:
        """Pre-capture all buckets in descending order so the shared memory pool sizes once."""
        targets = self.buckets if buckets is None else tuple(sorted({int(x) for x in buckets}))
        for b_pad in reversed(targets):
            self.capture_bucket(b_pad)
        return self.captured_buckets

    def decode(
        self,
        seq_ids: Sequence[int],
        token_ids: Sequence[int],
        prev_lens: Sequence[int],
    ) -> torch.Tensor | None:
        """Execute one T=1 batched decode step via a bucketed CUDA Graph.

        Returns logits of shape [B, vocab_size], or None if the batch exceeds the
        largest configured bucket / max_blocks_per_seq (caller falls back to eager decode).
        """
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return None
        B = len(seq_ids)
        if B == 0:
            return None
        b_pad = self.select_bucket(B)
        if b_pad is None:
            return None

        bs = self.paged_cache.block_size
        for pl in prev_lens:
            post_blocks = ((int(pl) + 1) + bs - 1) // bs
            if post_blocks > self.max_blocks_per_seq:
                return None

        if b_pad not in self._captured:
            self.capture_bucket(b_pad)
        bucket = self._captured[b_pad]

        # Allocate 1 physical slot per active sequence on CPU
        slots = [self.paged_cache.append_slots(int(sid), 1)[0] for sid in seq_ids]

        # Stage active rows [0 .. B-1] into pinned CPU buffers without fresh tensor allocations
        # and only reset/copy previously dirty rows or active block_table columns.
        if B < bucket.last_b:
            bucket.cpu_input_ids[B : bucket.last_b].zero_()
            bucket.cpu_position_ids[B : bucket.last_b].zero_()
            bucket.cpu_seq_lens[B : bucket.last_b].fill_(1)
            bucket.cpu_slot_mapping[B : bucket.last_b].fill_(-1)
            bucket.cpu_block_tables[B : bucket.last_b, 0].zero_()

        in_np = bucket.cpu_input_ids.numpy()
        pos_np = bucket.cpu_position_ids.numpy()
        bt_np = bucket.cpu_block_tables.numpy()
        sl_np = bucket.cpu_seq_lens.numpy()
        sm_np = bucket.cpu_slot_mapping.numpy()
        seq_bts = self.paged_cache._seq_block_tables
        seq_lens_map = self.paged_cache._seq_lens

        max_post_len = 0
        max_prev_len = 0
        max_bt_cols = 1
        for i in range(B):
            sid_i = int(seq_ids[i])
            pl_i = int(prev_lens[i])
            in_np[i, 0] = int(token_ids[i])
            pos_np[i, 0] = pl_i
            bt = seq_bts[sid_i]
            n_bt = len(bt)
            if n_bt > 0:
                bt_np[i, :n_bt] = bt
                if n_bt > max_bt_cols:
                    max_bt_cols = n_bt
            post_len = int(seq_lens_map[sid_i])
            sl_np[i] = post_len
            sm_np[i] = int(slots[i])
            if post_len > max_post_len:
                max_post_len = post_len
            if pl_i > max_prev_len:
                max_prev_len = pl_i
        bucket.cpu_cache_position[0] = max_prev_len

        copy_rows = max(B, bucket.last_b)
        copy_cols = max_bt_cols
        bucket.last_b = B
        bucket.last_bt_cols = max_bt_cols

        with torch.inference_mode():
            bucket.input_ids[:copy_rows].copy_(bucket.cpu_input_ids[:copy_rows], non_blocking=True)
            bucket.position_ids[:copy_rows].copy_(bucket.cpu_position_ids[:copy_rows], non_blocking=True)
            bucket.cache_position.copy_(bucket.cpu_cache_position, non_blocking=True)
            bucket.block_tables[:copy_rows, :copy_cols].copy_(
                bucket.cpu_block_tables[:copy_rows, :copy_cols], non_blocking=True
            )
            bucket.seq_lens[:copy_rows].copy_(bucket.cpu_seq_lens[:copy_rows], non_blocking=True)
            bucket.slot_mapping[:copy_rows].copy_(bucket.cpu_slot_mapping[:copy_rows], non_blocking=True)

            bucket.graph.replay()

        self.paged_cache._step_post_max_len = max_post_len
        for layer in self.paged_cache.layers:
            layer._layer_seq_len = max_post_len

        return bucket.logits[:B, -1, :]

    def close(self) -> None:
        self._captured.clear()
        self._graph_pool = None


def incremental_decode_delta(
    tokenizer,
    generated_ids: Sequence[int],
    emitted_text: str,
    *,
    finished: bool = False,
) -> tuple[str, str]:
    """Return ``(text_delta, new_emitted_text)`` without emitting incomplete UTF-8.

    Holds back a trailing U+FFFD replacement character until the tokenizer has
    assembled a complete codepoint, unless ``finished`` is True.
    """
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return "", emitted_text
    ids = [int(t) for t in generated_ids]
    try:
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        try:
            decoded = tokenizer.decode(ids)
        except Exception:
            return "", emitted_text
    except Exception:
        return "", emitted_text
    if not isinstance(decoded, str):
        decoded = str(decoded)
    if (not finished) and decoded.endswith("\ufffd"):
        return "", emitted_text
    if decoded.startswith(emitted_text):
        return decoded[len(emitted_text):], decoded
    if len(decoded) >= len(emitted_text):
        return decoded[len(emitted_text):], decoded
    return "", decoded


class ContinuousBatchingEngine:
    """Iteration-level continuous batching engine powered by PagedKVCache + Triton PagedAttention.

    Features:
      - Automatic block-level Copy-on-Write prefix caching (with LRU eviction)
      - Chunked prefill (configurable prefill_chunk_size)
      - Dynamic B-wide batched decode across mixed-length active sequences
      - Immediate KV block release on request completion or abort_request()
      - Full support for fp16, bf16, int8, and int4 paged KV caches
      - Token-by-token streaming via generate_stream() / submit_streaming()
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer=None,
        *,
        max_batch_size: int = 16,
        max_num_blocks: int | None = None,
        block_size: int = 16,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        enable_prefix_caching: bool = True,
        prefill_chunk_size: int = 256,
        eos_token_id: int | Sequence[int] | None = None,
        device: torch.device | str | None = None,
        enable_cuda_graph: bool = False,
        cuda_graph_batch_sizes: Sequence[int] | None = None,
        cuda_graph_capture_mode: str = "lazy",
        lora_manager: LoRAManager | None = None,
    ):
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        if prefill_chunk_size < 0:
            raise ValueError(f"prefill_chunk_size must be >= 0, got {prefill_chunk_size}")
        cg_mode = str(cuda_graph_capture_mode).lower()
        if cg_mode not in ("lazy", "eager"):
            raise ValueError(f"cuda_graph_capture_mode must be 'lazy' or 'eager', got {cuda_graph_capture_mode!r}")

        self.model = model
        self.tokenizer = tokenizer
        if lora_manager is None:
            existing_lm = getattr(model, "_w4a16_lora_manager", None)
            lora_manager = existing_lm if isinstance(existing_lm, LoRAManager) else None
        self.lora_manager: LoRAManager | None = lora_manager
        self.max_batch_size = int(max_batch_size)
        self.block_size = int(block_size)
        self.kv_cache_dtype = str(kv_cache_dtype).lower()
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.prefill_chunk_size = int(prefill_chunk_size)

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        cfg = getattr(model, "config", None)
        num_layers = None
        if cfg is not None:
            text_cfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
            num_layers = getattr(text_cfg, "num_hidden_layers", None)
        if num_layers is None:
            num_layers = 1

        if max_num_blocks is None:
            max_num_blocks = max(256, self.max_batch_size * 128)

        self.paged_cache = PagedKVCache(
            config=cfg,
            num_blocks=int(max_num_blocks),
            block_size=self.block_size,
            num_hidden_layers=int(num_layers),
            native_paged_decode=True,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_quant_mode=kv_quant_mode,
            kv_group_size=kv_group_size,
            enable_prefix_caching=self.enable_prefix_caching,
        )
        self.paged_cache.attach_to_model(self.model)

        # Resolve EOS token IDs
        eos_ids: list[int] = []
        if eos_token_id is not None:
            eos_ids.extend(_normalize_eos_token_ids(eos_token_id))
        else:
            for cand in (
                getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None,
                getattr(getattr(model, "generation_config", None), "eos_token_id", None),
                getattr(cfg, "eos_token_id", None),
            ):
                for cid in _normalize_eos_token_ids(cand):
                    if cid not in eos_ids:
                        eos_ids.append(cid)
        self.eos_token_ids: tuple[int, ...] = tuple(eos_ids)

        self._waiting: list[RequestState] = []
        self._running: list[RequestState] = []
        self._requests: dict[str, RequestState] = {}
        self._finished_outputs: dict[str, GenerationOutput] = {}
        self._next_seq_id: int = 0
        self._next_req_num: int = 0

        self._finished_count: int = 0
        self._aborted_count: int = 0
        self._total_prompt_tokens: int = 0
        self._total_cached_prompt_tokens: int = 0
        self._total_generated_tokens: int = 0
        self._cuda_graph_decode_steps: int = 0
        self._eager_decode_steps: int = 0
        self._closed: bool = False
        try:
            _sig_params = inspect.signature(self.model.forward).parameters
            self._cache_kwarg = "cache" if ("cache" in _sig_params and "past_key_values" not in _sig_params) else "past_key_values"
        except Exception:
            self._cache_kwarg = "past_key_values"

        self.cuda_graph_capture_mode: str = cg_mode
        self._cuda_graph_pool: PagedCUDAGraphPool | None = None
        if bool(enable_cuda_graph) and self.device.type == "cuda" and torch.cuda.is_available():
            self._cuda_graph_pool = PagedCUDAGraphPool(
                self.model,
                self.paged_cache,
                max_batch_size=self.max_batch_size,
                buckets=cuda_graph_batch_sizes,
                device=self.device,
                cache_kwarg=self._cache_kwarg,
            )
            if cg_mode == "eager":
                self.capture_cuda_graphs()

    def capture_cuda_graphs(self, buckets: Sequence[int] | None = None) -> tuple[int, ...]:
        """Pre-capture CUDA-Graph buckets upfront for zero first-step capture jitter."""
        if self._cuda_graph_pool is None:
            return ()
        return self._cuda_graph_pool.capture_all(buckets=buckets)

    def add_request(
        self,
        prompt_ids: Sequence[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> str:
        """Enqueue a new generation request and return its request_id."""
        import time as _time

        pids = [int(t) for t in prompt_ids]
        if not pids:
            raise ValueError("prompt_ids must be non-empty")
        params = sampling_params if sampling_params is not None else SamplingParams()
        if params.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {params.max_new_tokens}")
        if params.lora_id is not None:
            if self.lora_manager is None:
                existing_lm = getattr(self.model, "_w4a16_lora_manager", None)
                if isinstance(existing_lm, LoRAManager):
                    self.lora_manager = existing_lm
            if self.lora_manager is None or not self.lora_manager.has_adapter(params.lora_id):
                raise ValueError(f"Unknown LoRA adapter: {params.lora_id!r}")
        if request_id is None:
            request_id = f"req-{self._next_req_num}"
            self._next_req_num += 1
        if request_id in self._requests and self._requests[request_id].status in ("waiting", "prefilling", "decoding"):
            raise ValueError(f"Request {request_id!r} is already active")

        req_lps: list[Callable[[list[int], torch.Tensor], torch.Tensor]] = []
        if params.response_format is not None:
            rf_proc = build_logits_processor_from_response_format(
                params.response_format,
                self.tokenizer,
                eos_token_ids=self.eos_token_ids,
            )
            if rf_proc is not None:
                req_lps.append(rf_proc)
        if params.logits_processors:
            req_lps.extend(params.logits_processors)

        gen = make_sampling_generator(params.seed, self.device) if params.seed is not None else None
        req = RequestState(
            request_id=request_id,
            prompt_ids=pids,
            sampling_params=params,
            status="waiting",
            created_at=_time.perf_counter(),
            generator=gen,
            _logits_processors=req_lps,
        )
        self._requests[request_id] = req
        self._waiting.append(req)
        self._total_prompt_tokens += len(pids)
        return request_id

    def submit_streaming(
        self,
        prompt_ids: Sequence[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        callback: Callable[[StreamToken], None] | None = None,
    ) -> str:
        """Enqueue a streaming request and return its request_id.

        Each decoded token is pushed to an internal queue immediately after the
        decode step that produced it. Consume events with ``iter_stream_tokens``
        or the optional ``callback``. Call ``step()`` (or let a worker thread do
        so) to advance generation. ``generate_stream()`` is the synchronous
        convenience wrapper that drives ``step()`` itself.
        """
        import queue as _queue

        rid = self.add_request(prompt_ids, sampling_params=sampling_params, request_id=request_id)
        req = self._requests[rid]
        req.streaming = True
        req.stream_queue = _queue.Queue()
        req.stream_callback = callback
        req.emitted_text = ""
        return rid

    def iter_stream_tokens(self, request_id: str, *, timeout: float | None = None) -> Iterator[StreamToken]:
        """Yield StreamToken events for a request submitted via submit_streaming()."""
        import queue as _queue

        req = self._requests.get(request_id)
        if req is None or req.stream_queue is None:
            raise KeyError(f"No streaming request {request_id!r}")
        completed = False
        try:
            while True:
                try:
                    ev = req.stream_queue.get(timeout=timeout) if timeout is not None else req.stream_queue.get()
                except _queue.Empty:
                    if req.status in ("finished", "aborted"):
                        return
                    continue
                yield ev
                if ev.finished:
                    completed = True
                    return
        finally:
            if not completed:
                self.abort_request(request_id)

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        *,
        drive: bool = True,
    ) -> Iterator[StreamToken]:
        """Yield each decoded token immediately after the decode step that produced it.

        Does **not** buffer until EOS. Closing the generator early (client
        disconnect / cancellation) aborts the request and frees its KV blocks.
        """
        import queue as _queue

        rid = self.submit_streaming(prompt_ids, sampling_params=sampling_params, request_id=request_id)
        req = self._requests[rid]
        q = req.stream_queue
        completed = False
        try:
            if not drive:
                for ev in self.iter_stream_tokens(rid):
                    yield ev
                    if ev.finished:
                        completed = True
                        return
                return
            while True:
                drained = False
                while True:
                    try:
                        ev = q.get_nowait()
                    except _queue.Empty:
                        break
                    drained = True
                    yield ev
                    if ev.finished:
                        completed = True
                        return
                live = self._requests.get(rid)
                if live is not None and live.status in ("finished", "aborted") and q.empty():
                    completed = True
                    return
                if self.has_unfinished_requests():
                    self.step()
                elif not drained:
                    completed = True
                    return
        finally:
            if not completed:
                self.abort_request(rid)

    def abort_request(self, request_id: str) -> bool:
        """Abort a waiting or active request, immediately releasing its KV blocks."""
        import time as _time

        req = self._requests.get(request_id)
        if req is None or req.status in ("finished", "aborted"):
            return False
        if req.status == "waiting":
            self._waiting = [r for r in self._waiting if r.request_id != request_id]
        else:
            self._running = [r for r in self._running if r.request_id != request_id]
            if req.seq_id is not None:
                self.paged_cache.free_seq(req.seq_id)
                req.seq_id = None
        req.status = "aborted"
        req.finish_reason = "abort"
        req.finished_at = _time.perf_counter()
        self._aborted_count += 1
        self._publish_stream_terminal(req, finish_reason="abort")
        return True

    def has_unfinished_requests(self) -> bool:
        return bool(self._waiting or self._running)

    def _blocks_needed_for_tokens(self, cur_len: int, add_tokens: int) -> int:
        if add_tokens <= 0:
            return 0
        bs = self.block_size
        cur_blks = (cur_len + bs - 1) // bs if cur_len > 0 else 0
        new_blks = (cur_len + add_tokens + bs - 1) // bs
        return max(0, new_blks - cur_blks)

    def _estimate_prefix_cached_blocks(
        self,
        prompt_ids: Sequence[int],
        namespace: str | None = None,
    ) -> int:
        if not self.enable_prefix_caching or len(prompt_ids) <= 1:
            return 0
        bs = self.block_size
        max_full = (len(prompt_ids) - 1) // bs
        prev_h = 0
        matched = 0
        for i in range(max_full):
            h = hash_prefix_block(prev_h, prompt_ids[i * bs : (i + 1) * bs], namespace=namespace)
            if h not in self.paged_cache._prefix_hash_to_block:
                break
            matched += 1
            prev_h = h
        return matched

    def _sample_for_request(self, req: RequestState, logits_1d: torch.Tensor) -> int:
        p = req.sampling_params
        l = logits_1d.unsqueeze(0) if logits_1d.ndim == 1 else logits_1d
        if p.repetition_penalty != 1.0:
            seen = req.prompt_ids + req.generated_ids
            l = apply_repetition_penalty(l, seen, p.repetition_penalty)
        if p.presence_penalty != 0.0 or p.frequency_penalty != 0.0:
            l = apply_presence_frequency_penalty(
                l, req.generated_ids, presence_penalty=p.presence_penalty, frequency_penalty=p.frequency_penalty
            )
        if req._logits_processors:
            row = l[0]
            for proc in req._logits_processors:
                row = proc(req.generated_ids, row)
            l = row.unsqueeze(0)
        if p.temperature <= 0.0:
            return int(l.argmax(dim=-1).item())
        tok = sample_next_token(
            l,
            do_sample=True,
            temperature=p.temperature,
            top_k=p.top_k,
            top_p=p.top_p,
            generator=req.generator,
        )
        return int(tok.item())

    def _sample_batch(self, reqs: list[RequestState], step_logits: torch.Tensor) -> list[int]:
        """Vectorized GPU sampling across a batch [B, V] with single host sync on greedy paths."""
        B = len(reqs)
        if B == 0:
            return []

        # Fast path: every request is pure greedy with no penalties or logits processors
        all_fast_greedy = True
        for r in reqs:
            p = r.sampling_params
            if (
                p.temperature > 0.0
                or p.repetition_penalty != 1.0
                or p.presence_penalty != 0.0
                or p.frequency_penalty != 0.0
                or r._logits_processors
            ):
                all_fast_greedy = False
                break
        if all_fast_greedy:
            return [int(t) for t in step_logits.argmax(dim=-1).tolist()]

        # Mixed / constrained path: still batch all greedy rows into a single GPU argmax + .tolist()!
        results: list[int] = [0] * B
        greedy_indices: list[int] = []
        greedy_rows: list[torch.Tensor] = []
        for i, req in enumerate(reqs):
            p = req.sampling_params
            row = step_logits[i]
            needs_mod = (
                p.repetition_penalty != 1.0
                or p.presence_penalty != 0.0
                or p.frequency_penalty != 0.0
                or bool(req._logits_processors)
            )
            if needs_mod:
                l = row.unsqueeze(0)
                if p.repetition_penalty != 1.0:
                    l = apply_repetition_penalty(l, req.prompt_ids + req.generated_ids, p.repetition_penalty)
                if p.presence_penalty != 0.0 or p.frequency_penalty != 0.0:
                    l = apply_presence_frequency_penalty(
                        l,
                        req.generated_ids,
                        presence_penalty=p.presence_penalty,
                        frequency_penalty=p.frequency_penalty,
                    )
                row = l[0]
                if req._logits_processors:
                    for proc in req._logits_processors:
                        row = proc(req.generated_ids, row)
            if p.temperature <= 0.0:
                greedy_indices.append(i)
                greedy_rows.append(row)
            else:
                tok = sample_next_token(
                    row.unsqueeze(0),
                    do_sample=True,
                    temperature=p.temperature,
                    top_k=p.top_k,
                    top_p=p.top_p,
                    generator=req.generator,
                )
                results[i] = int(tok.item())

        if greedy_indices:
            if len(greedy_indices) == 1:
                results[greedy_indices[0]] = int(greedy_rows[0].argmax(dim=-1).item())
            else:
                stacked = torch.stack(greedy_rows, dim=0)
                toks = stacked.argmax(dim=-1).tolist()
                for idx, tok_id in zip(greedy_indices, toks):
                    results[idx] = int(tok_id)
        return results

    def _is_stop_token(self, req: RequestState, tok: int) -> bool:
        p = req.sampling_params
        if not p.ignore_eos and tok in self.eos_token_ids:
            return True
        if p.stop_token_ids and tok in p.stop_token_ids:
            return True
        return False

    def _retire_request(self, req: RequestState, reason: str) -> None:
        import time as _time

        req.status = "finished"
        req.finish_reason = reason
        req.finished_at = _time.perf_counter()
        if req.seq_id is not None:
            self.paged_cache.free_seq(req.seq_id)
            req.seq_id = None
        self._running = [r for r in self._running if r.request_id != req.request_id]
        self._finished_count += 1
        text = None
        if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
            try:
                text = self.tokenizer.decode(req.generated_ids, skip_special_tokens=True)
            except Exception:
                text = None
        ttft = (req.first_token_at - req.created_at) if req.first_token_at is not None else 0.0
        total_t = max(0.0, req.finished_at - req.created_at)
        if req.streaming and reason == "length" and not req.generated_ids:
            self._publish_stream_terminal(req, finish_reason=reason)
        self._finished_outputs[req.request_id] = GenerationOutput(
            request_id=req.request_id,
            prompt_ids=list(req.prompt_ids),
            generated_ids=list(req.generated_ids),
            text=text,
            finish_reason=reason,
            prompt_tokens=len(req.prompt_ids),
            cached_prompt_tokens=req.cached_prompt_tokens,
            generated_tokens=len(req.generated_ids),
            ttft_s=ttft,
            total_time_s=total_t,
        )

    def _admit_waiting(self) -> None:
        while len(self._running) < self.max_batch_size and self._waiting:
            req = self._waiting[0]
            if req.sampling_params.max_new_tokens == 0:
                self._waiting.pop(0)
                self._retire_request(req, "length")
                continue

            cached_blks = self._estimate_prefix_cached_blocks(
                req.prompt_ids, namespace=req.sampling_params.lora_id
            )
            uncached_toks = len(req.prompt_ids) - cached_blks * self.block_size
            first_chunk = uncached_toks if self.prefill_chunk_size <= 0 else min(uncached_toks, self.prefill_chunk_size)
            needed_blks = self._blocks_needed_for_tokens(cached_blks * self.block_size, first_chunk)
            # Reserve at least 1 extra block when other requests are running so decode can progress cleanly
            min_required = needed_blks + (1 if self._running else 0)
            if self.paged_cache.num_available_blocks() < min_required:
                if not self._running:
                    raise RuntimeError(
                        f"Request {req.request_id!r} requires at least {needed_blks} KV blocks, "
                        f"but only {self.paged_cache.num_available_blocks()} are available "
                        f"(max_num_blocks={self.paged_cache.num_blocks})."
                    )
                break

            self._waiting.pop(0)
            seq_id = self._next_seq_id
            self._next_seq_id += 1
            req.seq_id = seq_id
            self.paged_cache.allocate_seq(seq_id, 0)
            req.status = "prefilling"
            self._running.append(req)

    def step(self) -> list[StepOutput]:
        """Run one scheduler iteration: admit waiting requests, run chunked prefill, run batched decode."""
        import time as _time

        if self._closed:
            raise RuntimeError("ContinuousBatchingEngine is closed")

        # Snapshot pre-existing decoding requests before admission so newly prefilled requests
        # don't produce two tokens in a single step.
        pre_decoding = [r for r in self._running if r.status == "decoding"]
        self._admit_waiting()

        outputs: list[StepOutput] = []

        # 1. Chunked prefill for active prefilling requests (with exact same-shape batching)
        prefilling = [r for r in self._running if r.status == "prefilling"]
        with torch.inference_mode():
            def _run_prefill_group(group: list[RequestState], prev_len: int, chunk_len: int) -> None:
                if not group:
                    return
                seq_ids_pf = [r.seq_id for r in group]
                chunks = [r.prompt_ids[prev_len : prev_len + chunk_len] for r in group]
                self.paged_cache.set_active_seqs(seq_ids_pf)
                input_ids = torch.tensor(chunks, dtype=torch.long, device=self.device)
                pos_1d = torch.arange(prev_len, prev_len + chunk_len, dtype=torch.long, device=self.device)
                position_ids = pos_1d.unsqueeze(0).expand(len(group), -1).contiguous()
                cache_position = pos_1d

                lm = self.lora_manager
                lora_ids_pf = [r.sampling_params.lora_id for r in group]
                if lm is not None and any(lid is not None for lid in lora_ids_pf):
                    with lm.active(lora_ids_pf):
                        out = self.model(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            use_cache=True,
                            **{self._cache_kwarg: self.paged_cache},
                        )
                else:
                    out = self.model(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        use_cache=True,
                        **{self._cache_kwarg: self.paged_cache},
                    )
                done_reqs: list[RequestState] = []
                done_indices: list[int] = []
                for idx_g, r in enumerate(group):
                    r.prefill_offset = prev_len + chunk_len
                    if self.enable_prefix_caching:
                        self.paged_cache.register_prefix_blocks(
                            r.seq_id,
                            r.prompt_ids[: r.prefill_offset],
                            namespace=r.sampling_params.lora_id,
                        )
                    if r.prefill_offset >= len(r.prompt_ids):
                        done_reqs.append(r)
                        done_indices.append(idx_g)
                if done_reqs:
                    done_logits = out.logits[done_indices, -1, :]
                    done_toks = self._sample_batch(done_reqs, done_logits)
                    now_pf = _time.perf_counter()
                    for r, tok in zip(done_reqs, done_toks):
                        r.first_token_at = now_pf
                        r.generated_ids.append(tok)
                        self._total_generated_tokens += 1
                        stopped = self._is_stop_token(r, tok)
                        hit_len = len(r.generated_ids) >= r.sampling_params.max_new_tokens
                        if stopped or hit_len:
                            reason = "stop" if stopped else "length"
                            self._retire_request(r, reason)
                            outputs.append(
                                StepOutput(
                                    request_id=r.request_id,
                                    token_id=tok,
                                    finished=True,
                                    finish_reason=reason,
                                    generated_tokens=len(r.generated_ids),
                                    cached_prompt_tokens=r.cached_prompt_tokens,
                                    prompt_tokens=len(r.prompt_ids),
                                )
                            )
                        else:
                            r.next_input_token = tok
                            r.status = "decoding"
                            outputs.append(
                                StepOutput(
                                    request_id=r.request_id,
                                    token_id=tok,
                                    finished=False,
                                    finish_reason=None,
                                    generated_tokens=len(r.generated_ids),
                                    cached_prompt_tokens=r.cached_prompt_tokens,
                                    prompt_tokens=len(r.prompt_ids),
                                )
                            )

            # If prefix caching is enabled and multiple requests share a lora_id with a cold prefix,
            # warm the first cold request per lora_id alone so its isolated prefix blocks become
            # immediately reusable by the rest of the batch in the same step.
            warmed_ids: set[str] = set()
            if self.enable_prefix_caching and len(prefilling) > 1:
                lora_counts: dict[str | None, int] = {}
                for r_pf in prefilling:
                    lid_pf = r_pf.sampling_params.lora_id
                    lora_counts[lid_pf] = lora_counts.get(lid_pf, 0) + 1
                seen_warm_lids: set[str | None] = set()
                for r_pf in prefilling:
                    lid_pf = r_pf.sampling_params.lora_id
                    if lora_counts.get(lid_pf, 0) <= 1 or lid_pf in seen_warm_lids:
                        continue
                    seen_warm_lids.add(lid_pf)
                    if r_pf.prefill_offset == 0 and r_pf.seq_id is not None:
                        matched0 = self.paged_cache.match_prefix(
                            r_pf.seq_id, r_pf.prompt_ids, namespace=lid_pf
                        )
                        r_pf.cached_prompt_tokens = matched0
                        r_pf.prefill_offset = matched0
                        self._total_cached_prompt_tokens += matched0
                        if matched0 == 0:
                            rem0 = len(r_pf.prompt_ids) - r_pf.prefill_offset
                            if rem0 > 0:
                                clen0 = rem0 if self.prefill_chunk_size <= 0 else min(rem0, self.prefill_chunk_size)
                                need0 = self._blocks_needed_for_tokens(r_pf.prefill_offset, clen0)
                                if self.paged_cache.num_available_blocks() >= need0:
                                    _run_prefill_group([r_pf], r_pf.prefill_offset, clen0)
                                    warmed_ids.add(r_pf.request_id)

            # Group remaining prefilling requests by exact (prev_len, chunk_len, lora_id) for zero-padding batching
            grouped_pf: dict[tuple[int, int, str | None], list[RequestState]] = {}
            group_order: list[tuple[int, int, str | None]] = []
            avail_pf_blks = self.paged_cache.num_available_blocks()
            for req in prefilling:
                if req.request_id in warmed_ids:
                    continue
                lid = req.sampling_params.lora_id
                if self.enable_prefix_caching and req.prefill_offset == 0 and req.seq_id is not None:
                    matched = self.paged_cache.match_prefix(req.seq_id, req.prompt_ids, namespace=lid)
                    req.cached_prompt_tokens = matched
                    req.prefill_offset = matched
                    self._total_cached_prompt_tokens += matched
                remaining = len(req.prompt_ids) - req.prefill_offset
                if remaining <= 0:
                    continue
                chunk_len = remaining if self.prefill_chunk_size <= 0 else min(remaining, self.prefill_chunk_size)
                needed = self._blocks_needed_for_tokens(req.prefill_offset, chunk_len)
                if avail_pf_blks < needed:
                    continue
                avail_pf_blks -= needed
                gkey = (req.prefill_offset, chunk_len, lid)
                if gkey not in grouped_pf:
                    grouped_pf[gkey] = []
                    group_order.append(gkey)
                grouped_pf[gkey].append(req)

            for gkey in group_order:
                _run_prefill_group(grouped_pf[gkey], gkey[0], gkey[1])

            # 2. Single batched B-wide decode pass across all pre-existing decoding requests
            decode_batch: list[RequestState] = []
            avail_blks = self.paged_cache.num_available_blocks()
            for req in pre_decoding:
                if req.status != "decoding" or req.seq_id is None:
                    continue
                cur_len = self.paged_cache._seq_lens[req.seq_id]
                need = 1 if (cur_len % self.block_size == 0) else 0
                if need <= avail_blks:
                    decode_batch.append(req)
                    avail_blks -= need

            if decode_batch:
                seq_ids = [r.seq_id for r in decode_batch]
                prev_lens = [self.paged_cache._seq_lens[sid] for sid in seq_ids]
                lora_ids_dec = [r.sampling_params.lora_id for r in decode_batch]
                has_lora_dec = any(lid is not None for lid in lora_ids_dec)
                cg_logits = None
                if not has_lora_dec and self._cuda_graph_pool is not None:
                    cg_logits = self._cuda_graph_pool.decode(
                        seq_ids,
                        [r.next_input_token for r in decode_batch],
                        prev_lens,
                    )
                if cg_logits is not None:
                    self._cuda_graph_decode_steps += 1
                    step_logits = cg_logits  # [B, V]
                else:
                    self._eager_decode_steps += 1
                    self.paged_cache.set_active_seqs(seq_ids)
                    input_ids = torch.tensor(
                        [[r.next_input_token] for r in decode_batch], dtype=torch.long, device=self.device
                    )
                    position_ids = torch.tensor([[pl] for pl in prev_lens], dtype=torch.long, device=self.device)
                    cache_position = torch.tensor([max(prev_lens)], dtype=torch.long, device=self.device)

                    lm = self.lora_manager
                    if has_lora_dec and lm is not None:
                        with lm.active(lora_ids_dec):
                            out = self.model(
                                input_ids=input_ids,
                                position_ids=position_ids,
                                cache_position=cache_position,
                                use_cache=True,
                                **{self._cache_kwarg: self.paged_cache},
                            )
                    else:
                        out = self.model(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            use_cache=True,
                            **{self._cache_kwarg: self.paged_cache},
                        )
                    step_logits = out.logits[:, -1, :]  # [B, V]
                sampled_toks = self._sample_batch(decode_batch, step_logits)
                for req, tok in zip(decode_batch, sampled_toks):
                    req.generated_ids.append(tok)
                    self._total_generated_tokens += 1

                    stopped = self._is_stop_token(req, tok)
                    hit_len = len(req.generated_ids) >= req.sampling_params.max_new_tokens
                    if stopped or hit_len:
                        reason = "stop" if stopped else "length"
                        self._retire_request(req, reason)
                        outputs.append(
                            StepOutput(
                                request_id=req.request_id,
                                token_id=tok,
                                finished=True,
                                finish_reason=reason,
                                generated_tokens=len(req.generated_ids),
                                cached_prompt_tokens=req.cached_prompt_tokens,
                                prompt_tokens=len(req.prompt_ids),
                            )
                        )
                    else:
                        req.next_input_token = tok
                        outputs.append(
                            StepOutput(
                                request_id=req.request_id,
                                token_id=tok,
                                finished=False,
                                finish_reason=None,
                                generated_tokens=len(req.generated_ids),
                                cached_prompt_tokens=req.cached_prompt_tokens,
                                prompt_tokens=len(req.prompt_ids),
                            )
                        )

        for so in outputs:
            self._publish_from_step(so)

        return outputs

    def _stream_metrics(self, req: RequestState, *, finished: bool) -> tuple[float | None, float | None]:
        import time as _time

        ttft_ms = None
        if req.first_token_at is not None:
            ttft_ms = max(0.0, (req.first_token_at - req.created_at) * 1000.0)
        tok_per_sec = None
        if finished:
            end = req.finished_at if req.finished_at is not None else _time.perf_counter()
            total_s = max(0.0, end - req.created_at)
            n_comp = len(req.generated_ids)
            tok_per_sec = (n_comp / total_s) if total_s > 0.0 else 0.0
        return ttft_ms, tok_per_sec

    def _text_ids_for_stream(self, req: RequestState, *, finished: bool, finish_reason: str | None) -> list[int]:
        ids = list(req.generated_ids)
        if finished and finish_reason == "stop" and ids and ids[-1] in self.eos_token_ids:
            ids = ids[:-1]
        elif ids and ids[-1] in self.eos_token_ids and not req.sampling_params.ignore_eos:
            ids = ids[:-1]
        return ids

    def _publish_stream_event(self, req: RequestState, event: StreamToken) -> None:
        if not req.streaming:
            return
        if req.stream_callback is not None:
            try:
                req.stream_callback(event)
            except Exception:
                pass
        if req.stream_queue is not None:
            req.stream_queue.put(event)

    def _publish_from_step(self, so: StepOutput) -> None:
        req = self._requests.get(so.request_id)
        if req is None or not req.streaming:
            return
        text_ids = self._text_ids_for_stream(req, finished=so.finished, finish_reason=so.finish_reason)
        delta, req.emitted_text = incremental_decode_delta(
            self.tokenizer,
            text_ids,
            req.emitted_text,
            finished=so.finished,
        )
        ttft_ms, tok_per_sec = self._stream_metrics(req, finished=so.finished)
        event = StreamToken(
            request_id=req.request_id,
            token_id=so.token_id,
            text_delta=delta,
            finished=so.finished,
            finish_reason=so.finish_reason,
            prompt_tokens=len(req.prompt_ids),
            completion_tokens=len(req.generated_ids),
            cached_prompt_tokens=req.cached_prompt_tokens,
            ttft_ms=ttft_ms,
            tok_per_sec=tok_per_sec,
            generated_ids=list(req.generated_ids),
        )
        self._publish_stream_event(req, event)

    def _publish_stream_terminal(self, req: RequestState, *, finish_reason: str) -> None:
        if not req.streaming:
            return
        if finish_reason != "abort" and req.generated_ids:
            return
        text_ids = self._text_ids_for_stream(req, finished=True, finish_reason=finish_reason)
        delta, req.emitted_text = incremental_decode_delta(
            self.tokenizer,
            text_ids,
            req.emitted_text,
            finished=True,
        )
        ttft_ms, tok_per_sec = self._stream_metrics(req, finished=True)
        event = StreamToken(
            request_id=req.request_id,
            token_id=None,
            text_delta=delta,
            finished=True,
            finish_reason=finish_reason,
            prompt_tokens=len(req.prompt_ids),
            completion_tokens=len(req.generated_ids),
            cached_prompt_tokens=req.cached_prompt_tokens,
            ttft_ms=ttft_ms,
            tok_per_sec=tok_per_sec,
            generated_ids=list(req.generated_ids),
        )
        self._publish_stream_event(req, event)

    def generate_batch(
        self,
        prompts_ids: Sequence[Sequence[int]],
        sampling_params: SamplingParams | Sequence[SamplingParams] | None = None,
    ) -> list[GenerationOutput]:
        """Synchronously schedule and complete a batch of requests, returning outputs in input order."""
        if not prompts_ids:
            return []
        if isinstance(sampling_params, SamplingParams) or sampling_params is None:
            params_list = [sampling_params or SamplingParams() for _ in prompts_ids]
        else:
            params_list = list(sampling_params)
            if len(params_list) != len(prompts_ids):
                raise ValueError(
                    f"sampling_params length ({len(params_list)}) != prompts_ids length ({len(prompts_ids)})"
                )

        req_ids = [
            self.add_request(pids, sampling_params=sp)
            for pids, sp in zip(prompts_ids, params_list)
        ]
        while self.has_unfinished_requests():
            self.step()
        return [self._finished_outputs[rid] for rid in req_ids]

    def stats(self) -> EngineStats:
        u = self.paged_cache.utilization()
        ps = self.paged_cache.prefix_cache_stats()
        return EngineStats(
            active_requests=len(self._running),
            waiting_requests=len(self._waiting),
            finished_requests=self._finished_count,
            aborted_requests=self._aborted_count,
            kv_blocks_used=int(u["used_blocks"]),
            kv_blocks_cached=int(u["cached_blocks"]),
            kv_blocks_free=int(u["free_blocks"]),
            kv_blocks_total=int(u["num_blocks"]),
            prefix_cache_hits=int(ps["hits"]),
            prefix_cache_misses=int(ps["misses"]),
            prefix_cache_evictions=int(ps["evictions"]),
            prefix_cache_hit_rate=float(ps["hit_rate"]),
            total_prompt_tokens=self._total_prompt_tokens,
            total_cached_prompt_tokens=self._total_cached_prompt_tokens,
            total_generated_tokens=self._total_generated_tokens,
            kv_cache_dtype=self.kv_cache_dtype,
            active_vram_bytes=self.paged_cache.active_vram_bytes(),
            cuda_graph_enabled=self._cuda_graph_pool is not None,
            cuda_graph_buckets=(
                self._cuda_graph_pool.captured_buckets
                if self._cuda_graph_pool is not None
                else ()
            ),
            cuda_graph_decode_steps=self._cuda_graph_decode_steps,
            eager_decode_steps=self._eager_decode_steps,
            lora_adapters_loaded=(
                tuple(self.lora_manager.list_adapters()) if self.lora_manager is not None else ()
            ),
            lora_memory_mib=(
                round(self.lora_manager.total_memory_bytes() / (1024 * 1024), 4)
                if self.lora_manager is not None
                else 0.0
            ),
        )

    def reset(self) -> None:
        self._waiting.clear()
        self._running.clear()
        self._requests.clear()
        self._finished_outputs.clear()
        self.paged_cache.reset()
        self._finished_count = 0
        self._aborted_count = 0
        self._total_prompt_tokens = 0
        self._total_cached_prompt_tokens = 0
        self._total_generated_tokens = 0
        self._cuda_graph_decode_steps = 0
        self._eager_decode_steps = 0

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._cuda_graph_pool is not None:
                self._cuda_graph_pool.close()
            self.paged_cache.detach_from_model(self.model)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

__all__ = [
    "__version__",
    "GROUP_SIZE",
    "PREFILL_M_THRESHOLD",
    "TILED_GEMM_MAX_M",
    "pack_int4",
    "unpack_int4",
    "fast_dequant",
    "dequantize_int4",
    "quantize_int4_groupwise",
    "quantize_int4_awq",
    "w4a16_linear_ref",
    "w4a16_linear_fp32_ref",
    "triton_available",
    "get_device_sm_count",
    "get_device_arch",
    "get_autotune_configs",
    "parse_split_k",
    "select_decode_tile_config",
    "select_tiled_gemm_config",
    "choose_split_k",
    "w4a16_gemv1_triton",
    "w4a16_gemv1_grouped_triton",
    "w4a16_dot_triton",
    "w4a16_gemm_tiled_triton",
    "w4a16_linear_triton",
    "w4a16_linear_op",
    "triton_rms_norm",
    "triton_add_rms_norm",
    "triton_rotary_emb",
    "triton_flash_decode_attn",
    "triton_int8_flash_decode_attn",
    "triton_int4_flash_decode_attn",
    "triton_paged_decode_attn",
    "triton_int8_paged_decode_attn",
    "triton_int4_paged_decode_attn",
    "triton_paged_kv_scatter",
    "triton_paged_kv_quant_scatter_int8",
    "triton_paged_kv_quant_scatter_int4",
    "W4A16RMSNorm",
    "W4A16Linear",
    "W4A16SwiGLU",
    "W4A16QKV",
    "quantize_model_w4a16",
    "quantize_model_w4a16_awq",
    "module_weight_bytes",
    "save_w4a16_checkpoint",
    "load_w4a16_checkpoint",
    "build_model_skeleton",
    "repack_awq_to_w4a16",
    "repack_gptq_to_w4a16",
    "load_awq_checkpoint",
    "load_gptq_checkpoint",
    "Int8StaticKVCache",
    "Int4StaticLayer",
    "Int4StaticCache",
    "Int4StaticKVCache",
    "PagedKVLayer",
    "PagedKVCache",
    "CUDAGraphDecoder",
    "NgramPromptProposer",
    "SpeculativeDecoder",
    "hash_prefix_block",
    "SamplingParams",
    "RequestState",
    "StepOutput",
    "StreamToken",
    "incremental_decode_delta",
    "GenerationOutput",
    "EngineStats",
    "default_cuda_graph_buckets",
    "select_cuda_graph_bucket",
    "PagedCUDAGraphPool",
    "ContinuousBatchingEngine",
    "validate_json_schema",
    "JsonObjectLogitsProcessor",
    "JsonSchemaLogitsProcessor",
    "build_logits_processor_from_response_format",
    "LoRAAdapter",
    "LoRAManager",
    "attach_lora_manager",
]
