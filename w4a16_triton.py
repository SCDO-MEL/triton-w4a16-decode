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
  M == 1 : single-token GEMV kernel, no split-K (one launch, no partial buffer)
  M > 1  : tl.dot kernel with split-K partials reduced by torch.sum
"""
from __future__ import annotations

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


def fast_dequant(qweight, scales, zeros, group_size: int = GROUP_SIZE, dtype=torch.float16):
    """Materialize dense weights [K, N] with int32 nibble shifts (no int64 upcast)."""
    K8, N = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32).view(1, 8, 1)
    q = (qweight.unsqueeze(1) >> shifts) & 0xF
    K = K8 * 8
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
        x_ptr, qw_ptr, s_ptr, z_ptr, out_ptr,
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


def w4a16_dot_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None):
    """tl.dot split-K kernel, used for M > 1."""
    M, K = x.shape
    N = qweight.shape[1]
    cfg = dot_config(M, K, N)
    if config:
        cfg.update(config)
    BM, BN, BK, SK = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg["SPLIT_K"]
    grid = (triton.cdiv(N, BN), SK)
    if SK == 1:
        partial = torch.empty((M, N), device=x.device, dtype=x.dtype)
    else:
        partial = torch.empty((SK, M, N), device=x.device, dtype=torch.float32)
    _w4a16_kernel[grid](
        x, qweight, scales, zeros, partial,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        zeros.stride(0), zeros.stride(1),
        partial.stride(0) if SK > 1 else 0,
        partial.stride(-2), partial.stride(-1),
        GROUP=group_size,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    if SK > 1:
        return partial.sum(0).to(x.dtype)
    return partial


def w4a16_linear_triton(x, qweight, scales, zeros, group_size: int = GROUP_SIZE, config: dict | None = None, out=None):
    """Fused W4A16 linear: y = x @ dequant(qweight). x [M, K].

    M == 1 uses the no-split GEMV kernel; M > 1 uses the tl.dot split-K kernel.
    """
    if (not _HAS_TRITON) or (not x.is_cuda):
        return w4a16_linear_ref(x, qweight, scales, zeros, group_size)
    assert x.dim() == 2 and x.is_contiguous()
    M, K = x.shape
    assert qweight.shape[0] * 8 == K
    assert group_size % 8 == 0
    if M == 1 and (config is None or config.get("kernel", "gemv1") == "gemv1"):
        c = None if config is None else {k: v for k, v in config.items() if k != "kernel"}
        return w4a16_gemv1_triton(x, qweight, scales, zeros, group_size, config=c or None, out=out)
    return w4a16_dot_triton(x, qweight, scales, zeros, group_size, config=config)
