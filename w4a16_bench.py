#!/usr/bin/env python3
"""w4a16-bench: One-command GPU benchmark CLI for w4a16-triton INT4 kernels."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Sequence

PRESETS: dict[str, list[tuple[str, int, int]]] = {
    "qwen0.5b": [
        ("q_proj", 896, 896),
        ("k_proj", 896, 128),
        ("gate_up", 896, 4864),
        ("down_proj", 4864, 896),
    ],
    "qwen7b": [
        ("q_proj", 3584, 3584),
        ("k_proj", 3584, 512),
        ("gate_up", 3584, 18944),
        ("down_proj", 18944, 3584),
    ],
    "llama8b": [
        ("q_proj", 4096, 4096),
        ("k_proj", 4096, 1024),
        ("gate_up", 4096, 14336),
        ("down_proj", 14336, 4096),
    ],
}



QKV_PRESETS: dict[str, tuple[int, int, int, int, bool]] = {
    "qwen0.5b": (896, 896, 128, 128, True),
    "qwen7b": (3584, 3584, 512, 512, True),
    "llama8b": (4096, 4096, 1024, 1024, False),
}

RMSNORM_PRESETS: dict[str, int] = {
    "qwen0.5b": 896,
    "qwen7b": 3584,
    "llama8b": 4096,
}

ROPE_PRESETS: dict[str, tuple[int, int, int]] = {
    "qwen0.5b": (14, 2, 64),
    "qwen7b": (28, 4, 128),
    "llama8b": (32, 8, 128),
}

def parse_shapes(shapes_str: str) -> list[tuple[str, int, int]]:
    """Parse comma-separated KxN or label:KxN shape specs."""
    out: list[tuple[str, int, int]] = []
    for raw in shapes_str.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            label, dims = item.split(":", 1)
            label = label.strip()
        else:
            label, dims = "", item
        parts = dims.lower().split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid shape {item!r}; expected KxN (e.g. 4096x4096)")
        try:
            k, n = int(parts[0].strip()), int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer dimensions in shape {item!r}") from exc
        if k <= 0 or n <= 0:
            raise ValueError(f"Shape dimensions must be positive, got {k}x{n}")
        if not label:
            label = f"{k}x{n}"
        out.append((label, k, n))
    if not out:
        raise ValueError("No valid shapes provided")
    return out


def parse_seq_lens(seq_lens_str: str) -> list[int]:
    """Parse comma-separated positive KV cache lengths."""
    out: list[int] = []
    for raw in seq_lens_str.split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            v = int(item)
        except ValueError as exc:
            raise ValueError(f"invalid seq_len {item!r}") from exc
        if v <= 0:
            raise ValueError(f"seq_len must be positive, got {v}")
        out.append(v)
    if not out:
        raise ValueError("at least one seq_len must be provided")
    return out


def parse_batches(batch_str: str) -> list[int]:
    """Parse comma-separated positive batch sizes M."""
    out: list[int] = []
    for raw in batch_str.split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            val = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid batch size {item!r}") from exc
        if val <= 0:
            raise ValueError(f"Batch size must be positive, got {val}")
        out.append(val)
    if not out:
        raise ValueError("No valid batch sizes provided")
    return out


def resolve_shapes(preset: str, shapes_str: str | None) -> list[tuple[str, int, int]]:
    """Resolve benchmark shapes from --preset and optional --shapes."""
    if shapes_str:
        return parse_shapes(shapes_str)
    if preset == "custom":
        raise ValueError("--preset custom requires --shapes KxN,...")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(sorted(PRESETS))} or custom")
    return list(PRESETS[preset])


def effective_bytes(m: int, k: int, n: int, group_size: int, elem_bytes: int = 2) -> int:
    """Minimum memory traffic (bytes) for one W4A16 linear matmul [M, K] x [K, N]."""
    qweight_bytes = (k // 8) * n * 4
    n_groups = k // group_size
    scale_zero_bytes = 2 * n_groups * n * elem_bytes
    act_bytes = (m * k + m * n) * elem_bytes
    return qweight_bytes + scale_zero_bytes + act_bytes


SWIGLU_PRESETS: dict[str, tuple[int, int]] = {
    "qwen0.5b": (896, 4864),
    "qwen7b": (3584, 18944),
    "llama8b": (4096, 14336),
}


def resolve_kernel_mode(m: int, group_size: int = 128) -> str:
    """Return the active W4A16 kernel dispatch path for batch size M."""
    import w4a16_triton as w4
    if m <= 0:
        return "empty"
    if m == 1:
        return "gemv1"
    if m <= w4.PREFILL_M_THRESHOLD:
        return "dot"
    if m <= w4.TILED_GEMM_MAX_M and (group_size % 32 == 0):
        return "tiled_gemm"
    return "dequant_cublas"


def parse_split_k_arg(val: str) -> int | str:
    """Parse --split-k CLI flag ('auto' or positive integer like 1, 2, 4, 8)."""
    import w4a16_triton as w4
    return w4.parse_split_k(val)


def format_markdown_table(rows: Sequence[dict], *, include_compile: bool = False) -> str:
    """Render benchmark result rows as a crisp Markdown table."""
    include_mode = any("mode" in r for r in rows)
    include_split_k = any("split_k" in r for r in rows)
    headers = [
        "GPU",
        "Dtype",
        "Shape (KxN)",
        "M",
    ]
    if include_mode:
        headers.append("Mode")
    if include_split_k:
        headers.append("Split-K")
    headers.extend([
        "W4A16 (us)",
        "Eff. GB/s",
        "Eager (us)",
        "vs Eager",
    ])
    if include_compile:
        headers.extend(["Compile (us)", "vs Compile"])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        shape_label = f"{r['name']} ({r['K']}x{r['N']})" if r.get("name") and r["name"] != f"{r['K']}x{r['N']}" else f"{r['K']}x{r['N']}"
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            shape_label,
            str(r["M"]),
        ]
        if include_mode:
            cols.append(str(r.get("mode", "-")))
        if include_split_k:
            cols.append(str(r.get("split_k", "-")))
        cols.extend([
            f"{r['w4a16_us']:.1f}",
            f"{r['effective_gb_s']:.1f}",
            f"{r['eager_us']:.1f}",
            f"{r['speedup_vs_eager']:.2f}x",
        ])
        if include_compile:
            comp_us = r.get("compile_us")
            comp_sp = r.get("speedup_vs_compile")
            cols.append(f"{comp_us:.1f}" if comp_us is not None else "n/a")
            cols.append(f"{comp_sp:.2f}x" if comp_sp is not None else "n/a")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def format_swiglu_markdown_table(rows: Sequence[dict]) -> str:
    """Render W4A16SwiGLU vs separate gate+up+silu benchmark rows as Markdown."""
    headers = [
        "GPU",
        "Dtype",
        "MLP (K->N_inter)",
        "M",
        "Mode",
        "Fused SwiGLU (us)",
        "Separate W4A16 (us)",
        "vs Separate",
        "Eager Dense (us)",
        "vs Eager",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            f"{r['preset']} ({r['K']}->{r['N_inter']})",
            str(r["M"]),
            str(r["mode"]),
            f"{r['fused_us']:.1f}",
            f"{r['separate_us']:.1f}",
            f"{r['speedup_vs_separate']:.2f}x",
            f"{r['eager_us']:.1f}",
            f"{r['speedup_vs_eager']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_qkv_markdown_table(rows: Sequence[dict]) -> str:
    """Render W4A16QKV vs 3 separate W4A16Linear vs dense eager rows as Markdown."""
    headers = [
        "GPU",
        "Dtype",
        "QKV (K->Q+K+V)",
        "M",
        "Mode",
        "Fused QKV (us)",
        "Separate 3x W4A16 (us)",
        "vs Separate",
        "Eager Dense (us)",
        "vs Eager",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            f"{r['preset']} ({r['K']}->{r['q_dim']}+{r['k_dim']}+{r['v_dim']})",
            str(r["M"]),
            str(r["mode"]),
            f"{r['fused_us']:.1f}",
            f"{r['separate_us']:.1f}",
            f"{r['speedup_vs_separate']:.2f}x",
            f"{r['eager_us']:.1f}",
            f"{r['speedup_vs_eager']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_rmsnorm_markdown_table(rows: Sequence[dict]) -> str:
    """Render Triton RMSNorm vs PyTorch RMSNorm benchmark rows as Markdown."""
    headers = [
        "GPU",
        "Dtype",
        "Hidden (H)",
        "M",
        "Triton RMSNorm (us)",
        "PyTorch RMSNorm (us)",
        "Speedup",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            f"{r['preset']} ({r['H']})",
            str(r["M"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_rope_markdown_table(rows: Sequence[dict]) -> str:
    """Render Triton fused Q+K RoPE vs PyTorch apply_rotary_pos_emb rows as Markdown."""
    headers = [
        "GPU",
        "Dtype",
        "RoPE (Hq/Hkv/D)",
        "S",
        "Triton RoPE (us)",
        "PyTorch RoPE (us)",
        "Speedup",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            f"{r['preset']} ({r['H_q']}/{r['H_kv']}/{r['D']})",
            str(r["S"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_add_rmsnorm_markdown_table(rows: Sequence[dict]) -> str:
    """Render Triton fused Residual+RMSNorm vs unfused PyTorch add+RMSNorm rows as Markdown."""
    headers = [
        "GPU",
        "Dtype",
        "Hidden (H)",
        "M",
        "Triton Add+RMSNorm (us)",
        "PyTorch Unfused (us)",
        "Speedup",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["gpu"]),
            str(r["dtype"]),
            f"{r['preset']} ({r['H']})",
            str(r["M"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_flash_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format Triton Flash-Decode Attention vs PyTorch repeat_kv+SDPA rows as a Markdown table."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "B",
        "L",
        "Triton Flash-Decode (us)",
        "PyTorch repeat_kv+SDPA (us)",
        "Speedup vs PyTorch",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_int8_flash_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format native INT8 KV Flash-Decode vs Dequant+repeat_kv+SDPA rows as a Markdown table."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "B",
        "L",
        "INT8 Flash-Decode (us)",
        "Dequant+SDPA (us)",
        "Speedup",
        "KV VRAM Saved",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
            f"{r['kv_vram_savings_pct']:.1f}%",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_int4_flash_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format native INT4 KV Flash-Decode vs Dequant+repeat_kv+SDPA rows as a Markdown table."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "B",
        "L",
        "INT4 Flash-Decode (us)",
        "Dequant+SDPA (us)",
        "Speedup",
        "KV VRAM Saved",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
            f"{r['kv_vram_savings_pct']:.1f}%",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_paged_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format PagedAttention decode (non-contiguous physical blocks) vs PyTorch repeat_kv+SDPA rows as Markdown."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "Block",
        "B",
        "L",
        "Triton Paged (us)",
        "PyTorch SDPA (us)",
        "Speedup",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["block_size"]),
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_int8_paged_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format native INT8 PagedAttention decode (shuffled blocks) vs Dequant+repeat_kv+SDPA rows as Markdown."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "Block",
        "B",
        "L",
        "INT8 Paged (us)",
        "Dequant+SDPA (us)",
        "Speedup",
        "Pool VRAM Saved",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["block_size"]),
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
            f"{r['kv_vram_savings_pct']:.1f}%",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_int4_paged_decode_markdown_table(rows: Sequence[dict]) -> str:
    """Format native INT4 PagedAttention decode (shuffled blocks) vs Dequant+repeat_kv+SDPA rows as Markdown."""
    headers = [
        "Preset",
        "H_q/H_kv/D",
        "Block",
        "B",
        "L",
        "INT4 Paged (us)",
        "Dequant+SDPA (us)",
        "Speedup",
        "Pool VRAM Saved",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["preset"]),
            f"{r['H_q']}/{r['H_kv']}/{r['D']}",
            str(r["block_size"]),
            str(r["B"]),
            str(r["L"]),
            f"{r['triton_us']:.1f}",
            f"{r['pytorch_us']:.1f}",
            f"{r['speedup_vs_pytorch']:.2f}x",
            f"{r['kv_vram_savings_pct']:.1f}%",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return chr(10).join(lines)


def format_speculative_markdown_table(rows: Sequence[dict]) -> str:
    """Format SpeculativeDecoder benchmark rows as a GitHub-flavored Markdown table."""
    lines = [
        "### Lossless Speculative Decoding (N-gram Prompt-Lookup vs Baseline W4A16)",
        "",
        "| Prompt | Cache | Baseline tok/s | Spec tok/s | Speedup | Accept % | Tok/Step | Exact Match |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['prompt']} | {r['cache']} | {r['baseline_tok_s']:.2f} | "
            f"{r['spec_tok_s']:.2f} | **{r['speedup']:.2f}x** | "
            f"{r['acceptance_rate'] * 100.0:.1f}% | {r['mean_tokens_per_step']:.2f} | "
            f"{r['exact_match']} |"
        )
    return "\n".join(lines)


def format_continuous_batching_markdown_table(rows: Sequence[dict]) -> str:
    """Format ContinuousBatchingEngine (Eager + CUDA-Graph) vs Sequential benchmark rows as Markdown."""
    has_cg = any("cb_cg_tok_s" in r for r in rows)
    if not has_cg:
        header = (
            "| KV Dtype | Reqs (N) | Seq (tok/s) | CB (tok/s) | Speedup | "
            "Seq TTFT (ms) | CB TTFT (ms) | Prefix Hit | Peak KV (MiB) | Exact Match | Leaked |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        lines = [header, sep]
        for r in rows:
            lines.append(
                f"| {r['kv_cache_dtype']} | {r['num_requests']} | {r['seq_tok_s']:.2f} | "
                f"{r['cb_tok_s']:.2f} | {r['speedup']:.2f}x | {r['seq_ttft_ms']:.1f} | "
                f"{r['cb_ttft_ms']:.1f} | {100.0 * r['prefix_cache_hit_rate']:.1f}% | "
                f"{r['peak_kv_mib']:.2f} | {r['exact_match']} | {r['leaked_blocks']} |"
            )
        return "\n".join(lines)

    header = (
        "| KV Dtype | Reqs (N) | Seq (tok/s) | CB Eager (tok/s) | CB CG (tok/s) | "
        "CG vs Seq | CG vs Eager | Prefix Hit | Peak KV (MiB) | CG Steps | Exact Match | Leaked |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        cg_tok = r.get("cb_cg_tok_s")
        cg_str = f"{cg_tok:.2f}" if cg_tok is not None else "n/a"
        cg_seq = f"{r['cg_vs_seq_speedup']:.2f}x" if r.get("cg_vs_seq_speedup") is not None else "n/a"
        cg_eag = f"{r['cg_vs_eager_speedup']:.2f}x" if r.get("cg_vs_eager_speedup") is not None else "n/a"
        cg_steps = r.get("cg_decode_steps", 0)
        lines.append(
            f"| {r['kv_cache_dtype']} | {r['num_requests']} | {r['seq_tok_s']:.2f} | "
            f"{r['cb_tok_s']:.2f} | {cg_str} | {cg_seq} | {cg_eag} | "
            f"{100.0 * r['prefix_cache_hit_rate']:.1f}% | {r['peak_kv_mib']:.2f} | "
            f"{cg_steps} | {r['exact_match']} | {r['leaked_blocks']} |"
        )
    return "\n".join(lines)


def format_multi_lora_markdown_table(rows: Sequence[dict]) -> str:
    """Render a Markdown table for Multi-LoRA concurrent serving benchmarks."""
    header = (
        "| Mode | KV Dtype | Reqs (N) | Throughput (tok/s) | LoRA VRAM (MiB) | Prefix Hit | "
        "Exact Match | Cross-Adapter Isolation | Leaked Blocks |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['kv_cache_dtype']} | {r['num_requests']} | "
            f"{r['throughput_tok_s']:.2f} | {r['lora_vram_mib']:.2f} | "
            f"{r['prefix_hit_rate'] * 100.0:.1f}% | {r['exact_match_pct']:.1f}% | "
            f"{r['cross_adapter_isolation']} | {r['leaked_blocks']} |"
        )
    return chr(10).join(lines)


def format_structured_json_markdown_table(rows: Sequence[dict]) -> str:
    """Format structured JSON constrained-decoding benchmark rows as a Markdown table."""
    headers = [
        "Mode",
        "Requests",
        "Valid JSON",
        "Schema Pass",
        "Tok/s",
        "Leaked Blks",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['requests']} | {r['valid_json']} | "
            f"{r['schema_pass']} | {r['tok_s']:.2f} | {r['leaked_blocks']} |"
        )
    return "\n".join(lines)


def build_json_report(
    meta: dict,
    rows: Sequence[dict],
    swiglu_rows: Sequence[dict] | None = None,
    qkv_rows: Sequence[dict] | None = None,
    rmsnorm_rows: Sequence[dict] | None = None,
    rope_rows: Sequence[dict] | None = None,
    add_rmsnorm_rows: Sequence[dict] | None = None,
    flash_decode_rows: Sequence[dict] | None = None,
    int8_flash_decode_rows: Sequence[dict] | None = None,
    int4_flash_decode_rows: Sequence[dict] | None = None,
    paged_decode_rows: Sequence[dict] | None = None,
    int8_paged_decode_rows: Sequence[dict] | None = None,
    int4_paged_decode_rows: Sequence[dict] | None = None,
    speculative_rows: Sequence[dict] | None = None,
    continuous_batching_rows: Sequence[dict] | None = None,
    structured_json_rows: Sequence[dict] | None = None,
) -> dict:
    """Build structured JSON report payload."""
    payload = {
        "meta": dict(meta),
        "results": [dict(r) for r in rows],
    }
    if swiglu_rows is not None:
        payload["swiglu_results"] = [dict(r) for r in swiglu_rows]
    if qkv_rows is not None:
        payload["qkv_results"] = [dict(r) for r in qkv_rows]
    if rmsnorm_rows is not None:
        payload["rmsnorm_results"] = [dict(r) for r in rmsnorm_rows]
    if rope_rows is not None:
        payload["rope_results"] = [dict(r) for r in rope_rows]
    if add_rmsnorm_rows is not None:
        payload["add_rmsnorm_results"] = [dict(r) for r in add_rmsnorm_rows]
    if flash_decode_rows is not None:
        payload["flash_decode_results"] = [dict(r) for r in flash_decode_rows]
    if int8_flash_decode_rows is not None:
        payload["int8_flash_decode_results"] = [dict(r) for r in int8_flash_decode_rows]
    if int4_flash_decode_rows is not None:
        payload["int4_flash_decode_results"] = [dict(r) for r in int4_flash_decode_rows]
    if paged_decode_rows is not None:
        payload["paged_decode_results"] = [dict(r) for r in paged_decode_rows]
    if int8_paged_decode_rows is not None:
        payload["int8_paged_decode_results"] = [dict(r) for r in int8_paged_decode_rows]
    if int4_paged_decode_rows is not None:
        payload["int4_paged_decode_results"] = [dict(r) for r in int4_paged_decode_rows]
    if speculative_rows is not None:
        payload["speculative_results"] = [dict(r) for r in speculative_rows]
    if continuous_batching_rows is not None:
        payload["continuous_batching_results"] = [dict(r) for r in continuous_batching_rows]
    if structured_json_rows is not None:
        payload["structured_json_results"] = [dict(r) for r in structured_json_rows]
    return payload


def _bench_cuda_fn(fn, warmup: int, iters: int) -> float:
    """Benchmark a CUDA callable and return median latency in microseconds."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms) * 1000.0


def run_benchmark(args: argparse.Namespace) -> dict:
    """Execute the GPU benchmark suite and return the structured report."""
    import torch
    import torch.nn.functional as F
    import w4a16_triton as w4

    if not torch.cuda.is_available():
        raise RuntimeError("w4a16-bench requires a CUDA GPU (torch.cuda.is_available() is False)")

    shapes = resolve_shapes(args.preset, args.shapes)
    batches = parse_batches(args.batch)
    group_size = int(args.group_size)
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(f"--group-size must be a positive multiple of 8, got {group_size}")

    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if torch_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 is not supported on this CUDA device")

    split_k_mode = w4.parse_split_k(getattr(args, "split_k", "auto"))
    gpu_name = torch.cuda.get_device_name(0)
    sm_count = w4.get_device_sm_count(0)
    arch = w4.get_device_arch(0)
    rows: list[dict] = []

    with torch.inference_mode():
        for name, k, n in shapes:
            if k % group_size != 0:
                raise ValueError(f"Shape {name} ({k}x{n}): K={k} is not divisible by group_size={group_size}")
            w_dense = torch.randn((n, k), device="cuda", dtype=torch_dtype) * 0.02
            lin = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch_dtype)
            lin.weight.data.copy_(w_dense)
            q_mod = w4.W4A16Linear.from_linear(lin, group_size=group_size, split_k=split_k_mode)

            compiled_fn = None
            if args.compare_compile:
                def _dense_mm(x_in, w_in=w_dense):
                    return F.linear(x_in, w_in)
                compiled_fn = torch.compile(_dense_mm, mode='max-autotune')

            for m in batches:
                x = torch.randn((m, k), device="cuda", dtype=torch_dtype)

                w4_us = _bench_cuda_fn(lambda: q_mod(x), args.warmup, args.iters)
                eager_us = _bench_cuda_fn(lambda: F.linear(x, w_dense), args.warmup, args.iters)

                n_bytes = effective_bytes(m, k, n, group_size, elem_bytes=2)
                eff_gb_s = (n_bytes / (w4_us * 1e-6)) / 1e9 if w4_us > 0 else 0.0
                sp_eager = eager_us / w4_us if w4_us > 0 else 0.0

                tile_cfg = w4.select_decode_tile_config(m, k, n, group_size=group_size, sm_count=sm_count, arch=arch)
                resolved_sk = w4.choose_split_k(
                    m, k, n, group_size=group_size, block_n=tile_cfg["BLOCK_N"],
                    sm_count=sm_count, split_k=split_k_mode,
                )
                row: dict = {
                    "gpu": gpu_name,
                    "dtype": args.dtype,
                    "name": name,
                    "K": k,
                    "N": n,
                    "M": m,
                    "mode": resolve_kernel_mode(m, group_size=group_size),
                    "group_size": group_size,
                    "split_k": resolved_sk,
                    "w4a16_us": round(w4_us, 3),
                    "effective_gb_s": round(eff_gb_s, 3),
                    "eager_us": round(eager_us, 3),
                    "speedup_vs_eager": round(sp_eager, 3),
                }
                if compiled_fn is not None:
                    comp_us = _bench_cuda_fn(lambda: compiled_fn(x), max(args.warmup, 5), args.iters)
                    row["compile_us"] = round(comp_us, 3)
                    row["speedup_vs_compile"] = round(comp_us / w4_us, 3) if w4_us > 0 else 0.0
                rows.append(row)

            del w_dense, lin, q_mod
            torch.cuda.empty_cache()

    swiglu_rows: list[dict] | None = None
    if getattr(args, "swiglu", False):
        swiglu_rows = []
        if args.preset in SWIGLU_PRESETS:
            sk_k, sk_n = SWIGLU_PRESETS[args.preset]
            swiglu_specs = [(args.preset, sk_k, sk_n)]
        else:
            swiglu_specs = [(lbl, kk, nn) for (lbl, kk, nn) in shapes]
        with torch.inference_mode():
            for preset_lbl, k, n_inter in swiglu_specs:
                g_lin = torch.nn.Linear(k, n_inter, bias=False, device="cuda", dtype=torch_dtype)
                u_lin = torch.nn.Linear(k, n_inter, bias=False, device="cuda", dtype=torch_dtype)
                torch.nn.init.normal_(g_lin.weight, std=0.02)
                torch.nn.init.normal_(u_lin.weight, std=0.02)
                wg_dense = g_lin.weight.detach().clone()
                wu_dense = u_lin.weight.detach().clone()
                q_gate = w4.W4A16Linear.from_linear(g_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                q_up = w4.W4A16Linear.from_linear(u_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                q_fused = w4.W4A16SwiGLU.from_gate_up(g_lin, u_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                for m in batches:
                    x = torch.randn((m, k), device="cuda", dtype=torch_dtype)
                    fused_us = _bench_cuda_fn(lambda: q_fused(x), args.warmup, args.iters)
                    sep_us = _bench_cuda_fn(lambda: F.silu(q_gate(x)) * q_up(x), args.warmup, args.iters)
                    eager_us = _bench_cuda_fn(lambda: F.silu(F.linear(x, wg_dense)) * F.linear(x, wu_dense), args.warmup, args.iters)
                    swiglu_rows.append({
                        "gpu": gpu_name,
                        "dtype": args.dtype,
                        "preset": preset_lbl,
                        "K": k,
                        "N_inter": n_inter,
                        "M": m,
                        "mode": resolve_kernel_mode(m, group_size=group_size),
                        "fused_us": round(fused_us, 3),
                        "separate_us": round(sep_us, 3),
                        "speedup_vs_separate": round(sep_us / fused_us, 3) if fused_us > 0 else 0.0,
                        "eager_us": round(eager_us, 3),
                        "speedup_vs_eager": round(eager_us / fused_us, 3) if fused_us > 0 else 0.0,
                    })
                del g_lin, u_lin, wg_dense, wu_dense, q_gate, q_up, q_fused
                torch.cuda.empty_cache()

    qkv_rows: list[dict] | None = None
    if getattr(args, "qkv", False):
        qkv_rows = []
        if args.preset in QKV_PRESETS:
            qk, qq, qk_d, qv_d, q_bias = QKV_PRESETS[args.preset]
            qkv_specs = [(args.preset, qk, qq, qk_d, qv_d, q_bias)]
        else:
            qkv_specs = [(lbl, kk, nn, max(128, nn // 4), max(128, nn // 4), False) for (lbl, kk, nn) in shapes]
        with torch.inference_mode():
            for preset_lbl, k, q_dim, k_dim, v_dim, has_bias in qkv_specs:
                q_lin = torch.nn.Linear(k, q_dim, bias=has_bias, device="cuda", dtype=torch_dtype)
                k_lin = torch.nn.Linear(k, k_dim, bias=has_bias, device="cuda", dtype=torch_dtype)
                v_lin = torch.nn.Linear(k, v_dim, bias=has_bias, device="cuda", dtype=torch_dtype)
                torch.nn.init.normal_(q_lin.weight, std=0.02)
                torch.nn.init.normal_(k_lin.weight, std=0.02)
                torch.nn.init.normal_(v_lin.weight, std=0.02)
                wq_d, wk_d, wv_d = q_lin.weight.detach().clone(), k_lin.weight.detach().clone(), v_lin.weight.detach().clone()
                bq_d = q_lin.bias.detach().clone() if has_bias else None
                bk_d = k_lin.bias.detach().clone() if has_bias else None
                bv_d = v_lin.bias.detach().clone() if has_bias else None
                q_mod = w4.W4A16Linear.from_linear(q_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                k_mod = w4.W4A16Linear.from_linear(k_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                v_mod = w4.W4A16Linear.from_linear(v_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                qkv_fused = w4.W4A16QKV.from_linears(q_lin, k_lin, v_lin, group_size=group_size, split_k=split_k_mode).to("cuda")
                for m in batches:
                    x = torch.randn((m, k), device="cuda", dtype=torch_dtype)
                    fused_us = _bench_cuda_fn(lambda: qkv_fused(x), args.warmup, args.iters)
                    sep_us = _bench_cuda_fn(lambda: (q_mod(x), k_mod(x), v_mod(x)), args.warmup, args.iters)
                    eager_us = _bench_cuda_fn(
                        lambda: (F.linear(x, wq_d, bq_d), F.linear(x, wk_d, bk_d), F.linear(x, wv_d, bv_d)),
                        args.warmup, args.iters,
                    )
                    qkv_rows.append({
                        "gpu": gpu_name,
                        "dtype": args.dtype,
                        "preset": preset_lbl,
                        "K": k,
                        "q_dim": q_dim,
                        "k_dim": k_dim,
                        "v_dim": v_dim,
                        "bias": has_bias,
                        "M": m,
                        "mode": resolve_kernel_mode(m, group_size=group_size),
                        "fused_us": round(fused_us, 3),
                        "separate_us": round(sep_us, 3),
                        "speedup_vs_separate": round(sep_us / fused_us, 3) if fused_us > 0 else 0.0,
                        "eager_us": round(eager_us, 3),
                        "speedup_vs_eager": round(eager_us / fused_us, 3) if fused_us > 0 else 0.0,
                    })
                del q_lin, k_lin, v_lin, wq_d, wk_d, wv_d, q_mod, k_mod, v_mod, qkv_fused
                torch.cuda.empty_cache()

    rmsnorm_rows: list[dict] | None = None
    if getattr(args, "rmsnorm", False):
        rmsnorm_rows = []
        if args.preset in RMSNORM_PRESETS:
            rms_specs = [(args.preset, RMSNORM_PRESETS[args.preset])]
        else:
            seen_h: list[tuple[str, int]] = []
            for lbl, kk, _ in shapes:
                if all(hh != kk for _, hh in seen_h):
                    seen_h.append((lbl, kk))
            rms_specs = seen_h
        with torch.inference_mode():
            for preset_lbl, h_dim in rms_specs:
                w_norm = torch.ones(h_dim, device="cuda", dtype=torch_dtype)
                eps = 1e-6
                for m in batches:
                    x = torch.randn((m, h_dim), device="cuda", dtype=torch_dtype)
                    tri_us = _bench_cuda_fn(lambda: w4.triton_rms_norm(x, w_norm, eps), args.warmup, args.iters)
                    pt_us = _bench_cuda_fn(lambda: w4._rms_norm_ref(x, w_norm, eps), args.warmup, args.iters)
                    rmsnorm_rows.append({
                        "gpu": gpu_name,
                        "dtype": args.dtype,
                        "preset": preset_lbl,
                        "H": h_dim,
                        "M": m,
                        "triton_us": round(tri_us, 3),
                        "pytorch_us": round(pt_us, 3),
                        "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                    })
                del w_norm
                torch.cuda.empty_cache()

    rope_rows: list[dict] | None = None
    if getattr(args, "rope", False):
        rope_rows = []
        rope_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in rope_specs:
                for s_len in batches:
                    q = torch.randn((1, hq, s_len, d_head), device="cuda", dtype=torch_dtype)
                    k = torch.randn((1, hkv, s_len, d_head), device="cuda", dtype=torch_dtype)
                    cos = torch.randn((1, s_len, d_head), device="cuda", dtype=torch_dtype)
                    sin = torch.randn((1, s_len, d_head), device="cuda", dtype=torch_dtype)
                    tri_us = _bench_cuda_fn(lambda: w4.triton_rotary_emb(q, k, cos, sin), args.warmup, args.iters)
                    pt_us = _bench_cuda_fn(lambda: w4._rotary_emb_ref(q, k, cos, sin), args.warmup, args.iters)
                    rope_rows.append({
                        "gpu": gpu_name,
                        "dtype": args.dtype,
                        "preset": preset_lbl,
                        "H_q": hq,
                        "H_kv": hkv,
                        "D": d_head,
                        "S": s_len,
                        "triton_us": round(tri_us, 3),
                        "pytorch_us": round(pt_us, 3),
                        "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                    })
                torch.cuda.empty_cache()

    add_rmsnorm_rows: list[dict] | None = None
    if getattr(args, "add_rmsnorm", False):
        add_rmsnorm_rows = []
        if args.preset in RMSNORM_PRESETS:
            add_rms_specs = [(args.preset, RMSNORM_PRESETS[args.preset])]
        else:
            seen_h2: list[tuple[str, int]] = []
            for lbl, kk, _ in shapes:
                if all(hh != kk for _, hh in seen_h2):
                    seen_h2.append((lbl, kk))
            add_rms_specs = seen_h2
        with torch.inference_mode():
            for preset_lbl, h_dim in add_rms_specs:
                w_norm = torch.ones(h_dim, device="cuda", dtype=torch_dtype)
                eps = 1e-6
                for m in batches:
                    x = torch.randn((m, h_dim), device="cuda", dtype=torch_dtype)
                    res = torch.randn((m, h_dim), device="cuda", dtype=torch_dtype)
                    tri_us = _bench_cuda_fn(lambda: w4.triton_add_rms_norm(x, res, w_norm, eps), args.warmup, args.iters)
                    pt_us = _bench_cuda_fn(lambda: w4._add_rms_norm_ref(x, res, w_norm, eps), args.warmup, args.iters)
                    add_rmsnorm_rows.append({
                        "gpu": gpu_name,
                        "dtype": args.dtype,
                        "preset": preset_lbl,
                        "H": h_dim,
                        "M": m,
                        "triton_us": round(tri_us, 3),
                        "pytorch_us": round(pt_us, 3),
                        "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                    })
                del w_norm
                torch.cuda.empty_cache()

    meta = {
        "gpu": gpu_name,
        "sm_count": sm_count,
        "dtype": args.dtype,
        "preset": args.preset,
        "group_size": group_size,
        "split_k": split_k_mode,
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "compare_compile": bool(args.compare_compile),
        "torch_version": torch.__version__,
        "triton_available": w4.triton_available(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    flash_decode_rows: list[dict] | None = None
    if getattr(args, "flash_decode", False):
        flash_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                for b_sz in batches:
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_cache = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_cache = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_sdpa():
                            k_rep = k_cache.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_cache.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_flash_decode_attn(q_fd, k_cache, v_cache, lens_t),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_sdpa, args.warmup, args.iters)
                        flash_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                        })
                    del q_fd, k_cache, v_cache
                torch.cuda.empty_cache()

    int8_flash_decode_rows: list[dict] | None = None
    if getattr(args, "int8_flash_decode", False):
        int8_flash_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                for b_sz in batches:
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    k_min = k_fp.float().amin(dim=-1, keepdim=True)
                    k_max = k_fp.float().amax(dim=-1, keepdim=True)
                    k_scale = ((k_max - k_min) / 255.0).clamp_min(1e-6).to(torch_dtype)
                    k_zero = k_min.to(torch_dtype)
                    k_u8 = torch.round((k_fp.float() - k_zero.float()) / k_scale.float()).clamp_(0, 255).to(torch.uint8)
                    v_min = v_fp.float().amin(dim=-1, keepdim=True)
                    v_max = v_fp.float().amax(dim=-1, keepdim=True)
                    v_scale = ((v_max - v_min) / 255.0).clamp_min(1e-6).to(torch_dtype)
                    v_zero = v_min.to(torch_dtype)
                    v_u8 = torch.round((v_fp.float() - v_zero.float()) / v_scale.float()).clamp_(0, 255).to(torch.uint8)

                    fp16_bytes = (k_fp.numel() + v_fp.numel()) * k_fp.element_size()
                    int8_bytes = (
                        k_u8.numel() * k_u8.element_size()
                        + v_u8.numel() * v_u8.element_size()
                        + (k_scale.numel() + v_scale.numel() + k_zero.numel() + v_zero.numel()) * k_scale.element_size()
                    )
                    savings_pct = (1.0 - int8_bytes / fp16_bytes) * 100.0 if fp16_bytes > 0 else 0.0
                    del k_fp, v_fp

                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_dequant_sdpa():
                            k_dq = w4._dequant_kv_uint8_asym(k_u8, k_scale, k_zero)
                            v_dq = w4._dequant_kv_uint8_asym(v_u8, v_scale, v_zero)
                            k_rep = k_dq.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_dq.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_int8_flash_decode_attn(
                                q_fd, k_u8, v_u8, k_scale, v_scale, lens_t, k_zero=k_zero, v_zero=v_zero
                            ),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_dequant_sdpa, args.warmup, args.iters)
                        int8_flash_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                            "kv_vram_savings_pct": round(savings_pct, 2),
                        })
                    del q_fd, k_u8, v_u8, k_scale, v_scale, k_zero, v_zero
                torch.cuda.empty_cache()

    int4_flash_decode_rows: list[dict] | None = None
    if getattr(args, "int4_flash_decode", False):
        int4_flash_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                for b_sz in batches:
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    k_p, k_scale, k_zero = w4._quantize_kv_int4(k_fp, num_groups=1, quant_mode="asymmetric")
                    v_p, v_scale, v_zero = w4._quantize_kv_int4(v_fp, num_groups=1, quant_mode="asymmetric")

                    fp16_bytes = (k_fp.numel() + v_fp.numel()) * k_fp.element_size()
                    int4_bytes = (
                        k_p.numel() * k_p.element_size()
                        + v_p.numel() * v_p.element_size()
                        + (k_scale.numel() + v_scale.numel() + k_zero.numel() + v_zero.numel()) * k_scale.element_size()
                    )
                    savings_pct = (1.0 - int4_bytes / fp16_bytes) * 100.0 if fp16_bytes > 0 else 0.0
                    del k_fp, v_fp

                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_dequant_sdpa():
                            k_dq = w4._dequant_kv_int4_asym(k_p, k_scale, k_zero)
                            v_dq = w4._dequant_kv_int4_asym(v_p, v_scale, v_zero)
                            k_rep = k_dq.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_dq.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_int4_flash_decode_attn(
                                q_fd, k_p, v_p, k_scale, v_scale, lens_t, k_zero=k_zero, v_zero=v_zero
                            ),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_dequant_sdpa, args.warmup, args.iters)
                        int4_flash_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                            "kv_vram_savings_pct": round(savings_pct, 2),
                        })
                    del q_fd, k_p, v_p, k_scale, v_scale, k_zero, v_zero
                torch.cuda.empty_cache()

    paged_decode_rows: list[dict] | None = None
    if getattr(args, "paged_decode", False):
        paged_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        block_size = 16
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                max_blocks_per_seq = (max_l + block_size - 1) // block_size
                for b_sz in batches:
                    total_blocks = b_sz * max_blocks_per_seq
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_pool = torch.randn((total_blocks, hkv, block_size, d_head), device="cuda", dtype=torch_dtype)
                    v_pool = torch.randn((total_blocks, hkv, block_size, d_head), device="cuda", dtype=torch_dtype)
                    perm = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
                    block_tables = perm.view(b_sz, max_blocks_per_seq).contiguous()
                    k_contig = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_contig = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_sdpa():
                            k_rep = k_contig.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_contig.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_paged_decode_attn(q_fd, k_pool, v_pool, block_tables, lens_t),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_sdpa, args.warmup, args.iters)
                        paged_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "block_size": block_size,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                        })
                    del q_fd, k_pool, v_pool, block_tables, k_contig, v_contig
                torch.cuda.empty_cache()

    int8_paged_decode_rows: list[dict] | None = None
    if getattr(args, "int8_paged_decode", False):
        int8_paged_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        block_size = 16
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                max_blocks_per_seq = (max_l + block_size - 1) // block_size
                for b_sz in batches:
                    total_blocks = b_sz * max_blocks_per_seq
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    # Quantize into shuffled paged INT8 (uint8 asymmetric) pool
                    k_pool = torch.zeros((total_blocks, hkv, block_size, d_head), device="cuda", dtype=torch.uint8)
                    v_pool = torch.zeros_like(k_pool)
                    ks_pool = torch.ones((total_blocks, hkv, block_size, 1), device="cuda", dtype=torch_dtype)
                    vs_pool = torch.ones_like(ks_pool)
                    kz_pool = torch.zeros_like(ks_pool)
                    vz_pool = torch.zeros_like(ks_pool)
                    perm = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
                    block_tables = perm.view(b_sz, max_blocks_per_seq).contiguous()
                    # Build slot_mapping for all b_sz * max_l tokens
                    pos_idx = torch.arange(max_l, device="cuda", dtype=torch.int32)
                    lb_idx = pos_idx // block_size
                    off_idx = pos_idx % block_size
                    slot_map = (block_tables[:, lb_idx] * block_size + off_idx.unsqueeze(0)).reshape(-1)
                    w4.triton_paged_kv_quant_scatter_int8(
                        k_fp, v_fp, k_pool, v_pool, ks_pool, vs_pool, slot_map,
                        k_zero_pool=kz_pool, v_zero_pool=vz_pool,
                    )
                    # Contiguous INT8 baseline tensors for Dequant+repeat_kv+SDPA
                    kf = k_fp.float()
                    kmin, kmax = kf.amin(dim=-1, keepdim=True), kf.amax(dim=-1, keepdim=True)
                    k_scale = ((kmax - kmin) / 255.0).clamp_min(1e-6).to(torch_dtype)
                    k_zero = kmin.to(torch_dtype)
                    k_u8 = torch.round((kf - k_zero.float()) / k_scale.float()).clamp_(0.0, 255.0).to(torch.uint8)
                    vf = v_fp.float()
                    vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
                    v_scale = ((vmax - vmin) / 255.0).clamp_min(1e-6).to(torch_dtype)
                    v_zero = vmin.to(torch_dtype)
                    v_u8 = torch.round((vf - v_zero.float()) / v_scale.float()).clamp_(0.0, 255.0).to(torch.uint8)

                    fp16_pool_bytes = 2 * total_blocks * hkv * block_size * d_head * k_fp.element_size()
                    int8_pool_bytes = (
                        (k_pool.numel() + v_pool.numel()) * k_pool.element_size()
                        + (ks_pool.numel() + vs_pool.numel() + kz_pool.numel() + vz_pool.numel()) * ks_pool.element_size()
                    )
                    savings_pct = (1.0 - int8_pool_bytes / fp16_pool_bytes) * 100.0 if fp16_pool_bytes > 0 else 0.0
                    del k_fp, v_fp, kf, vf

                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_dequant_sdpa():
                            k_dq = w4._dequant_kv_uint8_asym(k_u8, k_scale, k_zero)
                            v_dq = w4._dequant_kv_uint8_asym(v_u8, v_scale, v_zero)
                            k_rep = k_dq.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_dq.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_int8_paged_decode_attn(
                                q_fd, k_pool, v_pool, ks_pool, vs_pool, block_tables, lens_t,
                                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
                            ),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_dequant_sdpa, args.warmup, args.iters)
                        int8_paged_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "block_size": block_size,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                            "kv_vram_savings_pct": round(savings_pct, 2),
                        })
                    del q_fd, k_pool, v_pool, ks_pool, vs_pool, kz_pool, vz_pool, block_tables
                    del k_u8, v_u8, k_scale, v_scale, k_zero, v_zero
                torch.cuda.empty_cache()

    int4_paged_decode_rows: list[dict] | None = None
    if getattr(args, "int4_paged_decode", False):
        int4_paged_decode_rows = []
        seq_lens = parse_seq_lens(getattr(args, "seq_lens", "128,512,1024,2048"))
        block_size = 16
        fd_specs = (
            [(args.preset, ROPE_PRESETS[args.preset])]
            if args.preset in ROPE_PRESETS
            else [("qwen0.5b", ROPE_PRESETS["qwen0.5b"]), ("llama8b", ROPE_PRESETS["llama8b"])]
        )
        with torch.inference_mode():
            for preset_lbl, (hq, hkv, d_head) in fd_specs:
                gqa_group = hq // hkv
                max_l = max(seq_lens)
                max_blocks_per_seq = (max_l + block_size - 1) // block_size
                for b_sz in batches:
                    total_blocks = b_sz * max_blocks_per_seq
                    q_fd = torch.randn((b_sz, hq, 1, d_head), device="cuda", dtype=torch_dtype)
                    k_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    v_fp = torch.randn((b_sz, hkv, max_l, d_head), device="cuda", dtype=torch_dtype)
                    k_pool = torch.zeros((total_blocks, hkv, block_size, d_head // 2), device="cuda", dtype=torch.uint8)
                    v_pool = torch.zeros_like(k_pool)
                    ks_pool = torch.ones((total_blocks, hkv, block_size, 1), device="cuda", dtype=torch_dtype)
                    vs_pool = torch.ones_like(ks_pool)
                    kz_pool = torch.zeros_like(ks_pool)
                    vz_pool = torch.zeros_like(ks_pool)
                    perm = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
                    block_tables = perm.view(b_sz, max_blocks_per_seq).contiguous()
                    pos_idx = torch.arange(max_l, device="cuda", dtype=torch.int32)
                    lb_idx = pos_idx // block_size
                    off_idx = pos_idx % block_size
                    slot_map = (block_tables[:, lb_idx] * block_size + off_idx.unsqueeze(0)).reshape(-1)
                    w4.triton_paged_kv_quant_scatter_int4(
                        k_fp, v_fp, k_pool, v_pool, ks_pool, vs_pool, slot_map,
                        k_zero_pool=kz_pool, v_zero_pool=vz_pool,
                    )
                    k_p, k_scale, k_zero = w4._quantize_kv_int4(k_fp, num_groups=1, quant_mode="asymmetric")
                    v_p, v_scale, v_zero = w4._quantize_kv_int4(v_fp, num_groups=1, quant_mode="asymmetric")

                    fp16_pool_bytes = 2 * total_blocks * hkv * block_size * d_head * k_fp.element_size()
                    int4_pool_bytes = (
                        (k_pool.numel() + v_pool.numel()) * k_pool.element_size()
                        + (ks_pool.numel() + vs_pool.numel() + kz_pool.numel() + vz_pool.numel()) * ks_pool.element_size()
                    )
                    savings_pct = (1.0 - int4_pool_bytes / fp16_pool_bytes) * 100.0 if fp16_pool_bytes > 0 else 0.0
                    del k_fp, v_fp

                    for l_cur in seq_lens:
                        lens_t = torch.full((b_sz,), l_cur, device="cuda", dtype=torch.int32)
                        mask_bool = (
                            torch.arange(max_l, device="cuda").view(1, 1, 1, max_l) < l_cur
                        ).expand(b_sz, 1, 1, max_l)

                        def _pt_dequant_sdpa():
                            k_dq = w4._dequant_kv_int4_asym(k_p, k_scale, k_zero)
                            v_dq = w4._dequant_kv_int4_asym(v_p, v_scale, v_zero)
                            k_rep = k_dq.repeat_interleave(gqa_group, dim=1)
                            v_rep = v_dq.repeat_interleave(gqa_group, dim=1)
                            return F.scaled_dot_product_attention(q_fd, k_rep, v_rep, attn_mask=mask_bool)

                        tri_us = _bench_cuda_fn(
                            lambda: w4.triton_int4_paged_decode_attn(
                                q_fd, k_pool, v_pool, ks_pool, vs_pool, block_tables, lens_t,
                                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
                            ),
                            args.warmup,
                            args.iters,
                        )
                        pt_us = _bench_cuda_fn(_pt_dequant_sdpa, args.warmup, args.iters)
                        int4_paged_decode_rows.append({
                            "gpu": gpu_name,
                            "dtype": args.dtype,
                            "preset": preset_lbl,
                            "H_q": hq,
                            "H_kv": hkv,
                            "D": d_head,
                            "block_size": block_size,
                            "B": b_sz,
                            "L": l_cur,
                            "max_len": max_l,
                            "triton_us": round(tri_us, 3),
                            "pytorch_us": round(pt_us, 3),
                            "speedup_vs_pytorch": round(pt_us / tri_us, 3) if tri_us > 0 else 0.0,
                            "kv_vram_savings_pct": round(savings_pct, 2),
                        })
                    del q_fd, k_pool, v_pool, ks_pool, vs_pool, kz_pool, vz_pool, block_tables
                    del k_p, v_p, k_scale, v_scale, k_zero, v_zero
                torch.cuda.empty_cache()

    speculative_rows: list[dict] | None = None
    if getattr(args, "speculative", False):
        if not getattr(args, "model", None):
            raise ValueError("--speculative requires --model <hf_model_or_local_path>")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        spec_rows: list[dict] = []
        device = torch.device('cuda')
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=(torch.bfloat16 if str(args.dtype).lower() in ('bf16', 'bfloat16') else torch.float16), device_map=None
        ).to("cuda").eval()
        w4.quantize_model_w4a16(mdl, group_size=int(args.group_size), fuse_all=True)
        spec_prompts = [
            (
                "code_refactor",
                "Refactor the following Python function to add type hints and preserve all variable names and logic:\n"
                "def compute_running_stats(values, window_size, include_variance=True):\n"
                "    running_totals = []\n"
                "    running_means = []\n"
                "    running_vars = []\n"
                "    for idx in range(len(values)):\n"
                "        start = max(0, idx - window_size + 1)\n"
                "        segment = values[start : idx + 1]\n"
                "        total = sum(segment)\n"
                "        mean = total / len(segment)\n"
                "        running_totals.append(total)\n"
                "        running_means.append(mean)\n"
                "        if include_variance:\n"
                "            var = sum((x - mean) ** 2 for x in segment) / len(segment)\n"
                "            running_vars.append(var)\n"
                "    return running_totals, running_means, running_vars\n"
                "\nRefactored code:\n",
            ),
            (
                "rag_extract",
                "Document:\n"
                "Project Aurora-7 achieved 118.57 tok/s with StaticCache, 125.57 tok/s with PagedKVCache, "
                "and 435.74 tok/s at batch size 4 with INT8 KV cache on RTX 4060. "
                "The INT4 KV cache reduced memory by 71.9% (from 24.00 MiB to 6.75 MiB). "
                "Repeat the exact benchmark summary verbatim from the document above:\n",
            ),
            (
                "summarize",
                "Summarize the key architectural components of a fused W4A16 Triton LLM inference engine "
                "covering INT4 weight packing, SwiGLU fusion, QKV fusion, RMSNorm, RoPE, and PagedAttention:\n",
            ),
        ]
        max_new = int(getattr(args, "speculative_tokens", 128))
        spec_k = int(getattr(args, "speculative_k", 5))
        with w4.CUDAGraphDecoder(mdl, max_cache_len=2048, use_flash_decode=True) as base_dec:
            base_outputs = {}
            base_tps = {}
            for pname, ptext in spec_prompts:
                ids = tok(ptext, return_tensors="pt")["input_ids"].to(device)
                base_dec.generate(ids, max_new_tokens=8, do_sample=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_b = base_dec.generate(ids, max_new_tokens=max_new, do_sample=False)
                torch.cuda.synchronize()
                dt_b = max(time.perf_counter() - t0, 1e-9)
                gen_b = out_b[0].tolist()
                base_outputs[pname] = gen_b
                base_tps[pname] = len(gen_b) / dt_b
        with w4.SpeculativeDecoder(
            mdl,
            max_cache_len=2048,
            num_draft_tokens=spec_k,
            use_paged_cache=False,
            use_flash_decode=True,
            use_cuda_graph=True,
        ) as spec_dec:
            for pname, ptext in spec_prompts:
                ids = tok(ptext, return_tensors="pt")["input_ids"].to(device)
                spec_dec.generate(ids, max_new_tokens=8, do_sample=False)
                out_s, stats = spec_dec.generate(ids, max_new_tokens=max_new, do_sample=False, return_stats=True)
                gen_s = out_s[0, ids.shape[1] :].tolist()
                gen_b = base_outputs[pname]
                n_cmp = min(len(gen_b), len(gen_s))
                n_match = sum(1 for a, c in zip(gen_b[:n_cmp], gen_s[:n_cmp]) if a == c)
                spec_rows.append(
                    {
                        "prompt": pname,
                        "cache": "StaticCache",
                        "baseline_tok_s": round(base_tps[pname], 2),
                        "spec_tok_s": round(float(stats["tokens_per_sec"]), 2),
                        "speedup": round(float(stats["tokens_per_sec"]) / max(base_tps[pname], 1e-9), 2),
                        "acceptance_rate": round(float(stats["acceptance_rate"]), 4),
                        "mean_tokens_per_step": round(float(stats["mean_tokens_per_step"]), 2),
                        "exact_match": f"{n_match}/{n_cmp}",
                        "generated_tokens": len(gen_s),
                        "target_forward_passes": int(stats["target_forward_passes"]),
                    }
                )
        speculative_rows = spec_rows

    continuous_batching_rows: list[dict] | None = None
    structured_json_rows: list[dict] | None = None
    if getattr(args, "continuous_batching", False):
        if not getattr(args, "model", None):
            raise ValueError("--continuous-batching requires --model <hf_id_or_local_path>")
        import time as _time
        from transformers import AutoModelForCausalLM, AutoTokenizer

        req_counts = [int(x.strip()) for x in str(getattr(args, "cb_requests", "4,8,16")).split(",") if x.strip()]
        kv_dtypes = [x.strip().lower() for x in str(getattr(args, "cb_kv_dtypes", "fp16,int8,int4")).split(",") if x.strip()]
        cb_chunk = int(getattr(args, "cb_prefill_chunk", 256))
        print(f"\nLoading {args.model} for ContinuousBatchingEngine benchmark (fuse_all=True)...", flush=True)
        cb_tok = AutoTokenizer.from_pretrained(args.model)
        cb_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype).to("cuda")
        w4.quantize_model_w4a16(cb_model, group_size=args.group_size, fuse_all=True)
        cb_model.eval()

        sys_prefix = (
            "You are a senior systems engineer specializing in GPU kernels, PyTorch, Triton, "
            "quantized LLM inference, memory bandwidth optimization, PagedAttention, and continuous batching. "
            "Provide concise, hardware-aware technical answers covering HBM bandwidth, SRAM tiling, "
            "Copy-on-Write prefix sharing, and kernel launch overhead.\n\n"
        )
        base_questions = [
            "Explain why W4A16 decode is memory-bandwidth bound on modern GPUs.",
            "What is the benefit of Copy-on-Write block-level prefix caching in PagedAttention?",
            "How does chunked prefill reduce tail latency for concurrent decode requests?",
            "Compare INT8 vs INT4 KV cache quantization trade-offs for long-context serving.",
            "Why does iteration-level batching outperform static micro-batching on mixed output lengths?",
            "How do GQA heads reduce KV cache memory footprint during long-context generation?",
            "What causes CUDA-Graph capture overhead and how does paged decoding help?",
            "Explain how LRU eviction prevents physical KV block leaks under memory pressure.",
        ]
        length_cycle = [32, 64, 48, 80]

        continuous_batching_rows = []
        for kv_dt in kv_dtypes:
            for n_reqs in req_counts:
                prompts = [
                    cb_tok.encode(
                        sys_prefix + f"Request #{i+1} Question: {base_questions[i % len(base_questions)]}\nAnswer:",
                        add_special_tokens=True,
                    )
                    for i in range(n_reqs)
                ]
                max_news = [length_cycle[i % len(length_cycle)] for i in range(n_reqs)]

                # Warmup
                with w4.ContinuousBatchingEngine(
                    cb_model, cb_tok, max_batch_size=n_reqs, kv_cache_dtype=kv_dt,
                    enable_prefix_caching=True, prefill_chunk_size=cb_chunk,
                ) as warm_eng:
                    warm_eng.generate_batch(prompts[:2], w4.SamplingParams(max_new_tokens=4, temperature=0.0, ignore_eos=True))
                torch.cuda.synchronize()

                # 1. Sequential baseline (B=1, no prefix caching)
                seq_outs = []
                torch.cuda.synchronize()
                t0 = _time.perf_counter()
                with w4.ContinuousBatchingEngine(
                    cb_model, cb_tok, max_batch_size=1, kv_cache_dtype=kv_dt,
                    enable_prefix_caching=False, prefill_chunk_size=cb_chunk,
                ) as seq_eng:
                    for p, m in zip(prompts, max_news):
                        o = seq_eng.generate_batch([p], w4.SamplingParams(max_new_tokens=m, temperature=0.0, ignore_eos=True))[0]
                        seq_outs.append(o)
                torch.cuda.synchronize()
                seq_s = _time.perf_counter() - t0
                seq_gen_toks = sum(o.generated_tokens for o in seq_outs)
                seq_tok_s = seq_gen_toks / max(seq_s, 1e-9)
                seq_ttft_ms = 1000.0 * sum(o.ttft_s for o in seq_outs) / max(len(seq_outs), 1)

                # 2. ContinuousBatchingEngine (B=N, prefix caching + chunked prefill)
                peak_active_bytes = 0
                torch.cuda.synchronize()
                t1 = _time.perf_counter()
                with w4.ContinuousBatchingEngine(
                    cb_model, cb_tok, max_batch_size=n_reqs, kv_cache_dtype=kv_dt,
                    enable_prefix_caching=True, prefill_chunk_size=cb_chunk,
                ) as cb_eng:
                    rids = [
                        cb_eng.add_request(p, w4.SamplingParams(max_new_tokens=m, temperature=0.0, ignore_eos=True))
                        for p, m in zip(prompts, max_news)
                    ]
                    while cb_eng.has_unfinished_requests():
                        cb_eng.step()
                        av = cb_eng.paged_cache.active_vram_bytes()
                        if av > peak_active_bytes:
                            peak_active_bytes = av
                    cb_outs = [cb_eng._finished_outputs[rid] for rid in rids]
                    cb_st = cb_eng.stats()
                torch.cuda.synchronize()
                cb_s = _time.perf_counter() - t1
                cb_gen_toks = sum(o.generated_tokens for o in cb_outs)
                cb_tok_s = cb_gen_toks / max(cb_s, 1e-9)
                cb_ttft_ms = 1000.0 * sum(o.ttft_s for o in cb_outs) / max(len(cb_outs), 1)

                # 3. ContinuousBatchingEngine with Multi-Bucket CUDA-Graph Pool
                run_cg = not bool(getattr(args, "cb_no_cuda_graph", False))
                cb_cg_tok_s = None
                cb_cg_ttft_ms = None
                cg_steps = 0
                cg_leaked = 0
                cg_exact_num = 0
                cg_exact_den = 0
                cg_buckets_captured: list[int] = []
                if run_cg:
                    with w4.ContinuousBatchingEngine(
                        cb_model, cb_tok, max_batch_size=n_reqs, kv_cache_dtype=kv_dt,
                        enable_prefix_caching=True, prefill_chunk_size=cb_chunk,
                        enable_cuda_graph=True, cuda_graph_capture_mode="eager",
                    ) as cg_eng:
                        cg_eng.generate_batch(prompts[:1], w4.SamplingParams(max_new_tokens=2, temperature=0.0, ignore_eos=True))
                        cg_eng.reset()
                        torch.cuda.synchronize()
                        t2 = _time.perf_counter()
                        cg_rids = [
                            cg_eng.add_request(p, w4.SamplingParams(max_new_tokens=m, temperature=0.0, ignore_eos=True))
                            for p, m in zip(prompts, max_news)
                        ]
                        while cg_eng.has_unfinished_requests():
                            cg_eng.step()
                            av = cg_eng.paged_cache.active_vram_bytes()
                            if av > peak_active_bytes:
                                peak_active_bytes = av
                        torch.cuda.synchronize()
                        cg_s = _time.perf_counter() - t2
                        cg_outs = [cg_eng._finished_outputs[rid] for rid in cg_rids]
                        cg_st = cg_eng.stats()
                    cg_gen_toks = sum(o.generated_tokens for o in cg_outs)
                    cb_cg_tok_s = cg_gen_toks / max(cg_s, 1e-9)
                    cb_cg_ttft_ms = 1000.0 * sum(o.ttft_s for o in cg_outs) / max(len(cg_outs), 1)
                    cg_steps = cg_st.cuda_graph_decode_steps
                    cg_leaked = cg_st.kv_blocks_used
                    cg_buckets_captured = list(cg_st.cuda_graph_buckets)
                    cg_exact_num = sum(
                        a == b
                        for e_o, g_o in zip(cb_outs, cg_outs)
                        for a, b in zip(e_o.generated_ids, g_o.generated_ids)
                    )
                    cg_exact_den = sum(len(e_o.generated_ids) for e_o in cb_outs)

                # Exact-match check on B=1 prefix-cached vs sequential for first 2 prompts (same chunk=64)
                with w4.ContinuousBatchingEngine(
                    cb_model, cb_tok, max_batch_size=1, kv_cache_dtype=kv_dt,
                    enable_prefix_caching=False, prefill_chunk_size=64,
                ) as ref64_eng:
                    ref64 = [
                        ref64_eng.generate_batch([prompts[i]], w4.SamplingParams(max_new_tokens=max_news[i], temperature=0.0, ignore_eos=True))[0]
                        for i in range(min(2, n_reqs))
                    ]
                with w4.ContinuousBatchingEngine(
                    cb_model, cb_tok, max_batch_size=1, kv_cache_dtype=kv_dt,
                    enable_prefix_caching=True, prefill_chunk_size=64,
                ) as pc64_eng:
                    pc64 = [
                        pc64_eng.generate_batch([prompts[i]], w4.SamplingParams(max_new_tokens=max_news[i], temperature=0.0, ignore_eos=True))[0]
                        for i in range(min(2, n_reqs))
                    ]
                exact_num = sum(
                    a == b
                    for ref_o, pc_o in zip(ref64, pc64)
                    for a, b in zip(ref_o.generated_ids, pc_o.generated_ids)
                )
                exact_den = sum(len(o.generated_ids) for o in ref64)

                continuous_batching_rows.append({
                    "kv_cache_dtype": kv_dt,
                    "num_requests": n_reqs,
                    "total_generated_tokens": cb_gen_toks,
                    "seq_tok_s": round(seq_tok_s, 2),
                    "cb_tok_s": round(cb_tok_s, 2),
                    "speedup": round(cb_tok_s / max(seq_tok_s, 1e-9), 2),
                    "seq_ttft_ms": round(seq_ttft_ms, 2),
                    "cb_ttft_ms": round(cb_ttft_ms, 2),
                    "prefix_cache_hit_rate": round(cb_st.prefix_cache_hit_rate, 4),
                    "cached_prompt_tokens": cb_st.total_cached_prompt_tokens,
                    "total_prompt_tokens": cb_st.total_prompt_tokens,
                    "peak_kv_mib": round(peak_active_bytes / (1024 * 1024), 3),
                    "exact_match": f"{cg_exact_num}/{cg_exact_den}" if run_cg else f"{exact_num}/{exact_den}",
                    "prefix_exact_match": f"{exact_num}/{exact_den}",
                    "leaked_blocks": max(cb_st.kv_blocks_used, cg_leaked),
                    **(
                        {
                            "cb_cg_tok_s": round(cb_cg_tok_s, 2),
                            "cb_cg_ttft_ms": round(cb_cg_ttft_ms, 2),
                            "cg_vs_seq_speedup": round(cb_cg_tok_s / max(seq_tok_s, 1e-9), 2),
                            "cg_vs_eager_speedup": round(cb_cg_tok_s / max(cb_tok_s, 1e-9), 2),
                            "cg_decode_steps": cg_steps,
                            "cg_buckets": cg_buckets_captured,
                        }
                        if run_cg and cb_cg_tok_s is not None
                        else {}
                    ),
                })

        print("\n## ContinuousBatchingEngine vs Sequential (PagedKV + CoW Prefix Caching)\n")
        print(format_continuous_batching_markdown_table(continuous_batching_rows))
        del cb_model
        torch.cuda.empty_cache()


    if getattr(args, "multi_lora", False):
        if not args.model:
            raise ValueError("--multi-lora requires --model <hf_id_or_local_path>")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        rank = max(1, int(getattr(args, "lora_rank", 16)))
        num_adapters = max(2, int(getattr(args, "lora_num_adapters", 4)))
        n_reqs = max(num_adapters, int(getattr(args, "lora_requests", 16)))
        kv_dtypes = [x.strip().lower() for x in str(getattr(args, "lora_kv_dtypes", "fp16,int4")).split(",") if x.strip()]
        max_new = 64

        print(f"{chr(10)}[w4a16-bench] Loading {args.model} for --multi-lora (rank={rank}, adapters={num_adapters}, N={n_reqs})...")
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype).to("cuda")
        mdl.eval()
        w4.quantize_model_w4a16(mdl, group_size=args.group_size, fuse_all=True)
        lm = w4.attach_lora_manager(mdl)
        adapters = []
        for idx_a in range(num_adapters):
            ad = w4.LoRAAdapter.random_for_model(
                mdl,
                f"adapter_{idx_a}",
                rank=rank,
                alpha=float(rank * 2),
                seed=100 + idx_a,
                init_scale=0.015,
            )
            lm.register_adapter(ad)
            adapters.append(ad)
        single_lora_mib = adapters[0].memory_bytes() / (1024 * 1024)
        all_lora_mib = lm.total_memory_bytes() / (1024 * 1024)

        sys_prefix = (
            "You are a concise technical assistant specializing in GPU kernels, quantized LLM serving, "
            "memory bandwidth optimization, and systems engineering. Answer directly in plain text. "
        )
        questions = [
            "Explain why INT4 weight quantization speeds up single-token LLM decode.",
            "Summarize how PagedAttention eliminates KV cache fragmentation.",
            "Describe how Copy-on-Write prefix caching shares system prompts across tenants.",
            "Explain why LoRA adapters add minimal VRAM overhead for multi-tenant serving.",
        ]
        prompt_ids_list = [
            tok.encode(sys_prefix + f"Question {i + 1}: " + questions[i % len(questions)], add_special_tokens=True)
            for i in range(n_reqs)
        ]

        # Direct forward-pass logit equivalence check: mixed [adapter_0..adapter_{K-1}] vs isolated B=1 per adapter
        probe_t = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            iso_l = []
            for ad in adapters:
                with lm.active([ad.name]):
                    iso_l.append(mdl(input_ids=probe_t).logits[0, -1, :])
            with lm.active([ad.name for ad in adapters]):
                mix_l = mdl(input_ids=probe_t.expand(num_adapters, -1).contiguous()).logits[:, -1, :]
            logit_max_diff = max(float((iso_l[i] - mix_l[i]).abs().max().item()) for i in range(num_adapters))
        print(f"[w4a16-bench] Direct mixed vs isolated Multi-LoRA prefill logit max_abs_diff = {logit_max_diff:.6f}")

        multi_lora_rows: list[dict] = []
        for kvd in kv_dtypes:
            # Verify distinct outputs on identical probe prompt across Base + all adapters
            iso_probe_eng = w4.ContinuousBatchingEngine(
                mdl,
                tokenizer=tok,
                max_batch_size=1,
                max_num_blocks=256,
                block_size=16,
                kv_cache_dtype=kvd,
                enable_prefix_caching=False,
                enable_cuda_graph=False,
                lora_manager=lm,
            )
            probe_outputs: dict[str | None, list[int]] = {}
            try:
                for lid in [None] + [ad.name for ad in adapters]:
                    out_p = iso_probe_eng.generate_batch(
                        [prompt_ids_list[0]],
                        sampling_params=w4.SamplingParams(max_new_tokens=32, temperature=0.0, lora_id=lid),
                    )[0]
                    probe_outputs[lid] = list(out_p.generated_ids)
            finally:
                iso_probe_eng.close()
            distinct_probe = len({tuple(v) for v in probe_outputs.values()})
            isolation_ok = distinct_probe == len(probe_outputs)

            modes = [
                ("Base (CUDA-Graph)", [None] * n_reqs, 0.0, True),
                (f"Single-LoRA (r={rank})", [adapters[0].name] * n_reqs, single_lora_mib, True),
                (
                    f"Multi-LoRA ({num_adapters}xr={rank} mixed)",
                    [adapters[i % num_adapters].name for i in range(n_reqs)],
                    all_lora_mib,
                    True,
                ),
            ]
            for mode_label, lids, lora_mib, use_cg in modes:
                sps = [
                    w4.SamplingParams(max_new_tokens=max_new, temperature=0.0, lora_id=lid)
                    for lid in lids
                ]
                # Reference run (eager, same batch size, prefix caching enabled for CG comparison or disabled for CoW check)
                ref_eng = w4.ContinuousBatchingEngine(
                    mdl,
                    tokenizer=tok,
                    max_batch_size=n_reqs,
                    max_num_blocks=1024,
                    block_size=16,
                    kv_cache_dtype=kvd,
                    enable_prefix_caching=True,
                    prefill_chunk_size=256,
                    enable_cuda_graph=False,
                    lora_manager=lm,
                )
                try:
                    ref_outs = ref_eng.generate_batch(prompt_ids_list, sampling_params=sps)
                    refs = [list(o.generated_ids) for o in ref_outs]
                finally:
                    ref_eng.close()

                eng = w4.ContinuousBatchingEngine(
                    mdl,
                    tokenizer=tok,
                    max_batch_size=n_reqs,
                    max_num_blocks=1024,
                    block_size=16,
                    kv_cache_dtype=kvd,
                    enable_prefix_caching=True,
                    prefill_chunk_size=256,
                    enable_cuda_graph=use_cg,
                    cuda_graph_capture_mode="eager",
                    lora_manager=lm,
                )
                try:
                    eng.generate_batch(
                        [prompt_ids_list[0]],
                        sampling_params=w4.SamplingParams(max_new_tokens=4, temperature=0.0, lora_id=lids[0]),
                    )
                    eng.reset()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    outs = eng.generate_batch(prompt_ids_list, sampling_params=sps)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t0
                    st = eng.stats()

                    gen_toks = sum(o.generated_tokens for o in outs)
                    tok_s = gen_toks / max(elapsed, 1e-9)
                    matched_toks = 0
                    total_toks = 0
                    for o, ref_ids in zip(outs, refs):
                        total_toks += len(ref_ids)
                        matched_toks += sum(1 for a, b in zip(o.generated_ids, ref_ids) if a == b)
                    exact_pct = 100.0 * matched_toks / max(total_toks, 1)

                    iso_str = f"PASS ({distinct_probe}/{len(probe_outputs)} distinct)" if isolation_ok else "FAIL"
                    if "Multi-LoRA" in mode_label:
                        eng.reset()
                        p_same = prompt_ids_list[0]
                        same_sps = [
                            w4.SamplingParams(max_new_tokens=32, temperature=0.0, lora_id=ad.name)
                            for ad in adapters
                        ]
                        same_outs = eng.generate_batch([p_same] * num_adapters, sampling_params=same_sps)
                        st_iso = eng.stats()
                        no_cross_hit = all(o.cached_prompt_tokens == 0 for o in same_outs)
                        distinct_mix = len({tuple(o.generated_ids) for o in same_outs}) == num_adapters
                        iso_str = (
                            f"PASS ({distinct_probe}/{len(probe_outputs)} distinct, 0 cross-hit)"
                            if (isolation_ok and no_cross_hit and distinct_mix)
                            else f"FAIL (distinct={distinct_probe}, no_cross_hit={no_cross_hit}, distinct_mix={distinct_mix})"
                        )
                        leaked = st_iso.kv_blocks_used
                    else:
                        leaked = st.kv_blocks_used

                    multi_lora_rows.append(
                        {
                            "mode": mode_label,
                            "kv_cache_dtype": kvd,
                            "num_requests": n_reqs,
                            "throughput_tok_s": round(tok_s, 2),
                            "lora_vram_mib": round(lora_mib, 2),
                            "prefix_hit_rate": round(st.prefix_cache_hit_rate, 4),
                            "exact_match_pct": round(exact_pct, 2),
                            "exact_matched_tokens": matched_toks,
                            "exact_total_tokens": total_toks,
                            "cross_adapter_isolation": iso_str,
                            "leaked_blocks": leaked,
                        }
                    )
                finally:
                    eng.close()

        print()
        print(format_multi_lora_markdown_table(multi_lora_rows))
        report = {
            "version": w4.__version__,
            "model": args.model,
            "logit_max_abs_diff": round(logit_max_diff, 6),
            "multi_lora": multi_lora_rows,
        }
        if args.json:
            out_path = os.path.abspath(args.json)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8", newline=chr(10)) as f:
                json.dump(report, f, indent=2)
                f.write(chr(10))
            print(f"{chr(10)}Saved JSON report to {out_path}")
        return report

    if getattr(args, "structured_json", False):
        structured_json_rows = []
        if not args.model:
            raise ValueError("--structured-json requires --model <hf-id-or-local-path>")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        sj_tok = AutoTokenizer.from_pretrained(args.model, local_files_only=os.path.isdir(args.model))
        sj_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            local_files_only=os.path.isdir(args.model),
        ).to("cuda").eval()
        w4.quantize_model_w4a16(sj_model, group_size=int(args.group_size), fuse_all=True)

        sj_schema = {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                "retries": {"type": "integer"},
                "enabled": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "meta": {
                    "type": "object",
                    "properties": {"owner": {"type": "string"}, "version": {"type": "integer"}},
                    "required": ["owner", "version"],
                    "additionalProperties": False,
                },
            },
            "required": ["service", "priority", "retries", "enabled", "tags", "meta"],
            "additionalProperties": False,
        }

        sj_eng = w4.ContinuousBatchingEngine(
            sj_model,
            sj_tok,
            max_batch_size=8,
            max_num_blocks=256,
            block_size=16,
            kv_cache_dtype="fp16",
            enable_prefix_caching=True,
            enable_cuda_graph=not bool(getattr(args, "cb_no_cuda_graph", False)),
            cuda_graph_capture_mode="eager",
        )
        prompts_sj = [
            sj_tok.encode(
                f"Return ONLY a JSON object describing service #{i} with priority, retries, enabled, tags, and meta(owner, version).",
                add_special_tokens=False,
            )
            for i in range(8)
        ]
        params_sj = [
            w4.SamplingParams(
                max_new_tokens=96,
                temperature=0.0,
                response_format=(
                    {"type": "json_object"}
                    if i % 2 == 0
                    else {"type": "json_schema", "json_schema": {"name": "service_cfg", "schema": sj_schema, "strict": True}}
                ),
            )
            for i in range(8)
        ]
        torch.cuda.synchronize()
        t_sj0 = time.perf_counter()
        sj_outs = sj_eng.generate_batch(prompts_sj, sampling_params=params_sj)
        torch.cuda.synchronize()
        t_sj = time.perf_counter() - t_sj0
        st_sj = sj_eng.stats()

        valid_json_cnt = 0
        schema_pass_cnt = 0
        schema_total_cnt = 0
        tot_sj_toks = 0
        for i, o in enumerate(sj_outs):
            tot_sj_toks += o.generated_tokens
            txt = (o.text or "").strip()
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    valid_json_cnt += 1
                    if i % 2 == 1:
                        schema_total_cnt += 1
                        ok, _ = w4.validate_json_schema(parsed, sj_schema)
                        if ok:
                            schema_pass_cnt += 1
                elif i % 2 == 1:
                    schema_total_cnt += 1
            except Exception:
                if i % 2 == 1:
                    schema_total_cnt += 1

        structured_json_rows.append({
            "mode": "mixed json_object + json_schema",
            "requests": len(sj_outs),
            "valid_json": f"{valid_json_cnt}/{len(sj_outs)}",
            "schema_pass": f"{schema_pass_cnt}/{schema_total_cnt}",
            "tok_s": round(tot_sj_toks / max(t_sj, 1e-9), 2),
            "leaked_blocks": st_sj.kv_blocks_used,
        })
        print("\n## Native OpenAI Structured Outputs (ContinuousBatchingEngine)\n")
        print(format_structured_json_markdown_table(structured_json_rows))
        del sj_model
        torch.cuda.empty_cache()

    report = build_json_report(
        meta,
        rows,
        swiglu_rows=swiglu_rows,
        qkv_rows=qkv_rows,
        rmsnorm_rows=rmsnorm_rows,
        rope_rows=rope_rows,
        add_rmsnorm_rows=add_rmsnorm_rows,
        flash_decode_rows=flash_decode_rows,
        int8_flash_decode_rows=int8_flash_decode_rows,
        int4_flash_decode_rows=int4_flash_decode_rows,
        paged_decode_rows=paged_decode_rows,
        int8_paged_decode_rows=int8_paged_decode_rows,
        int4_paged_decode_rows=int4_paged_decode_rows,
        speculative_rows=speculative_rows,
        continuous_batching_rows=continuous_batching_rows,
        structured_json_rows=structured_json_rows,
    )
    print(format_markdown_table(rows, include_compile=bool(args.compare_compile)))
    if swiglu_rows:
        print()
        print(format_swiglu_markdown_table(swiglu_rows))
    if qkv_rows:
        print()
        print(format_qkv_markdown_table(qkv_rows))
    if rmsnorm_rows:
        print()
        print(format_rmsnorm_markdown_table(rmsnorm_rows))
    if rope_rows:
        print()
        print(format_rope_markdown_table(rope_rows))
    if add_rmsnorm_rows:
        print()
        print(format_add_rmsnorm_markdown_table(add_rmsnorm_rows))
    if flash_decode_rows:
        print()
        print(format_flash_decode_markdown_table(flash_decode_rows))
    if int8_flash_decode_rows:
        print()
        print(format_int8_flash_decode_markdown_table(int8_flash_decode_rows))
    if int4_flash_decode_rows:
        print()
        print(format_int4_flash_decode_markdown_table(int4_flash_decode_rows))
    if paged_decode_rows:
        print()
        print(format_paged_decode_markdown_table(paged_decode_rows))
    if int8_paged_decode_rows:
        print()
        print(format_int8_paged_decode_markdown_table(int8_paged_decode_rows))
    if int4_paged_decode_rows:
        print()
        print(format_int4_paged_decode_markdown_table(int4_paged_decode_rows))
    if speculative_rows:
        print()
        print(format_speculative_markdown_table(speculative_rows))

    if args.json:
        out_path = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"\nSaved JSON report to {out_path}")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="w4a16-bench",
        description="Benchmark w4a16-triton INT4 weight-only decode kernels on CUDA GPUs.",
    )
    p.add_argument(
        "--preset",
        choices=["qwen0.5b", "llama8b", "qwen7b", "custom"],
        default="qwen0.5b",
        help="Model projection shape preset (default: qwen0.5b)",
    )
    p.add_argument(
        "--shapes",
        default=None,
        help="Comma-separated KxN (or label:KxN) shapes; required for --preset custom",
    )
    p.add_argument(
        "--batch",
        default="1,4,8",
        help="Comma-separated batch sizes M (default: 1,4,8)",
    )
    p.add_argument(
        "--dtype",
        choices=["fp16", "bf16"],
        default="fp16",
        help="Activation/scale dtype (default: fp16)",
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="INT4 quantization group size (default: 128)",
    )
    p.add_argument(
        "--split-k",
        default="auto",
        help="Split-K reduction factor: 'auto' (SM-aware heuristic) or positive int e.g. 1, 2, 4, 8 (default: auto)",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warmup iterations per shape/batch (default: 10)",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=50,
        help="Timed iterations per shape/batch (default: 50)",
    )
    p.add_argument(
        "--compare-compile",
        action="store_true",
        help="Also benchmark torch.compile(mode='max-autotune') dense baseline",
    )
    p.add_argument(
        "--swiglu",
        action="store_true",
        help="Also benchmark fused W4A16SwiGLU vs separate gate_proj + up_proj + SiLU",
    )
    p.add_argument(
        "--qkv",
        action="store_true",
        help="Also benchmark fused W4A16QKV vs 3 separate W4A16Linear Q/K/V projections",
    )
    p.add_argument(
        "--rmsnorm",
        action="store_true",
        help="Also benchmark Triton RMSNorm vs PyTorch FP32-variance RMSNorm",
    )
    p.add_argument(
        "--rope",
        action="store_true",
        help="Also benchmark single-launch Triton Q+K RoPE vs PyTorch apply_rotary_pos_emb",
    )
    p.add_argument(
        "--add-rmsnorm",
        action="store_true",
        help="Also benchmark fused Triton Residual+RMSNorm vs unfused PyTorch add+RMSNorm",
    )
    p.add_argument(
        "--flash-decode",
        action="store_true",
        help="Also benchmark zero-copy GQA Triton Flash-Decode Attention vs PyTorch repeat_kv+SDPA",
    )
    p.add_argument(
        "--int8-flash-decode",
        action="store_true",
        help="Also benchmark native on-the-fly INT8 KV Flash-Decode Attention vs Dequant+repeat_kv+SDPA",
    )
    p.add_argument(
        "--int4-flash-decode",
        action="store_true",
        help="Also benchmark native on-the-fly packed INT4 KV Flash-Decode Attention vs Dequant+repeat_kv+SDPA",
    )
    p.add_argument(
        "--paged-decode",
        action="store_true",
        help="Also benchmark zero-copy GQA Triton PagedAttention Decode (shuffled blocks) vs PyTorch repeat_kv+SDPA",
    )
    p.add_argument(
        "--int8-paged-decode",
        action="store_true",
        help="Also benchmark native INT8 PagedAttention Decode (shuffled blocks) vs Dequant+repeat_kv+SDPA",
    )
    p.add_argument(
        "--int4-paged-decode",
        action="store_true",
        help="Also benchmark native packed INT4 PagedAttention Decode (shuffled blocks) vs Dequant+repeat_kv+SDPA",
    )
    p.add_argument(
        "--seq-lens",
        default="128,512,1024,2048",
        help="Comma-separated KV cache lengths for --flash-decode (default: 128,512,1024,2048)",
    )
    p.add_argument(
        "--speculative",
        action="store_true",
        help="Benchmark lossless N-gram SpeculativeDecoder vs baseline W4A16 CUDAGraphDecoder (requires --model)",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Hugging Face model ID or local snapshot path for --speculative benchmark",
    )
    p.add_argument(
        "--speculative-k",
        type=int,
        default=5,
        help="Max draft tokens per step for --speculative benchmark (default: 5)",
    )
    p.add_argument(
        "--speculative-tokens",
        type=int,
        default=128,
        help="Number of generated tokens per prompt for --speculative benchmark (default: 128)",
    )
    p.add_argument(
        "--continuous-batching",
        action="store_true",
        help="Benchmark ContinuousBatchingEngine vs sequential single-request generation (requires --model)",
    )
    p.add_argument(
        "--cb-requests",
        default="4,8,16",
        help="Comma-separated concurrent request counts for --continuous-batching (default: 4,8,16)",
    )
    p.add_argument(
        "--cb-kv-dtypes",
        default="fp16,int8,int4",
        help="Comma-separated paged KV cache dtypes for --continuous-batching (default: fp16,int8,int4)",
    )
    p.add_argument(
        "--cb-prefill-chunk",
        type=int,
        default=256,
        help="Prefill chunk size for --continuous-batching (default: 256)",
    )
    p.add_argument(
        "--cb-no-cuda-graph",
        action="store_true",
        help="Skip multi-bucket CUDA-Graph benchmark in --continuous-batching mode",
    )
    p.add_argument(
        "--structured-json",
        action="store_true",
        help="Benchmark & verify zero-dependency OpenAI Structured Outputs (json_object + json_schema)",
    )
    p.add_argument(
        "--multi-lora",
        action="store_true",
        help="Benchmark Multi-LoRA concurrent serving on W4A16 (Base vs Single-LoRA vs Mixed Multi-LoRA)",
    )
    p.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank for --multi-lora benchmark (default: 16)",
    )
    p.add_argument(
        "--lora-num-adapters",
        type=int,
        default=4,
        help="Number of distinct LoRA adapters for --multi-lora benchmark (default: 4)",
    )
    p.add_argument(
        "--lora-requests",
        type=int,
        default=16,
        help="Concurrent request count N for --multi-lora benchmark (default: 16)",
    )
    p.add_argument(
        "--lora-kv-dtypes",
        default="fp16,int4",
        help="Comma-separated paged KV cache dtypes for --multi-lora (default: fp16,int4)",
    )
    p.add_argument(
        "--json",
        default=None,
        help="Optional output path to write JSON benchmark report",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        run_benchmark(args)
    except (ValueError, RuntimeError) as exc:
        print(f"w4a16-bench: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
