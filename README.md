# Why `torch.compile(max-autotune)` loses W4A16 fusion at `M > 1` — and how a 150-line Triton kernel beats it by 2.62×–3.41× (and beats native fp16 cuBLAS by 1.40×–1.72×)

Fused INT4 weight / fp16 activation (W4A16) decode kernels in Python + Triton, with a benchmark against `torch.compile` and native fp16 `F.linear`.

**Start with where we lose:** at `M=1`, Inductor with `max-autotune-no-cudagraphs` fuses INT4 unpacking, dequantization, and GEMV into a single Triton reduction. Summed over the 32 layers of Llama-3-8B linear projections, it takes **24.3 ms**, while our kernel takes **31.9 ms**. If you only serve single-token batches, use Inductor.

At `M=4, 8` — the small batches typical of concurrent multi-user decoding — Inductor no longer fuses the dequantization into `mm`. It writes the full fp16 weights to GPU memory and then calls cuBLAS. Across four Llama-3-8B and Qwen2.5-7B projection shapes, our fused `tl.dot` split-K kernel is **2.62×–3.41×** faster than `max-autotune-no-cudagraphs` and **1.40×–1.72×** faster than native uncompressed fp16 `F.linear`. The compressed weights use **3.76×** less storage: **13.31 GB → 3.54 GB** for the Llama-3-8B projection stack (excluding embeddings and the LM head).

## Why the fusion cliff happens

Small-batch decode is mostly limited by the bandwidth needed to read weights. With group size 128, one 4-bit weight costs 4 bits plus an fp16 scale and an fp16 zero point shared by 128 weights: 4.5 bits per weight, versus 16 bits for fp16.

- **`M=1`:** the operation is a GEMV. Inductor generates one reduction kernel that unpacks and dequantizes the weights and consumes them in registers. In our timings this is the fastest path on three of the four main shapes.
- **`M=4, 8`:** Inductor switches to a matrix multiplication. The dequantized weights are materialized as a separate fp16 tensor before cuBLAS reads them back. That adds a full fp16 write and a full fp16 read, which is more weight traffic than native fp16 `F.linear` itself. On every main shape, going from `M=1` to `M=4` makes the compiled baseline roughly 5–6× slower, and `M=4` and `M=8` then take almost the same time.

Our `M > 1` kernel reads packed `int32` words (eight INT4 values each), unpacks and dequantizes in registers, multiplies with `tl.dot`, and accumulates in fp32. The tile is `BLOCK_M=16, BLOCK_N=32, BLOCK_K=32`. Splitting along K (4, 8, or 16 ways depending on the shape) gives the GPU more parallel work; a separate `torch.sum` reduces the fp32 partial results. At `M=1`, dispatch uses a separate single-launch GEMV kernel.

This behavior was observed on PyTorch 2.9.1 and may change in other versions. To inspect the generated code yourself:

```bash
TORCH_LOGS="output_code" python bench_w4a16.py --out /tmp/w4a16-run
```

Both the eager and compiled W4A16 baselines use the same packed weights and call `fast_dequant` (int32 nibble shifts) followed by `F.linear`. The compiled mode is exactly `torch.compile(..., mode="max-autotune-no-cudagraphs", dynamic=False)`. CUDA graphs were not used: `reduce-overhead` was incompatible with the `cudaMallocAsync` allocator used for this run.

## Reproduce

Tested on NVIDIA GeForce RTX 4060 8 GB, PyTorch 2.9.1+cu128, Triton 3.5.1, CUDA 12.8, Python 3.12.

```bash
pip install torch triton
python bench_w4a16.py
```

This runs the correctness checks and all timings. The recorded full run took 131 seconds including compilation. By default it overwrites `bench_results.json` and writes `summary.md` next to the script; use `--out <dir>` to keep the published results.

The recorded run set `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`. Set the same variable before launching the script to match that environment; it is optional for normal use.

## Results

Median milliseconds over 100 iterations after 20 warmup iterations, measured with CUDA events. Each measurement rotates through 4–8 copies of the weights to reduce L2 cache reuse. All timings use fp16 activations and synthetic random weights. Speedup is baseline time divided by Triton time.

**The GPU was shared with another workload during measurement**, so treat absolute latencies as environment-dependent.

| M | K×N | compile default | compile max-autotune-no-cudagraphs | native fp16 F.linear | **Triton W4A16** | **vs max-autotune** | **vs native fp16** | weight MiB (W4 / fp16) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096×4096 | 0.2898 | 0.0630 | 0.1495 | **0.0881** | 0.72× | 1.70× | 8.5 / 32 |
| 4 | 4096×4096 | 0.3205 | 0.3215 | 0.1976 | **0.1147** | 2.80× | 1.72× | 8.5 / 32 |
| 8 | 4096×4096 | 0.3210 | 0.3215 | 0.1987 | **0.1229** | 2.62× | 1.62× | 8.5 / 32 |
| 1 | 4096×14336 | 1.1110 | 0.1915 | 0.4736 | **0.2109** | 0.91× | 2.25× | 29.75 / 112 |
| 4 | 4096×14336 | 1.1346 | 1.1346 | 0.5140 | **0.3400** | 3.34× | 1.51× | 29.75 / 112 |
| 8 | 4096×14336 | 1.1361 | 1.1356 | 0.5151 | **0.3574** | 3.18× | 1.44× | 29.75 / 112 |
| 1 | 14336×4096 | 1.0680 | 0.1884 | 0.4731 | **0.3000** | 0.63× | 1.58× | 29.75 / 112 |
| 4 | 14336×4096 | 1.1233 | 1.1244 | 0.5222 | **0.3338** | 3.37× | 1.56× | 29.75 / 112 |
| 8 | 14336×4096 | 1.1233 | 1.1264 | 0.5652 | **0.3461** | 3.25× | 1.63× | 29.75 / 112 |
| 1 | 3584×18944 | 1.2790 | 0.2565 | 0.5448 | **0.2386** | 1.08× | 2.28× | 34.3984 / 129.5 |
| 4 | 3584×18944 | 1.3210 | 1.3189 | 0.5868 | **0.3871** | 3.41× | 1.52× | 34.3984 / 129.5 |
| 8 | 3584×18944 | 1.3322 | 1.3302 | 0.5888 | **0.4198** | 3.17× | 1.40× | 34.3984 / 129.5 |

- `4096×4096`, `4096×14336`, and `14336×4096` are Llama-3-8B projection shapes; `3584×18944` is a Qwen2.5-7B MLP projection.
- Weight memory counts packed INT4 values plus fp16 scales and zero points, in MiB.
- `bench_results.json` also contains the smaller Llama-3-8B K/V projection, `4096×1024`. There, at `M=4, 8`, Triton is 1.32×–1.42× as fast as `max-autotune-no-cudagraphs` and 1.04×–1.13× as fast as native fp16. This shape is not included in the headline ranges.

### 32-layer Llama-3-8B projection stack at M=1

| Method | ms (linear layers only) | Weight storage (GB, as recorded) |
|---|---:|---:|
| eager W4A16 | 1509.474 | 3.536 |
| torch.compile default W4A16 | 128.942 | 3.536 |
| torch.compile max-autotune-no-cudagraphs W4A16 | 24.281 | 3.536 |
| native fp16 F.linear | 58.360 | 13.312 |
| Triton W4A16 | 31.916 | 3.536 |

Recorded storage values divide the sum of MiB by 1000, following the benchmark script; the 3.76× compression ratio is independent of units.

These totals are the **sum of independently measured per-projection median latencies** over 224 linear layers (Q, K, V, O, gate, up, down; separate Q/K/V projections), not an end-to-end model run. Attention, normalization, the LM head, and sampling are excluded. The full stack was not loaded onto the GPU at once.

## Correctness

**34/34 checks passed**, including 32 numerical comparisons against an fp32 reference, an INT4 pack/unpack round trip, and the CPU fallback.

- Numerical checks cover the four main shapes, `M = 1, 2, 4, 8`, and both fp16 and bf16.
- The fp32 reference dequantizes the **same** packed weights. These checks measure kernel error, not the model-quality loss from INT4 quantization.
- fp16: max absolute error **0.00175–0.00389**. bf16: max absolute error **0.01317–0.03105**. All outputs were finite.
- Tolerance: `torch.allclose` with `rtol = atol = 2e-2` for fp16 and `6e-2` for bf16. Under a stricter `rtol = atol = 1e-2`, all 16 fp16 checks and 13 of 16 bf16 checks pass.

## Usage

```python
import torch
from w4a16_triton import quantize_int4_groupwise, w4a16_linear_triton, w4a16_linear_ref

# Weights are [K, N]; activations are contiguous 2D tensors [M, K].
w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * 0.02
x = torch.randn(4, 4096, device="cuda", dtype=torch.float16)

qweight, scales, zeros = quantize_int4_groupwise(w, group_size=128)
y = w4a16_linear_triton(x, qweight, scales, zeros)

# Native PyTorch path for comparison or fallback
y_ref = w4a16_linear_ref(x, qweight, scales, zeros)
```

Quantize once and keep `qweight`, `scales`, and `zeros`. `K` must be divisible by the group size (128 by default). If Triton is unavailable or the input is not on CUDA, `w4a16_linear_triton` falls back to PyTorch dequantization plus `F.linear`. The kernels are inference-only.

## Limitations

- Only one GPU (RTX 4060) and PyTorch/Triton version pair were tested. Launch configurations are heuristic and tuned around these shapes.
- The benchmark does not compare against Marlin, AWQ, GPTQ, bitsandbytes, or the quantized kernels in vLLM and SGLang.
- Prefill and other large-`M` workloads were not benchmarked.

## License

[MIT](LICENSE)

---

*Working on custom PyTorch/Triton inference optimization (quantized decode, custom layers, non-standard pipelines). If you have an open-source model + target shapes you want profiled, open an issue or reach out.*
