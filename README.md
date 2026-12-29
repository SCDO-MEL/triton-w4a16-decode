# Fused W4A16 decode kernels in Triton, with a `torch.compile`-friendly `nn.Module`

Fused INT4 weight / fp16 activation (W4A16) decode kernels in Python + Triton, benchmarked against `torch.compile` and native fp16 `F.linear`, plus a drop-in `W4A16Linear` module tested end to end on a real Hugging Face model and on Whisper.

## Summary of the current release

- **M=1, 32-layer Llama-3-8B projection stack (sum of per-layer medians):** the grouped GEMV takes **21.86 ms**, versus **31.11 ms** for the previous kernel and **24.48 ms** for `torch.compile(mode="max-autotune-no-cudagraphs")`. The new kernel is **1.42×** faster than the previous one and **1.12×** faster than max-autotune on this sum. It still loses on the narrow shapes `4096×4096` (0.92×) and `4096×1024` (0.89×).
- **M=4 and M=8:** unchanged `tl.dot` split-K kernel. The earlier measurement found it **2.62×–3.41×** faster than max-autotune and **1.40×–1.72×** faster than native fp16 `F.linear` on the four main shapes.
- **Integration:** `w4a16_triton::linear` is a `torch.library.custom_op`. `torch.library.opcheck` passes all four checks, and a 4-layer stack compiles with `torch.compile(fullgraph=True)` with **0 graph breaks**. `Qwen/Qwen2.5-0.5B-Instruct` quantized with `quantize_model_w4a16` also traces with 0 graph breaks and compiles as a whole model with `fullgraph=True`.
- **Real model, end to end:** W4A16 cuts weight memory from **942 MB to 441 MB**, but decode is **slower** than fp16 on this small model (batch 1: 28.7 vs 56.7 tok/s eager; 43.2 tok/s with whole-model compile). Perplexity on a fixed 644-token English sample rises from **29.73 to 36.20**.
- **Whisper-tiny drop-in:** 64 linear layers quantized, weights **72.0 MB → 48.9 MB**, encoder hidden-state cosine **0.960** versus fp16, and the quantized forward is **slower** than fp16 (0.50× at batch 1, 0.86× at batch 8).

The GPU was shared with another workload during measurement, so absolute latencies are environment-dependent.

## M=1 kernel change

The previous M=1 GEMV dequantized every element, loading scales and zeros as `[BLOCK_K, BLOCK_N]` tensors and accumulating into a `[BLOCK_K, BLOCK_N]` buffer.

The new kernel aligns each K tile with the quantization group (`BLOCK_K` divides `group_size=128`), loads **one** scale and **one** zero per output column per tile, and uses the identity

`sum_k x_k (q_k - z) s = s (sum_k x_k q_k - z sum_k x_k)`.

It reduces `sum(x*q)` and `sum(x)` inside the tile, applies the scale and zero once, and accumulates into a compact `[BLOCK_N]` fp32 vector. Split-K = 4 adds more parallel programs for narrow outputs; partial sums are combined with fp32 `atomic_add` into a zeroed buffer, so there is no second reduction kernel. Weight loads use `eviction_policy="evict_first"` except on `4096×4096`, where a `BLOCK_N=64` tile without that hint was faster.

Eight hand-picked configurations were timed; the tuning run took 23 seconds. All configurations passed `torch.allclose` against the fp32 reference at `rtol=atol=2e-2`.

### M=1 results (fp16, median ms, cold-L2 weight rotation, 20 warmup + 100 timed iterations)

| K×N | previous kernel | grouped kernel | compile max-autotune-no-cudagraphs | native fp16 | grouped vs previous | grouped vs max-autotune |
|---|---:|---:|---:|---:|---:|---:|
| 4096×4096 | 0.0840 | 0.0635 | 0.0584 | 0.1454 | 1.32× | 0.92× |
| 4096×1024 | 0.0461 | 0.0358 | 0.0317 | 0.0481 | 1.29× | 0.89× |
| 4096×14336 | 0.2079 | 0.1526 | 0.1997 | 0.4690 | 1.36× | 1.31× |
| 14336×4096 | 0.2964 | 0.1792 | 0.1853 | 0.4700 | 1.65× | 1.03× |
| 3584×18944 | 0.2314 | 0.1710 | 0.2519 | 0.5407 | 1.35× | 1.47× |

| 32-layer Llama-3-8B projection stack, M=1 | ms |
|---|---:|
| previous kernel | 31.11 |
| grouped kernel | **21.86** |
| compile max-autotune-no-cudagraphs | 24.48 |
| native fp16 F.linear | 57.44 |

These totals sum independently measured projection latencies (Q, K, V, O, gate, up, down). They are not an end-to-end model run. Max absolute error of the grouped kernel versus the fp32 reference on these shapes is 0.0016–0.0039.

## Why `torch.compile(max-autotune)` loses fusion at M > 1

Small-batch decode is mostly limited by weight bandwidth. With group size 128, one 4-bit weight costs 4 bits plus a shared fp16 scale and zero point: about 4.5 bits per weight, versus 16 bits for fp16.

- **M=1:** Inductor generates one reduction kernel that unpacks and dequantizes weights and consumes them in registers.
- **M=4, 8:** Inductor writes the dequantized fp16 weights to memory and then calls cuBLAS. That extra write and read costs more traffic than native fp16 `F.linear`.

The M>1 kernel reads packed int32 words, unpacks and dequantizes in registers, multiplies with `tl.dot`, and accumulates in fp32 (`BLOCK_M=16, BLOCK_N=32, BLOCK_K=32`, split-K 4/8/16).

### Earlier M=4 / M=8 measurements

Median milliseconds, fp16, synthetic weights, weight rotation to reduce L2 reuse. See `bench_results.json`.

| M | K×N | compile max-autotune-no-cudagraphs | native fp16 F.linear | Triton W4A16 | vs max-autotune | vs native fp16 |
|---:|---|---:|---:|---:|---:|---:|
| 4 | 4096×4096 | 0.3215 | 0.1976 | 0.1147 | 2.80× | 1.72× |
| 8 | 4096×4096 | 0.3215 | 0.1987 | 0.1229 | 2.62× | 1.62× |
| 4 | 4096×14336 | 1.1346 | 0.5140 | 0.3400 | 3.34× | 1.51× |
| 8 | 4096×14336 | 1.1356 | 0.5151 | 0.3574 | 3.18× | 1.44× |
| 4 | 14336×4096 | 1.1244 | 0.5222 | 0.3338 | 3.37× | 1.56× |
| 8 | 14336×4096 | 1.1264 | 0.5652 | 0.3461 | 3.25× | 1.63× |
| 4 | 3584×18944 | 1.3189 | 0.5868 | 0.3871 | 3.41× | 1.52× |
| 8 | 3584×18944 | 1.3302 | 0.5888 | 0.4198 | 3.17× | 1.40× |

## Drop-in module and custom op

```python
import torch
from transformers import AutoModelForCausalLM
from w4a16_triton import quantize_model_w4a16, W4A16Linear

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16).cuda().eval()
model, report = quantize_model_w4a16(model, group_size=128, skip_modules=("lm_head",))

with torch.inference_mode():
    compiled = torch.compile(model, fullgraph=True)
```

- `W4A16Linear.from_linear(nn.Linear, group_size=128)` returns `None` when `in_features` is not divisible by the group size.
- `forward` accepts `[..., K]` and returns `[..., N]`, and adds the bias when present.
- On CPU, without Triton, for non-fp16/bf16 inputs, or when the number of rows exceeds 16, the module dequantizes and calls `F.linear`.
- The custom op has no autograd formula. Run compiled models under `torch.inference_mode()` or `torch.no_grad()`; otherwise AOTAutograd tries to build a backward graph and fails.
- `quantize_model_w4a16` converts one layer at a time and returns the model plus a report of replaced and skipped layers.

`torch.library.opcheck` on `torch.ops.w4a16_triton.linear`: schema, autograd registration, fake tensor, and AOT dispatch dynamic all succeeded.

## Real-model end-to-end benchmark

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, Transformers 5.27.1. 168 linear layers were quantized; `lm_head` was skipped. Decode: prompt length 64, 32 greedy steps with KV cache. Perplexity: fixed built-in English sample, 644 scored tokens.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.1 | 56.75 | 224.34 | 448.85 | 29.73 |
| W4A16Linear | 441.1 | 607.4 | 28.66 | 105.78 | 207.15 | 36.20 |
| W4A16Linear + torch.compile(fullgraph=True) | 441.1 | 613.4 | 43.18 | 156.62 | 305.69 | 36.21 |

Whole-model `fullgraph=True` succeeded. Compiling each `W4A16Linear.forward` separately hit Dynamo's recompile limit, because the bound `forward` is one code object shared by layers with different shapes and bias settings; that variant produced no timings.

On this 0.5B model the linear layers are small, so kernel launch and Python overhead dominate, and the eager W4A16 path is about half the fp16 decode throughput. The memory saving is real (2.14× for the whole model, including the fp16 embedding and LM head). Round-to-nearest INT4 raises perplexity by 6.47. The kernel speedups measured on large isolated projections do not carry over to end-to-end decode of this small model.

## Non-LLM demo: Whisper-tiny

`python demo_audio_vision.py` loads `openai/whisper-tiny`, quantizes its linear layers except `proj_out`, and compares a forward pass on random log-mel input `[B, 80, 3000]` with a 32-token teacher-forced decoder input.

| batch | fp16 ms | W4A16 ms | W4A16 / fp16 | logits cosine vs fp16 | logits argmax match |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.41 | 12.89 | 0.50× | 0.948 | 0.594 |
| 4 | 27.44 | 32.65 | 0.84× | 0.895 | 0.305 |
| 8 | 54.57 | 63.56 | 0.86× | 0.887 | 0.414 |

- 64 `nn.Linear` layers quantized; `proj_out` skipped.
- Weight memory 72.02 MB → 48.89 MB (1.47×), because convolutions, embeddings, and `proj_out` stay in fp16.
- Encoder hidden-state cosine similarity versus fp16 at batch 1: **0.960**.
- Median relative Frobenius error of the dequantized weights: 0.111 (max 0.159). Round-to-nearest INT4 is a poor fit for this small model, and random mel input is not real speech. Treat this as a drop-in and correctness smoke test, not a quality result.

## Reproduce

Tested on NVIDIA GeForce RTX 4060 8 GB, PyTorch 2.9.1+cu128, Triton 3.5.1, Python 3.12.

```bash
pip install torch triton
python bench_w4a16.py            # original layer benchmark
python bench_m1_v2.py            # M=1 tuning, 8 configs
python bench_m1_final.py         # M=1 previous vs grouped vs max-autotune

pip install transformers
python bench_real_model.py       # Qwen2.5-0.5B-Instruct end to end
python demo_audio_vision.py      # whisper-tiny drop-in
```

The recorded runs set `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync`. `bench_v2_results.json` contains the M=1 tuning and final numbers, opcheck/fullgraph checks, the real-model benchmark, and the Whisper demo.

## Limitations

- One GPU and one PyTorch/Triton version were tested. M=1 launch configs are hand-picked for the listed shapes; other shapes use the `4096×14336` choice.
- No comparison against Marlin, AWQ, GPTQ, bitsandbytes, TorchAO, or the quantized kernels in vLLM and SGLang.
- Quantization is round-to-nearest min/max, without calibration.
- End-to-end decode of Qwen2.5-0.5B and the Whisper-tiny forward pass are slower than fp16 in these measurements.

## License

[MIT](LICENSE)
