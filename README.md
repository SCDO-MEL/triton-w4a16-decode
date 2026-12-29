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
python bench_awq.py              # fp16 vs round-to-nearest vs AWQ
python check_fused.py            # fused AWQ input_scale correctness + opcheck
python bench_fused_synth.py      # plain vs fused vs unfused AWQ, synthetic shapes
python bench_fused_eager.py      # real-model eager rows incl. fused AWQ g=128/64
python demo_audio_vision.py      # whisper-tiny drop-in
```

The recorded runs set `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync`. `bench_v2_results.json` contains the M=1 tuning and final numbers, opcheck/fullgraph checks, the real-model benchmark, and the Whisper demo.


## Activation-aware scaling (AWQ)

`quantize_int4_awq` searches a per-input-channel scale before group-wise INT4 quantization. For each candidate `alpha` it sets `s = act_scale ** alpha`, normalizes `s` by the geometric mean of its minimum and maximum, quantizes `w * s`, and keeps the alpha with the lowest calibration reconstruction error. `alpha = 0` is exactly round-to-nearest, so the search includes the unscaled baseline.

`W4A16Linear` accepts an optional `input_scale` buffer of shape `[K]`. When it is present, the input is multiplied by that vector (`1 / s`) before the INT4 matmul. For decode (M <= 16) the multiply is fused into the Triton kernels (see below); the dequantize fallback used for prefill applies it in PyTorch. `quantize_model_w4a16_awq` records up to 512 input rows per linear layer with forward pre-hooks, removes the hooks, and replaces each layer with an AWQ-scaled `W4A16Linear`.

`python bench_awq.py` calibrates on 1,149 tokens of history, biology, cooking, economics, geography, and literature. That calibration text shares no sentence and no word 8-gram with the 644-token evaluation sample in `bench_real_model.py`.

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, group size 128, `lm_head` left in fp16. 168 layers were replaced. Decode uses a 64-token prompt and 32 greedy steps.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.3 | 57.98 | 222.23 | 421.37 | 29.73 |
| W4A16 round-to-nearest | 441.1 | 607.4 | 28.56 | 107.31 | 211.03 | 36.20 |
| W4A16 AWQ | 441.6 | 612.4 | 26.75 | 99.76 | 194.04 | 33.95 |
| W4A16 AWQ + torch.compile(fullgraph=True) | 441.6 | 618.4 | 42.88 | 157.50 | 304.80 | 33.95 |

AWQ lowers out-of-sample perplexity from 36.20 to 33.95, which is 2.25 below round-to-nearest and still 4.22 above fp16. The extra `[K]` scale adds about 0.5 MB. Eager AWQ decode is slightly slower than round-to-nearest because of that extra multiply. Whole-model `torch.compile(fullgraph=True)` succeeded, and `torch._dynamo.explain` reported 0 graph breaks. `torch.library.opcheck` passed all four checks.

Chosen alpha across the 168 layers: mean 0.339. Histogram: 0 → 1, 0.25 → 112, 0.5 → 50, 0.65 → 2, 0.8 → 2, 1.0 → 1. Calibration plus quantization took 6.49 s.

This is a simplified AWQ search: it scales input channels and picks alpha from layer reconstruction error. It does not clip weights, and it is not the AutoAWQ or LLM-AWQ implementation.

## Fused AWQ input scale

Previously, an AWQ `W4A16Linear` ran `x = x * input_scale` in PyTorch before calling the W4A16 kernel. That is one extra elementwise kernel launch and one extra read/write of the activation per linear layer.

The optional scale is now an argument of the custom op, `torch.ops.w4a16_triton.linear(x, qweight, scales, zeros, group_size, input_scale=None)`, and both decode kernels apply it in registers:

- **M=1 grouped GEMV:** inside the K loop, `xv = xv * load(in_scale_ptr + kidx)` in fp32 before the grouped reduction. Because the weight scale and zero are constant inside a tile, `s * (sum(x*q) - z * sum(x))` stays exact with the scaled `x`.
- **M>1 `tl.dot` kernel:** inside the K loop, `x = x * ins[None, :]` in the activation dtype before `tl.dot`.

`HAS_INPUT_SCALE: tl.constexpr` selects the scaled variant, so the plain W4A16 path compiles without the extra load. `W4A16Linear.fuse_input_scale = False` restores the separate multiply, which is used as the unfused baseline below.

`group_size=64`: the grouped M=1 kernel needs `BLOCK_K` to divide the group size, so `BLOCK_K=128` is reduced to 64. With that shorter tile the default 4-warp configuration was slow, especially with a fused scale, so `group_size=64` uses `BLOCK_N=64, BLOCK_K=64, SPLIT_K=8, num_warps=2` unless the caller passes a config. `group_size=128` keeps its previous configurations.

Checks on RTX 4060: 64/64 correctness cases passed (`M` in 1, 4, 8, 16, 32; group size 64 and 128; six shapes including the Qwen2.5-0.5B and Llama-3-8B projections), comparing the fused op and the module with fp32 `(x * input_scale) @ dequant(W)` at `rtol=atol=2e-2`. The largest relative error was 6.4e-4. For M>1 the fused result is bit-identical to the unfused result; for M=1 it differs by at most 0.0156 because the GEMV multiplies the scale in fp32 while the unfused path rounds the product to fp16. `torch.library.opcheck` passed all four checks with `input_scale` omitted, `None`, and a tensor. `torch._dynamo.explain` reported 0 graph breaks for RTN and for fused AWQ at group size 128 and 64, and whole-model `torch.compile(fullgraph=True)` succeeded for both fused AWQ models.

Synthetic Llama-3-8B projection shapes, fp16, cold L2 (weights rotated across copies), median ms of CUDA-event timings:

| group | M | K x N | plain W4A16 | AWQ fused | AWQ unfused | unfused / fused |
|---|---:|---|---:|---:|---:|---:|
| 128 | 1 | 4096x4096 | 0.0645 | 0.0635 | 0.0635 | 1.000 |
| 128 | 4 | 4096x4096 | 0.1106 | 0.1126 | 0.1167 | 1.036 |
| 128 | 8 | 4096x4096 | 0.1198 | 0.1208 | 0.1239 | 1.025 |
| 128 | 1 | 4096x1024 | 0.0379 | 0.0369 | 0.0358 | 0.972 |
| 128 | 4 | 4096x1024 | 0.0481 | 0.0476 | 0.0543 | 1.140 |
| 128 | 8 | 4096x1024 | 0.0481 | 0.0492 | 0.0543 | 1.104 |
| 128 | 1 | 4096x14336 | 0.1526 | 0.1536 | 0.1567 | 1.020 |
| 128 | 4 | 4096x14336 | 0.3389 | 0.3441 | 0.3471 | 1.009 |
| 128 | 8 | 4096x14336 | 0.3574 | 0.3625 | 0.3615 | 0.997 |
| 128 | 1 | 14336x4096 | 0.1802 | 0.1638 | 0.1659 | 1.013 |
| 128 | 4 | 14336x4096 | 0.3277 | 0.3318 | 0.3400 | 1.025 |
| 128 | 8 | 14336x4096 | 0.3430 | 0.3471 | 0.3502 | 1.009 |
| 64 | 1 | 4096x4096 | 0.0645 | 0.0645 | 0.0635 | 0.984 |
| 64 | 4 | 4096x4096 | 0.1126 | 0.1147 | 0.1208 | 1.054 |
| 64 | 8 | 4096x4096 | 0.1178 | 0.1188 | 0.1239 | 1.043 |
| 64 | 1 | 4096x1024 | 0.0379 | 0.0348 | 0.0358 | 1.029 |
| 64 | 4 | 4096x1024 | 0.0471 | 0.0481 | 0.0532 | 1.106 |
| 64 | 8 | 4096x1024 | 0.0492 | 0.0492 | 0.0553 | 1.125 |
| 64 | 1 | 4096x14336 | 0.1587 | 0.1597 | 0.1577 | 0.987 |
| 64 | 4 | 4096x14336 | 0.3379 | 0.3410 | 0.3451 | 1.012 |
| 64 | 8 | 4096x14336 | 0.3579 | 0.3625 | 0.3666 | 1.011 |
| 64 | 1 | 14336x4096 | 0.1659 | 0.1649 | 0.1618 | 0.981 |
| 64 | 4 | 14336x4096 | 0.3364 | 0.3410 | 0.3420 | 1.003 |
| 64 | 8 | 14336x4096 | 0.3492 | 0.3533 | 0.3564 | 1.009 |

At M=4 and M=8 the fused kernel is within about 2% of plain W4A16 and removes most of the unfused multiply overhead, which is largest on the narrow `4096x1024` shape (11-14%). At M=1 the separate multiply costs little, and fused and unfused are within about 3% of each other, with unfused slightly ahead on some shapes.

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, `lm_head` left in fp16, same 1,149-token calibration and 644-token evaluation sample as above. Eager rows were measured back to back in one run.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.1 | 58.12 | 224.31 | 426.44 | 29.73 |
| W4A16 RTN, g=128 | 441.1 | 607.4 | 27.74 | 103.92 | 204.87 | 36.20 |
| W4A16 AWQ unfused, g=128 | 441.6 | 609.3 | 26.62 | 98.44 | 192.40 | 33.95 |
| W4A16 AWQ fused, g=128 | 441.6 | 609.3 | 27.96 | 103.46 | 202.60 | 33.95 |
| W4A16 AWQ fused, g=128, compile fullgraph | 441.6 | 618.4 | 42.75 | 151.82 | 299.85 | 33.95 |
| W4A16 RTN, g=64 | 451.8 | 618.1 | 27.95 | 104.18 | 204.97 | 35.88 |
| W4A16 AWQ fused, g=64 | 452.2 | 619.1 | 27.90 | 102.51 | 200.71 | 32.47 |
| W4A16 AWQ fused, g=64, compile fullgraph | 452.2 | 629.3 | 42.58 | 151.84 | 296.04 | 32.48 |

Fusing the scale brings eager AWQ decode back to about RTN speed (B=1 27.96 vs 26.62 unfused and 27.74 RTN; B=8 202.60 vs 192.40 unfused and 204.87 RTN) while keeping the AWQ perplexity of 33.95.

Group size 64 with AWQ lowers out-of-sample perplexity from 33.95 to 32.47, which is 2.74 above fp16 instead of 4.22. It costs about 10.7 MB more weight memory (452.2 vs 441.6 MB) and about 10 MB more peak inference memory, and eager decode speed is within about 1% of fused AWQ at group size 128. Group size 64 alone, without AWQ, barely changes RTN perplexity (35.88 vs 36.20).

Scripts: `check_fused.py` (correctness and opcheck), `bench_fused_synth.py` (synthetic shapes), `bench_fused_eager.py` (eager real-model rows). Raw numbers are in `bench_fused_results.json`.

## Install and checkpoints

The repository is a single-module package (`w4a16_triton`, version 0.3.0):

```bash
pip install git+https://github.com/SCDO-MEL/triton-w4a16-decode.git
pip install "w4a16-triton[safetensors,transformers] @ git+https://github.com/SCDO-MEL/triton-w4a16-decode.git"   # optional extras
```

`torch` and `triton` are required. `safetensors` is used for checkpoint files when installed (otherwise `torch.save`), and `transformers` is needed for `build_model_skeleton` and the model helpers. On the test machine, both `pip install -e .` and installing the built wheel `w4a16_triton-0.3.0-py3-none-any.whl` into clean virtual environments succeeded, and `import w4a16_triton` worked from each.

Calibrate and quantize once, then save the packed weights and reload them later without repeating calibration:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import w4a16_triton as W

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
calib_ids = tok("some calibration text", return_tensors="pt").input_ids
model, report = W.quantize_model_w4a16_awq(model, calib_ids, group_size=64, skip_modules=("lm_head",))
W.save_w4a16_checkpoint(model, "qwen05b-awq-g64", meta={"base_model": name})

# Later: build an empty model on the meta device and load the packed checkpoint straight onto the GPU.
fresh = W.build_model_skeleton(name)
fresh = W.load_w4a16_checkpoint(fresh, "qwen05b-awq-g64", device="cuda")
```

A checkpoint directory holds `w4a16_config.json` (group size, dtype, each quantized layer, tied tensors, optional metadata) and `w4a16_weights.safetensors`. Tied weights such as `lm_head` and the embedding are stored once and re-tied on load. `load_w4a16_checkpoint` also accepts the original fp16 model instead of a meta skeleton; it replaces each recorded `nn.Linear` with a `W4A16Linear` and releases that layer's dense weight as it goes.

Round trip on RTX 4060, `python test_checkpoint.py` (`test_checkpoint_results.json`):

| model | checkpoint | skeleton | disk MB | reload s | tensors bit-exact | prefill logit max diff | graph breaks | fullgraph compile |
|---|---|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct | AWQ g=128 | meta | 441.7 | 1.66 | 797/797 | 0.0 | 0 | ok |
| Qwen2.5-0.5B-Instruct | AWQ g=64 | CPU fp16 | 452.4 | 1.87 | 797/797 | 0.0 | 0 | ok |
| Qwen2.5-0.5B-Instruct | RTN g=128 | meta | 441.2 | 1.11 | 629/629 | 0.0 | 0 | ok |
| Qwen2.5-1.5B-Instruct | AWQ g=64 | meta | 1149.4 | 2.12 | 929/929 | 0.0 | 0 | ok |

Reload time is skeleton construction plus loading. For 1.5B the checkpoint was saved in 1.24 s, the reloaded model reproduced the reference perplexity exactly (21.414), the tied `lm_head` stayed tied, and no tensor was left on the meta device. The 1.5B logit comparison was done on CPU because two full-vocabulary logit tensors did not fit in GPU memory next to the weights. The 0.5B fused-kernel regression (`check_fused.py`) still passed 64/64 correctness cases and all `torch.library.opcheck` checks.

## Qwen2.5-1.5B-Instruct

`python bench_qwen1p5b.py --step ...` (`bench_qwen1p5b_results.json`), RTX 4060, fp16, `lm_head` left in fp16, 196 linear layers replaced. Same 1,149-token calibration text and 644-token evaluation sample as the 0.5B runs; they share no sentence and no word 8-gram.

The fp16 weights are 2,944 MB, more than the 2,425 MB of GPU memory that was free while the GPU was shared with another process. The fp16 reference perplexity was therefore measured on CPU, and each quantized model was quantized on CPU before only the compact model was moved to the GPU. There is no fp16 GPU speed or peak-memory row for this model.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | out-of-sample PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 (CPU reference) | 2944.4 | n/a | n/a | n/a | n/a | 19.48 |
| W4A16 RTN, g=128 | 1109.2 | 1292.0 | 20.62 | 76.24 | 144.98 | 22.39 |
| W4A16 AWQ fused, g=128 | 1110.2 | 1293.0 | 20.31 | 75.08 | 141.47 | 21.98 |
| W4A16 AWQ fused, g=128, compile fullgraph | 1110.2 | 1317.8 | 35.36 | 122.31 | 229.76 | 21.97 |
| W4A16 AWQ fused, g=64 | 1149.2 | 1332.0 | 20.33 | 75.45 | 143.90 | 21.41 |
| W4A16 AWQ fused, g=64, compile fullgraph | 1149.2 | 1356.9 | 35.69 | 122.98 | 229.40 | 21.43 |

The quantized models use about 1.11-1.15 GB of weights and 1.29-1.36 GB peak inference memory, so they fit where fp16 did not. AWQ lowers out-of-sample perplexity from 22.39 (RTN) to 21.98 at group size 128 and to 21.41 at group size 64, which is 1.94 above the fp16 CPU reference instead of 2.91 for RTN. Eager AWQ decode is within about 2.5% of RTN. Whole-model `torch.compile(fullgraph=True)` succeeded for both AWQ models with 0 graph breaks and raised decode throughput by about 1.6-1.7x. Each variant ran as a separate process, so speed differences of a few percent between eager rows are within run-to-run variation. The g=64 compile step took about 630 s of wall time end to end, mostly CPU-side compilation and warm-up on this 8-core machine; the g=128 compile step took about 400 s.

## Limitations

- One GPU and one PyTorch/Triton version were tested. M=1 launch configs are hand-picked for the listed shapes; other shapes use the `4096×14336` choice.
- No comparison against Marlin, AWQ, GPTQ, bitsandbytes, TorchAO, or the quantized kernels in vLLM and SGLang.
- The default `quantize_model_w4a16` path is round-to-nearest min/max. The optional AWQ path uses activation-aware channel scaling, measured on one small model and one short evaluation sample.
- End-to-end decode of Qwen2.5-0.5B and the Whisper-tiny forward pass are slower than fp16 in these measurements.

## License

[MIT](LICENSE)
